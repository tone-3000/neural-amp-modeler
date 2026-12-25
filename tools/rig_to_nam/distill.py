"""Compress a static 48 kHz mono rig to one A2 Lite .nam."""

import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch
from torch.nn import functional as F

from a2 import HISTORY, RATE, VERSION, Net, render, validate
from listen import write_page


def excitation(seed, seconds=12):
    """Plucked harmonics, double stops, pick transients and rests at varied levels."""
    rng = np.random.default_rng(seed)
    y = np.zeros(seconds * RATE)
    for i in range(0, y.size, RATE // 4):
        t = np.arange(min(RATE, y.size - i)) / RATE
        root = 55 * 2 ** (rng.uniform(-5, 29) / 12)
        chord = np.zeros_like(t)
        for freq in ([root, root * 1.5] if rng.random() < 0.4 else [root]):
            for h in range(1, min(30, int(14500 / freq))):
                phase = (freq * h * (t + .00008 * np.sin(27 * t)) + rng.random()) * (2 * np.pi)
                chord += np.sin(phase) * np.exp(-t * (4 + h * .65)) / h
        chord += rng.standard_normal(len(t)) * .2 * np.exp(-t * 180)
        chord *= np.minimum(1, t * 1800)
        y[i:i + len(t)] += chord * (10 ** rng.uniform(-1.6, -.38) / np.max(abs(chord)))
    return y.astype("f")


def error_ratio(y, target):
    """Unscaled waveform error energy / target energy. Never adjust level or timing."""
    power = target.double().square().sum()
    if not torch.isfinite(power) or power < 1e-12 * target.numel():
        raise ValueError("Reference audio is silent or non-finite.")
    score = float((target.double() - y).square().sum() / power)
    if not math.isfinite(score):
        raise ValueError("Fit became non-finite.")
    return score


@torch.no_grad()
def fit_head(net, source, target):
    # Solve once for the linear head. Accumulate normal equations in double
    # precision so the highly correlated adjacent taps don't swamp the solution.
    gram = torch.zeros(50, 50, device=source.device, dtype=torch.float64)
    x = F.pad(source, (HISTORY, 0))
    for i in range(0, len(source), RATE):
        z = net.features(x[i:i + RATE + HISTORY].view(1, 1, -1))
        taps = z[0].unfold(1, 16, 1).transpose(0, 1).reshape(-1, 48)
        y = target[i:i + RATE].view(-1, 1)
        batch = torch.cat((taps, torch.ones_like(y), y), 1).double()
        gram += batch.T @ batch
    lhs = gram[:-1, :-1]
    lhs.diagonal().add_(lhs.diagonal().mean() * 1e-9)
    filt, bias, scale = net.head
    fit = torch.linalg.solve(lhs, gram[:-1, -1]) / scale
    filt.copy_(fit[:-1].reshape_as(filt))
    bias.copy_(fit[-1:])


def train(net, source, target, steps, seed, cuda_graph=False):
    # The final fifth is never used for optimisation or checkpoint choice.
    cut = len(source) * 7 // 10
    check = len(source) * 8 // 10

    def validation():
        y = render(net, source[cut - HISTORY:check])[HISTORY:]
        return error_ratio(y, target[cut:check])

    original = best = validation()
    best_params = net.weights()
    fit_head(net, source[:cut], target[:cut])
    linear = validation()
    if linear < best:
        best = linear
        best_params = net.weights()
    print(f"Validation ESR   seed {original:.6f}    head fit {linear:.6f}", flush=True)

    if cuda_graph:
        # A tensor learning rate lets each replay see the scheduler's latest value.
        optimizer = torch.optim.Adam(net.parameters(), lr=source.new_tensor(.0007),
                                     capturable=True, fused=True)
    else:
        optimizer = torch.optim.Adam(net.parameters(), lr=.0007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, steps), eta_min=0.00002)
    frames = 4096
    rng = np.random.default_rng(seed)
    x = F.pad(source[:cut], (HISTORY, 0))
    power = target[:cut].square().mean()
    dry = x.new_empty(1, 1, HISTORY + frames)
    wet = x.new_empty(frames)

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = (net(dry).flatten() - wet).square().mean() / power
        loss.backward()
        optimizer.step()

    if cuda_graph:
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
    for step in range(1, steps + 1):
        j = int(rng.integers(0, cut - frames + 1))
        dry[0, 0].copy_(x[j:j + HISTORY + frames])
        wet.copy_(target[j:j + frames])
        if not cuda_graph:
            update()
        elif step <= 3:
            # Warm up on a side stream. Each update counts toward the requested steps.
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                update()
            torch.cuda.current_stream().wait_stream(stream)
        else:
            if step == 4:
                with torch.cuda.graph(graph, stream=stream):
                    update()
            graph.replay()
        scheduler.step()
        if step % 100 == 0 or step == steps:
            score = validation()
            if score < best:
                best = score
                best_params = net.weights()
            print(f"Step {step:5d}   validation ESR {score:.6f}    best {best:.6f}", flush=True)
    return best_params, dict(validation_seed=original, validation_head=linear, validation_best=best)


def read_wav(file):
    rate, x = wavfile.read(file)
    if rate != RATE or x.ndim != 1 or x.size == 0:
        raise ValueError("Provide non-empty mono WAVs at 48 kHz.")
    if x.dtype == np.uint8:
        x = (x.astype("f") - 128) / 128
    elif x.dtype.kind == "i":
        x = x.astype("f") / float(-np.iinfo(x.dtype).min)
    x = x.astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite WAV samples.")
    return x


def models(doc):
    if doc.get("version") != VERSION:
        raise ValueError(f"Only NAM file version {VERSION} is supported.")
    if doc["sample_rate"] != RATE:
        raise ValueError("A2 sample rate must be 48 kHz.")
    if doc["architecture"] == "SlimmableContainer":
        entries = doc["config"]["submodels"]
        if ([s["max_value"] for s in entries] != [.5, 1.]
                or [validate(s["model"]) for s in entries] != [3, 8]):
            raise ValueError("Expected A2 Lite and Full in order.")
        return [s["model"] for s in entries]
    validate(doc)
    return [doc]


def chain(stages):
    """Load a serial path only. Never skip or reinterpret an effect."""
    mix = stages[0].name.endswith(".mix.json")
    if mix:
        if len(stages) > 1 or stages[0].stat().st_size > 18 * 1024**2:
            raise ValueError("Pass one .mix.json file up to 18 MiB.")
        doc = json.loads(stages[0].read_bytes())
        items = doc["stages"]
        if (set(doc) != {"format", "version", "name", "sampleRate", "outputGainDb", "stages"}
                or not isinstance(items, list)
                or any(not isinstance(s, dict) or set(s) != {"type", "name", "data"} for s in items)):
            raise ValueError("Unsupported mix fields. Each stage must contain only type, name and data.")
        if (doc["format"] != "t3k-mix" or type(doc["version"]) is not int
                or doc["version"] != 1 or doc["sampleRate"] != RATE
                or type(doc["outputGainDb"]) not in (int, float)
                or not -120 <= doc["outputGainDb"] <= 120
                or [s["type"] for s in items] not in (
                    ["nam"], ["nam", "ir"], ["nam", "nam"], ["nam", "nam", "ir"])):
            raise ValueError("Expected a serial T3K mix with one or two NAMs and optional cab.")
        print(f"Excluding monitor trim of {doc['outputGainDb']:+.2f} dB.")
        paths = [(s["type"], base64.b64decode(s["data"], validate=True)) for s in items]
    else:
        if not (1 <= len(stages) <= 8) or any(p.stat().st_size > 4 * 1024**2 for p in stages):
            raise ValueError("Pass up to eight serial stages of 4 MiB each.")
        paths = [("ir" if p.suffix.lower() == ".wav" else "nam" if p.suffix.lower() == ".nam"
                  else None, p.read_bytes()) for p in stages]

    result, seed = [], None
    for i, (kind, data) in enumerate(paths):
        if len(data) > 4 * 1024**2:
            raise ValueError("Stage exceeds 4 MiB.")
        if kind == "nam":
            choices = models(json.loads(data))
            result.append(choices[-1])
            if not seed and validate(choices[0]) == 3:
                seed = choices[0]
        elif kind == "ir" and i and i == len(paths) - 1:
            ir = read_wav(io.BytesIO(data))
            energy = np.linalg.norm(ir.astype("d"))
            if (not 0 < energy or len(ir) > RATE * 2
                    or np.linalg.norm(ir[4096:].astype("d")) > energy * .01):
                raise ValueError("Use a short mono cab impulse. Long tails cannot fit this model.")
            if not mix:
                ir *= np.clip(1 / energy, 10 ** (-48 / 20), 1)
            result.append(ir)
        else:
            raise ValueError("Only serial A2 .nam stages followed by an optional cab .wav are supported.")
    if seed is None:
        raise ValueError("At least one capture must include A2 Lite to initialise the model.")
    return seed, result


def teacher(stages, x, between_db=0.0):
    for i, stage in enumerate(stages):
        if isinstance(stage, dict):
            if i and between_db:
                x = x * 10 ** (between_db / 20)
            x = render(Net(stage).to(x.device), x)
        else:
            result = signal.oaconvolve(x.cpu().numpy(), stage)[:len(x)]
            x = torch.from_numpy(result).to(x.device)
    return x


def export(seed, weights, name):
    """Emit a standalone model, without the parent recording's calibration metadata."""
    # The output scale is frozen. Float32 rounding at the minimum accepted
    # scale must not turn a valid seed into an unreadable model.
    weights = [*weights[:-1], seed["weights"][-1]]
    conf = dict(seed["config"], head_scale=weights[-1])
    return json.dumps(dict(version=VERSION, architecture="WaveNet", metadata={"name": name},
                           config=conf, weights=weights, sample_rate=RATE), allow_nan=False)


def publish(output, encoded):
    """Make only a complete file visible, even when two exports race."""
    data = encoded.encode("utf-8")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rig-") as work:
        staged = Path(work) / "model.tmp"
        with staged.open("xb") as file:
            if file.write(data) != len(data):
                raise OSError("Incomplete model write.")
            file.flush()
            os.fsync(file.fileno())
        # Windows rename refuses an existing destination. POSIX rename replaces
        # it, so create an exclusive hard link there and remove the temporary name.
        if os.name == "nt":
            os.rename(staged, output)
        else:
            os.link(staged, output)


def evaluate(encoded, source, target, threshold):
    # Re-open the exact bytes that will be written, including the output head.
    start = len(source) * 8 // 10
    check = Net(json.loads(encoded)).to(source.device)
    output = render(check, source[start - HISTORY:])[HISTORY:]
    target = target[start:]
    score = error_ratio(output, target)
    peak = float(output.abs().max())
    ref_peak = float(target.abs().max())
    ok = score <= threshold and peak <= 1.5 * ref_peak
    return output, dict(held_out_esr=score, reference_peak=ref_peak, output_peak=peak,
                        max_esr=threshold, held_out_frames=len(output), passed=ok)


def run(args):
    if args.output.suffix.lower() != ".nam" or args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Choose a new .nam output path.")
    if args.proof and (args.proof.exists() or not args.proof.parent.is_dir()
                       or args.proof.resolve() == args.output.resolve()):
        raise ValueError("Choose a new proof directory inside an existing folder.")
    if not (0 <= args.steps <= 100000 and 0 <= args.max_esr <= .25):
        raise ValueError("Use 0–100000 steps and a maximum ESR between 0 and 0.25.")
    if args.teacher and (not args.di or len(args.stages) != 1 or args.stages[0].suffix.lower() != ".nam"):
        raise ValueError("--teacher needs --di and just one .nam as the seed.")
    for path in (args.di, args.teacher):
        if path and path.stat().st_size > 64 * 1024**2:
            raise ValueError("WAV input exceeds 64 MiB.")
    seed, stages = chain(args.stages)
    if args.between_db and (args.teacher or args.stages[0].name.endswith(".mix.json")
                            or sum(isinstance(s, dict) for s in stages) < 2
                            or not -60 <= args.between_db <= 24):
        raise ValueError("--between-db requires multiple direct captures and a gain from -60 to +24 dB.")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.cuda_graph and device != "cuda":
        raise ValueError("--cuda-graph requires CUDA.")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.35)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    x = torch.from_numpy(read_wav(args.di) if args.di else excitation(args.seed)).to(device)
    if not 4 * RATE <= len(x) <= 120 * RATE:
        raise ValueError("Use a dry input of 4 to 120 seconds.")
    if args.teacher:
        y = torch.from_numpy(read_wav(args.teacher)).to(device)
        if len(y) != len(x):
            raise ValueError("Dry and processed WAVs must have the same number of frames.")
    else:
        y = teacher(stages, x, args.between_db)
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite reference signal.")
    for audio in (x, y):
        splits = (len(x) * 7 // 10, len(x) * 8 // 10)
        if any(float(region.double().std()) < 1e-6 for region in audio.tensor_split(splits)):
            raise ValueError("Dry and processed audio must vary in all three regions.")
    t0 = time.perf_counter()
    print(f"Fitting one A2 Lite on {device} from {len(x) / RATE:.1f} s of audio.", flush=True)
    params, scores = train(Net(seed).to(device), x, y, args.steps, args.seed, args.cuda_graph)
    encoded = export(seed, params, args.output.stem)
    out, gate = evaluate(encoded, x, y, args.max_esr)
    report = dict(device=device, seed=args.seed, steps=args.steps, fit_seconds=time.perf_counter() - t0,
                  frames=len(x), cuda_graph=args.cuda_graph, between_db=args.between_db,
                  source="di" if args.di else "synthetic",
                  teacher="wav" if args.teacher else ["IR" if isinstance(s, np.ndarray) else
                                                      "Lite" if validate(s) == 3 else "Full"
                                                      for s in stages],
                  **scores, **gate)
    summary = json.dumps(report, indent=2)
    print(summary)
    if args.proof:
        args.proof.mkdir()
        (args.proof / "report.json").write_text(summary + "\n", encoding="utf-8")
        for stem, data in [("dry", x), ("reference", y), ("candidate", out)]:
            wavfile.write(args.proof / (stem + ".wav"), RATE, data[-len(out):].cpu().numpy())
        write_page(args.proof, report)
    if not gate["passed"]:
        print("Fidelity check failed. No model was written.", file=sys.stderr)
        return 2
    publish(args.output, encoded)
    print(f"Wrote {args.output}. Audition quietly before use.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", type=Path, help="A2 capture(s) then optional cab WAV, or .mix.json")
    parser.add_argument("-o", "--output", required=True, type=Path, help="new .nam path")
    parser.add_argument("--di", type=Path, help="4–120 s of mono 48 kHz dry audio")
    parser.add_argument("--between-db", type=float, default=0., help="gain between direct .nam stages only")
    parser.add_argument("--teacher", type=Path, help="processed reference WAV aligned with --di")
    parser.add_argument("--proof", type=Path, help="new directory for held-out WAVs and report")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--cuda-graph", action="store_true", help="accelerate short CUDA steps by replaying the graph")
    parser.add_argument("--max-esr", type=float, default=.10)
    try:
        return run(parser.parse_args())
    except (OSError, KeyError, TypeError, ValueError, OverflowError, AttributeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
