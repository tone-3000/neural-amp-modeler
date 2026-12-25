"""Independent C-engine playback and 64-frame CPU timing for a completed run."""

import argparse
import ctypes
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import fftconvolve
import torch

from a2 import Net, render, validate
from distill import chain, error_ratio, excitation, read_wav


def renderer(library, doc, x):
    channels = validate(doc)
    api = library.run_lite if channels == 3 else library.run_full
    f32 = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    api.argtypes = [f32, f32, f32, ctypes.c_int, ctypes.c_int]
    api.restype = ctypes.c_int
    weights = np.array(doc["weights"], "f")
    output = np.empty_like(x)

    def play():
        if api(weights, x, output, len(x), 1):
            raise ValueError("The A2 engine rejected the model.")
        return output

    return play


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("proof", type=Path)
    parser.add_argument("stages", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    library = ctypes.CDLL(str(args.engine.resolve()))
    student = json.loads(args.model.read_bytes())
    if validate(student) != 3:
        raise ValueError("The fitted model must be A2 Lite.")
    x = read_wav(args.proof / "dry.wav")
    report = json.loads((args.proof / "report.json").read_bytes())
    if len(x) != report["held_out_frames"]:
        raise ValueError("Unexpected holdout length.")
    _, stages = chain(args.stages)
    captures = [s for s in stages if isinstance(s, dict)]
    if not captures or report["teacher"] == "wav":
        raise ValueError("Use direct NAM or mix mode to time the original A2 stages.")

    # Reconstruct the context that preceded the held-out segment.
    if report["source"] != "synthetic":
        raise ValueError("This check uses the synthetic excitation.")
    audio = excitation(report["seed"])
    np.testing.assert_array_equal(x, audio[-len(x):])
    # Verify both sides against independently compiled C with a partial last block.
    for model in captures + [student]:
        signal = audio[:48037]
        native = renderer(library, model, signal)()
        expected = render(Net(model), torch.from_numpy(signal)).numpy()
        discrepancy = float(np.max(np.abs(native - expected)))
        print(f"{len(model['weights'])} weights   max |C - torch| {discrepancy:.8g}")
        np.testing.assert_allclose(native, expected, rtol=2e-4, atol=1e-4)
    reference = read_wav(args.proof / "reference.wav")
    gain = 10 ** (report.get("between_db", 0) / 20)
    original = audio
    for i, stage in enumerate(stages):
        if isinstance(stage, dict):
            original = renderer(library, stage, original * gain if i else original)()
        else:
            original = fftconvolve(original, stage)[:len(audio)]
    reference_esr = error_ratio(torch.from_numpy(original[-len(x):]), torch.from_numpy(reference))
    print(f"C-engine reference versus teacher ESR {reference_esr:.8g}")
    if reference_esr > 1e-6:
        raise ValueError("The original A2 stages did not match the recorded teacher.")
    fitted = renderer(library, student, audio)()[-len(x):]
    np.testing.assert_allclose(fitted, read_wav(args.proof / "candidate.wav"), atol=1e-4, rtol=2e-4)
    score = error_ratio(torch.from_numpy(fitted), torch.from_numpy(reference))
    print(f"C-engine held-out ESR {score:.8g}")
    if score > report["max_esr"] or abs(score - report["held_out_esr"]) > 1e-4:
        raise ValueError("Native playback failed the recorded gate.")

    # Same prewarmed 64-frame call loop for both sides. Exclude IR processing
    # altogether to avoid charging a Python or SciPy overhead to the original.
    workers = []
    feed = x
    for i, model in enumerate(captures):
        play = renderer(library, model, feed * gain if i else feed)
        feed = play()
        workers.append(play)
    single = renderer(library, student, x)
    single()
    times = [[], []]
    for i in range(20):
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            for fn in (workers if j == 0 else [single]):
                fn()
            times[j].append(1000 * (time.perf_counter() - start))
    baseline, candidate = np.median(times, axis=1)
    print(f"{len(x)} frames, 20 interleaved runs, median A2 CPU time. IR excluded.")
    print(f"Source {baseline:.3f} ms, fitted {candidate:.3f} ms ({baseline / candidate:.2f}x).")


if __name__ == "__main__":
    main()
