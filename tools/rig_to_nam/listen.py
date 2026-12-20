"""Build a self-contained, sample-synchronous comparison of the unseen excerpt."""
from base64 import b64encode
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def write_page(folder: Path, report: dict) -> None:
    waves = []
    for stem in ("reference", "candidate"):
        rate, samples = wavfile.read(folder / (stem + ".wav"))
        if rate != 48000 or samples.shape != (report["held_out_frames"],) or not np.isfinite(samples).all():
            raise ValueError("Invalid comparison audio.")
        waves.append(samples)
    # Share a conservative trim. Independently normalising would hide level errors.
    scale = 0.35 / max(1.0, float(np.max(np.abs(waves))))
    audio = [b64encode((x * scale).astype("<f4").tobytes()).decode("ascii") for x in waves]
    status = "Passed the export check" if report["passed"] else "Outside tolerance. No model exported"
    template = Path(__file__).with_name("listen.html").read_text(encoding="utf-8")
    page = (template.replace("@STATUS@", status).replace("@SECONDS@", f"{len(waves[0]) / rate:.2f}")
            .replace("@ESR@", f'{report["held_out_esr"]:.4f}').replace("@LIMIT@", f'{report["max_esr"]:.4f}')
            .replace("@AUDIO_A@", audio[0]).replace("@AUDIO_B@", audio[1]))
    (folder / "listen.html").write_text(page, encoding="utf-8")
