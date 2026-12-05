"""Second test: click-tracked 128 BPM electronic track with a half-time breakdown and a
4 s full-silence break. Expected: one red line before the break, one after (same BPM)."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
rng = np.random.default_rng(3)
BPM, START = 128.0, 1.234


def main(out: Path):
    L = 60 / BPM
    beats = [START + i * L for i in range(96)]                     # 96 beats
    gap_start = beats[-1] + L
    resume = gap_start + 4.0 + 0.137                              # silence, not a whole number of beats
    beats += [resume + i * L for i in range(64)]
    dur = beats[-1] + 2
    y = np.zeros(int(dur * SR))
    tt = np.arange(int(0.2 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 + 150 * np.exp(-tt * 50)) * tt) * np.exp(-tt * 14)
    hat = rng.normal(0, 1, int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / SR * 150)
    bass_t = np.arange(len(y)) / SR
    for i, b in enumerate(beats):
        half_time = 48 <= i < 80                                    # breakdown: kick only every 2nd beat
        if not half_time or i % 2 == 0:
            j = int(b * SR); y[j:j + len(kick)] += 0.9 * kick[: len(y) - j]
        if i % 2 == 1 and not half_time:                            # clap on 2 and 4
            j = int(b * SR); y[j:j + len(hat) * 4] += 0.5 * np.repeat(hat, 4)[: len(y) - j]
        if half_time and i % 4 == 2:                                # half-time clap on 3
            j = int(b * SR); y[j:j + len(hat) * 4] += 0.5 * np.repeat(hat, 4)[: len(y) - j]
        j = int((b + L / 2) * SR)
        if not half_time:
            y[j:j + len(hat)] += 0.25 * hat[: max(0, len(y) - j)]
    pad = 0.05 * np.sin(2 * np.pi * 110 * bass_t) * (bass_t < gap_start)
    pad += 0.05 * np.sin(2 * np.pi * 110 * bass_t) * (bass_t > resume - 0.01)
    y += pad
    y /= np.abs(y).max() * 1.05
    sf.write(out / "steady.wav", np.stack([y, y], 1).astype(np.float32), SR)
    (out / "steady_truth.json").write_text(json.dumps(beats))
    print(f"wrote {out/'steady.wav'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
