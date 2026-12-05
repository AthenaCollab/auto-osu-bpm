"""Dense extreme-metal test (Nile-style): click-tracked sections, human hit jitter, wall of guitars.
  beats   0-64 : 128 BPM, double bass on every 16th (117 ms apart), snare on 2 & 4
  beats  64-160: 210 BPM blast, kick on every 8th (143 ms), snare on the offbeat 8ths
  beats 160-224: 128 BPM, double-bass sextuplets (78 ms apart), china on beats
  beats 224-256: 96 BPM half-time groove, kick 16ths (156 ms)
Writes dense.wav + dense_truth.json."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
rng = np.random.default_rng(5)


def main(out: Path):
    secs = [(64, 128, 4), (96, 210, 2), (64, 128, 6), (32, 96, 4)]  # (beats, bpm, kicks per beat)
    t, beats, kicks, snares = 0.8, [], [], []
    for nb, bpm, kpb in secs:
        L = 60 / bpm
        for i in range(nb):
            beats.append(t)
            for k in range(kpb):
                kicks.append(t + k * L / kpb + rng.normal(0, 0.0025))
            if bpm == 210:
                snares.append(t + L / 2 + rng.normal(0, 0.002))
            elif i % 2 == 1:
                snares.append(t + rng.normal(0, 0.002))
            t += L
    dur = t + 1.5
    n = int(dur * SR)
    y = np.zeros(n)
    tt = np.arange(int(0.12 * SR)) / SR
    kick = np.sin(2 * np.pi * (55 + 140 * np.exp(-tt * 60)) * tt) * np.exp(-tt * 30)
    kick[: int(0.002 * SR)] += rng.normal(0, 0.6, int(0.002 * SR))  # beater click
    sl = int(0.18 * SR)
    snare = (rng.normal(0, 1, sl) * 0.7 + np.sin(2 * np.pi * 200 * tt[:1] * 0 + 2 * np.pi * 200 * np.arange(sl) / SR)) * np.exp(-np.arange(sl) / SR * 22)
    for k in kicks:
        j = int(k * SR); y[j:j + len(kick)] += 0.55 * kick[: max(0, n - j)]
    for s in snares:
        j = int(s * SR); y[j:j + sl] += 0.7 * snare[: max(0, n - j)]
    # cymbal wash + tremolo-picked distorted guitars
    y += np.tanh(rng.normal(0, 1, n) * 4) * 0.10
    time = np.arange(n) / SR
    gtr = np.tanh(6 * np.sin(2 * np.pi * 82.4 * time) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 15 * time)))) * 0.12
    y += gtr
    y /= np.abs(y).max() * 1.05
    sf.write(out / "dense.wav", np.stack([y, y], 1).astype(np.float32), SR)
    (out / "dense_truth.json").write_text(json.dumps(beats))
    print(f"wrote {out/'dense.wav'} ({dur:.1f} s, {len(beats)} beats)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
