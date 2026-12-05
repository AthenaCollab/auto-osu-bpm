"""Quiet-passage test: a live drummer (drift + jitter) through loud -> quiet -> very quiet -> loud.
Writes quiet.wav and quiet_truth.json. Sections (beats): 0-48 loud, 48-96 quiet (-24 dB drums),
96-144 very quiet (-34 dB drums, soft brushes), 144-192 loud."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
rng = np.random.default_rng(11)


def main(out: Path):
    t, beats = 0.6, []
    for i in range(192):
        beats.append(t)
        bpm = 132 + 4 * np.sin(i / 14)
        t += 60 / bpm + rng.normal(0, 0.002)
    dur = t + 1.5
    n = int(dur * SR)
    y = np.zeros(n)
    tt = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 120 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 18)
    sn_len = int(0.2 * SR)
    snare = (rng.normal(0, 1, sn_len) * 0.6 + np.sin(2 * np.pi * 190 * tt[:sn_len])) * np.exp(-tt[:sn_len] * 25)
    brush = rng.normal(0, 1, sn_len) * np.exp(-tt[:sn_len] * 12)
    gain = lambda i: 1.0 if i < 48 or i >= 144 else (10 ** (-24 / 20) if i < 96 else 10 ** (-34 / 20))
    for i, b in enumerate(beats):
        j = int(b * SR)
        g = gain(i)
        hit = kick if i % 2 == 0 else (snare if not 96 <= i < 144 else brush)
        y[j:j + len(hit)] += 0.8 * g * hit[: n - j]
    # sustained instruments: distorted wall when loud, soft sustained chords when quiet
    time = np.arange(n) / SR
    loud = (time < beats[48]) | (time >= beats[144])
    wall = np.tanh(rng.normal(0, 1, n) * 3) * 0.12
    chords = sum(np.sin(2 * np.pi * f * time) for f in (196, 247, 294)) * 0.02 * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * time))
    y += np.where(loud, wall, chords * np.where(time < beats[96], 1.0, 0.35))
    y /= np.abs(y).max() * 1.05
    sf.write(out / "quiet.wav", np.stack([y, y], 1).astype(np.float32), SR)
    (out / "quiet_truth.json").write_text(json.dumps(beats))
    print(f"wrote {out/'quiet.wav'} ({dur:.1f} s)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
