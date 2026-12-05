"""Drumless 8-bit style test track (guide v5's Demucs-bypass case): square-wave bass on every beat and
a square arpeggio on 16ths at 150 BPM, a 4-beat noise-free pause, then 150 -> 165 BPM.
Writes tests/out/chiptune.wav and chiptune_truth.json (beat times in s)."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
out = Path(__file__).resolve().parent / "out"
out.mkdir(exist_ok=True)


def square(f, n, duty=0.5):
    t = np.arange(n) / SR
    return np.where((t * f) % 1.0 < duty, 1.0, -1.0)


beats, t = [], 0.5
for i in range(64):
    beats.append(t); t += 60 / 150
t += 4 * 60 / 150  # 4 silent beats
for i in range(64):
    beats.append(t); t += 60 / 165
y = np.zeros(int((t + 1.0) * SR))
notes = [220, 277.2, 329.6, 440]
for k, b in enumerate(beats):
    L = (beats[k + 1] - b) if k + 1 < len(beats) and beats[k + 1] - b < 1 else 60 / 165
    i = int(b * SR)
    n = int(0.9 * L * SR)
    env = np.exp(-np.arange(n) / SR * 6)
    y[i:i + n] += 0.35 * square([55, 55, 73.4, 82.4][(k // 4) % 4], n) * env
    for s in range(4):  # 16th-note arpeggio
        j = i + int(s * L / 4 * SR)
        m = int(L / 4 * 0.8 * SR)
        y[j:j + m] += 0.18 * square(notes[(k + s) % 4] * (2 if s == 0 else 1), m, 0.25) * np.exp(-np.arange(m) / SR * 12)
y = 0.8 * y / np.abs(y).max()
sf.write(out / "chiptune.wav", np.stack([y, y], 1).astype(np.float32), SR)
(out / "chiptune_truth.json").write_text(json.dumps(beats))
print("wrote", out / "chiptune.wav", len(beats), "beats")
