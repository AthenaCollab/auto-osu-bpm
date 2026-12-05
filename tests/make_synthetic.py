"""Build a nasty synthetic test track with known beat times.

Sections: 8 s drumless intro (pad chords @ 92 BPM) -> 140 BPM with live drift ->
sudden jump to 196 BPM blast section under a distorted noise wall -> rit. to 120.
Writes synth.wav and synth_truth.json (true beat times in seconds).
"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
rng = np.random.default_rng(7)


def beat_times():
    t, out = 0.75, []
    for _ in range(12):                       # intro 92 bpm
        out.append(t); t += 60 / 92
    for i in range(64):                       # 140 bpm with slow drift + jitter (live drummer)
        bpm = 140 + 3 * np.sin(i / 10)
        out.append(t); t += 60 / bpm + rng.normal(0, 0.002)
    for i in range(96):                       # sudden 196 bpm blast
        out.append(t); t += 60 / 196 + rng.normal(0, 0.0015)
    for i in range(32):                       # ritardando 196 -> 120
        bpm = 196 - 76 * i / 31
        out.append(t); t += 60 / bpm
    return np.array(out), t + 1.0


def kick(n):
    tt = np.arange(n) / SR
    return np.sin(2 * np.pi * (50 + 120 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 18)


def snare(n):
    tt = np.arange(n) / SR
    return (rng.normal(0, 1, n) * 0.6 + np.sin(2 * np.pi * 190 * tt)) * np.exp(-tt * 25)


def main(out: Path):
    beats, dur = beat_times()
    y = np.zeros(int(dur * SR))
    K, S = kick(int(0.25 * SR)), snare(int(0.2 * SR))
    for i, b in enumerate(beats):
        idx = int(round(b * SR))
        if i < 12:  # intro: soft pad chord swell on each beat, no drums
            n = int(0.5 * SR); tt = np.arange(n) / SR
            chord = sum(np.sin(2 * np.pi * f * tt) for f in (220, 277, 330)) * (1 - np.exp(-tt * 30)) * np.exp(-tt * 3)
            y[idx:idx + n] += 0.15 * chord[: len(y) - idx]
            continue
        hit = K if (i % 2 == 0) else S
        y[idx:idx + len(hit)] += 0.8 * hit[: len(y) - idx]
        if 76 <= i < 172:  # blast: extra kicks on 8ths
            j = int(round((b + 30 / 196) * SR))
            y[j:j + len(K)] += 0.5 * K[: max(0, len(y) - j)]
    # wall of distorted noise from the 140 section on
    start = int(beats[12] * SR)
    noise = np.tanh(rng.normal(0, 1, len(y) - start) * 3) * 0.12
    y[start:] += noise
    y /= np.max(np.abs(y)) * 1.05
    sf.write(out / "synth.wav", np.stack([y, y], 1).astype(np.float32), SR)
    (out / "synth_truth.json").write_text(json.dumps(beats.tolist()))
    print(f"wrote {out/'synth.wav'} ({dur:.1f} s, {len(beats)} beats)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
