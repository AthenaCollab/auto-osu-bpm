"""Survey: where do hits in our decoded audio sit relative to human mappers' beats?
Uses single-red-line maps (steady songs) from many mappers; no drum separation (fast).
  python tests/offset_survey.py <songs_dir> <n_maps> [exclude_creator]"""
import random, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests"))
import auto_osu_bpm as e
from bench import red_lines, grid
from onset_calib import energy, first_cross

SR = e.SR


def meta(osu: Path):
    m = {}
    for line in osu.read_text(encoding="utf-8-sig", errors="ignore").splitlines()[:80]:
        if ":" in line:
            k, v = line.split(":", 1)
            m[k.strip()] = v.strip()
    return m


def main():
    songs, n_maps = Path(sys.argv[1]), int(sys.argv[2])
    excl = sys.argv[3].lower() if len(sys.argv) > 3 else ""
    cands = []
    for d in songs.iterdir():
        osus = sorted(d.glob("*.osu")) if d.is_dir() else []
        if not osus:
            continue
        m = meta(osus[0])
        audio, red = red_lines(osus[0])
        if len(red) == 1 and audio and (d / audio).is_file() and m.get("Creator", "").lower() != excl \
                and not any(w in d.name.lower() for w in ("pack", "various", "medley", "compilation", "dan ")):
            cands.append((d, osus[0], audio, red, m.get("Creator", "?")))
    random.Random(1).shuffle(cands)
    ff = e.ffmpeg_exe()
    out = []
    tmp = Path(tempfile.mkdtemp())
    for d, osu, audio, red, creator in cands[:n_maps]:
        wav = tmp / "a.wav"
        subprocess.run([ff, "-y", "-v", "error", "-i", str(d / audio), "-ac", "1", "-ar", str(SR), str(wav)], check=True)
        y = e.load_mono(wav)
        dur = len(y) / SR * 1000
        hg = grid(red, dur)
        hg = hg[(hg > 2000) & (hg < dur - 2000)]
        if len(hg) < 50:
            continue
        hg = hg[np.linspace(0, len(hg) - 1, min(300, len(hg))).astype(int)]
        Eh = energy(y, hp=3000)
        env, et = e.onset_env(y, 64)
        offs = []
        for h in hg / 1000:
            lo, hi = np.searchsorted(et, [h - 0.045, h + 0.045])
            if hi - lo < 3:
                continue
            k = lo + int(np.argmax(env[lo:hi]))
            if env[k] < 2 * np.median(env[max(0, lo - 200):hi + 200]):
                continue
            tp = et[k]
            a, z = int((tp - 0.035) * SR), int((tp + 0.020) * SR)
            pk = a + int(np.argmax(Eh[a:z]))
            lo_i = pk
            while lo_i > a and Eh[lo_i - 1] <= Eh[lo_i] * 1.02:
                lo_i -= 1
            offs.append((first_cross(Eh, pk, lo_i, 0.01) / SR - h) * 1000)
        if len(offs) < 30:
            continue
        offs = np.array(offs)
        med = float(np.median(offs))
        out.append(med)
        print(f"{d.name[:44]:44s} {creator[:14]:14s} hits {len(offs):3d} median {med:+6.1f} ms  (IQR {np.percentile(offs, 25):+.0f}..{np.percentile(offs, 75):+.0f})", flush=True)
    v = np.array(out)
    print(f"\n{len(v)} maps: median {np.median(v):+.1f} ms, IQR {np.percentile(v, 25):+.1f}..{np.percentile(v, 75):+.1f}, "
          f"share within +/-8 ms of the median {np.mean(np.abs(v - np.median(v)) <= 8):.0%}")


if __name__ == "__main__":
    main()
