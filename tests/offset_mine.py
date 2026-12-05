"""Where does ONE mapper (default: the user) put beats relative to the hits in the decoded audio?
Uses their maps made before AutoTimer existed; one map per audio file, rate-changed copies skipped.
  python tests/offset_mine.py <songs_dir> [creator] [before YYYY-MM-DD]"""
import subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests"))
import auto_osu_bpm as e
from bench import red_lines, grid
from offset_survey import meta
from onset_calib import energy, first_cross

SR = e.SR


def hit_offsets(y, hg):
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
        if a < 0 or z >= len(Eh):
            continue
        pk = a + int(np.argmax(Eh[a:z]))
        lo_i = pk
        while lo_i > a and Eh[lo_i - 1] <= Eh[lo_i] * 1.02:
            lo_i -= 1
        offs.append((first_cross(Eh, pk, lo_i, 0.01) / SR - h) * 1000)
    return np.array(offs)


def main():
    songs = Path(sys.argv[1])
    who = (sys.argv[2] if len(sys.argv) > 2 else sys.exit("usage: offset_mine.py <Songs folder> <your osu! name> [before YYYY-MM-DD]")).lower()
    before = time.mktime(time.strptime(sys.argv[3] if len(sys.argv) > 3 else "2026-12-01", "%Y-%m-%d"))
    seen, out = set(), []
    ff = e.ffmpeg_exe()
    tmp = Path(tempfile.mkdtemp())
    for d in sorted(songs.iterdir()):
        for osu in sorted(d.glob("*.osu")) if d.is_dir() else []:
            m = meta(osu)
            audio, red = red_lines(osu)
            if m.get("Creator", "").lower() != who or osu.stat().st_mtime >= before or not red or not audio:
                continue
            if "x" in Path(audio).stem.lower() or any(c.isdigit() for c in Path(audio).stem[-2:]) and "audio" in audio.lower() and len(Path(audio).stem) > 6:
                continue  # rate-changed copies (audio95.mp3, audio6 x1.1 mmr.mp3 ...)
            key = (d, audio)
            if key in seen or not (d / audio).is_file():
                continue
            seen.add(key)
            wav = tmp / "a.wav"
            subprocess.run([ff, "-y", "-v", "error", "-i", str(d / audio), "-ac", "1", "-ar", str(SR), str(wav)], check=True)
            y = e.load_mono(wav)
            dur = len(y) / SR * 1000
            hg = grid(red, dur)
            hg = hg[(hg > 2000) & (hg < dur - 2000)]
            if len(hg) < 50:
                continue
            hg = hg[np.linspace(0, len(hg) - 1, min(400, len(hg))).astype(int)]
            offs = hit_offsets(y, hg)
            if len(offs) < 30:
                continue
            med = float(np.median(offs))
            out.append(med)
            print(f"{d.name[:40]:40s} {m.get('Version', '')[:28]:28s} red {len(red):3d} hits {len(offs):3d} "
                  f"median {med:+6.1f} ms (IQR {np.percentile(offs, 25):+.0f}..{np.percentile(offs, 75):+.0f})", flush=True)
    v = np.array(out)
    print(f"\n{who}: {len(v)} maps, median {np.median(v):+.1f} ms, IQR {np.percentile(v, 25):+.1f}..{np.percentile(v, 75):+.1f}")


if __name__ == "__main__":
    main()
