"""Per-beat analysis vs mapper timing: how far our detected beats (before red lines) are from the
mapper's beats, split into beats confirmed by a hit (snapped) and model-only beats.
  python tests/bench_beats.py <songs_dir> <out_dir> [ids...]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BENCH, find, red_lines, grid


def main():
    songs, out = Path(sys.argv[1]), Path(sys.argv[2])
    for pid in sys.argv[3:] or list(BENCH):
        d, osu = find(songs, pid)
        js = list((out / pid).glob("*.timing.json"))
        if not osu or not js:
            continue
        r = json.loads(js[0].read_text(encoding="utf-8"))
        _, hred = red_lines(osu)
        hg = grid(hred, r["duration_s"] * 1000)
        hL = np.median(np.diff(hg))
        b = np.array(r["beats_s"]) * 1000
        sn = np.array(r["snapped"])
        sel = (b > hg[0]) & (b < hg[-1])
        b, sn = b[sel], sn[sel]
        # nearest mapper beat OR half-beat (we may be at another level)
        hh = np.sort(np.concatenate([hg, hg[:-1] + np.diff(hg) / 2]))
        i = np.clip(np.searchsorted(hh, b), 1, len(hh) - 1)
        e = np.where(np.abs(b - hh[i - 1]) < np.abs(b - hh[i]), b - hh[i - 1], b - hh[i])
        def st(x):
            if not len(x):
                return "   n/a"
            return f"n {len(x):4d} med {np.median(x):+6.1f} |p50| {np.median(np.abs(x)):5.1f} in10 {np.mean(np.abs(x) <= 10):5.1%}"
        print(f"{BENCH.get(pid, pid)[:38]:38s} beatL {hL:6.1f} snapped: {st(e[sn])} | model-only: {st(e[~sn])}")


if __name__ == "__main__":
    main()
