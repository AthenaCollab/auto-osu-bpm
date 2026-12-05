"""Which way of locating a hit's start agrees best with human mappers?
For every mapper beat, find the drum hit near it and measure where several estimators put it.
  python tests/onset_calib.py <songs_dir> <bench_out_dir>"""
import sys
from pathlib import Path
import numpy as np
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests"))
import auto_osu_bpm as e
from bench import BENCH, find, red_lines, grid
from scipy.signal import butter, sosfiltfilt

SR = e.SR


def energy(y, k_ms=0.5, hp=60):
    h = sosfiltfilt(butter(2, hp, "highpass", fs=SR, output="sos"), y)
    k = max(1, int(k_ms / 1000 * SR))
    return np.convolve(h * h, np.ones(k) / k, mode="same")


def first_cross(E, peak_i, lo_i, frac):
    seg = E[lo_i:peak_i + 1]
    pk = E[peak_i]
    idx = np.nonzero(seg >= frac * pk)[0]
    return lo_i + int(idx[0]) if len(idx) else peak_i


def main():
    songs, bout = Path(sys.argv[1]), Path(sys.argv[2])
    names = ["cur(snap)", "envpeak", "E-12dB", "E-20dB", "E-30dB", "hf-20dB", "mixE-20dB", "mixhf-20dB"]
    allres = {n: [] for n in names}
    for pid in BENCH:
        d, osu = find(songs, pid)
        cache = list((bout / pid / ".cache").glob("*"))
        if not osu or not cache:
            continue
        _, hred = red_lines(osu)
        drums = e.load_mono(cache[0] / "drums.wav")
        mix = e.load_mono(cache[0] / "mix.wav")[: len(drums)]
        dur = len(drums) / SR * 1000
        hg = grid(hred, dur)
        hg = hg[(hg > 1000) & (hg < dur - 1000)]
        if len(hg) > 400:
            hg = hg[np.linspace(0, len(hg) - 1, 400).astype(int)]
        sn = e.Snapper(drums)
        Ed, Edh = energy(drums), energy(drums, hp=3000)
        Em, Emh = energy(mix), energy(mix, hp=3000)
        res = {n: [] for n in names}
        for h in hg / 1000:
            r = sn.snap(h, 0.045)
            if r is None:
                continue
            res["cur(snap)"].append(r - h)
            # strongest onset-envelope peak within +/-45 ms = the hit
            lo, hi = np.searchsorted(sn.et, [h - 0.045, h + 0.045])
            k = lo + int(np.argmax(sn.env[lo:hi]))
            tp = sn.et[k]
            res["envpeak"].append(tp - h)
            # energy peak of the hit: within 25 ms after the earliest point we consider
            a = int((tp - 0.035) * SR); z = int((tp + 0.020) * SR)
            if a < 0 or z >= len(Ed):
                continue
            for nm, E, f in (("E-12dB", Ed, 0.063), ("E-20dB", Ed, 0.01), ("E-30dB", Ed, 0.001),
                             ("hf-20dB", Edh, 0.01), ("mixE-20dB", Em, 0.01), ("mixhf-20dB", Emh, 0.01)):
                pk = a + int(np.argmax(E[a:z]))
                # walk back from the peak to the last local minimum (the hit's start region)
                lo_i = pk
                while lo_i > a and E[lo_i - 1] <= E[lo_i] * 1.02:
                    lo_i -= 1
                res[nm].append(first_cross(E, pk, lo_i, f) / SR - h)
        line = f"{BENCH[pid][:34]:34s}"
        for n in names:
            x = np.array(res[n]) * 1000
            allres[n].append(np.median(x) if len(x) else np.nan)
            line += f" | {n} {np.median(x):+5.1f}" if len(x) else f" | {n}  n/a"
        print(line, flush=True)
    print("\nacross songs: median of per-song medians, spread (max-min)")
    for n in names:
        v = np.array(allres[n])
        print(f"  {n:11s} {np.nanmedian(v):+6.1f}  spread {np.nanmax(v) - np.nanmin(v):5.1f}  mean|.| {np.nanmean(np.abs(v)):5.1f}")


if __name__ == "__main__":
    main()
