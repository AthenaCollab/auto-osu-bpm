"""Compare the red-line grid against the true beats: python score.py synth.timing.json synth_truth.json"""
import json, sys
import numpy as np

res = json.load(open(sys.argv[1]))
truth = np.array(json.load(open(sys.argv[2]))) * 1000
segs = res["segments"]
off = res["offset_ms"]

grid = []
for i, g in enumerate(segs):
    stop = segs[i + 1]["time_ms"] if i + 1 < len(segs) else truth[-1] + 1000
    k = 0
    while g["time_ms"] + k * g["beat_len"] < stop - 0.5:
        grid.append(g["time_ms"] + off + k * g["beat_len"]); k += 1
grid = np.array(grid)

idx = np.clip(np.searchsorted(grid, truth), 1, len(grid) - 1)
d = np.where(np.abs(truth - grid[idx - 1]) < np.abs(truth - grid[idx]), truth - grid[idx - 1], truth - grid[idx])
covered = truth >= grid[0] - 1
d = d[covered]
print(f"red lines: {len(segs)}   truth beats covered: {covered.sum()}/{len(truth)}")
print(f"grid error vs truth (ms): mean {d.mean():+.2f}  |mean| {np.abs(d).mean():.2f}  p95 {np.percentile(np.abs(d),95):.2f}  max {np.abs(d).max():.2f}")
print(f"beats > 10 ms off: {(np.abs(d) > 10).sum()}   > 20 ms: {(np.abs(d) > 20).sum()}")
for lo, hi, name in [(0, 12, "intro"), (12, 76, "140 drift"), (76, 172, "196 blast"), (172, 204, "rit.")]:
    seg = d[max(0, lo - (~covered).sum()):max(0, hi - (~covered).sum())]
    if len(seg):
        print(f"  {name:10s} |mean| {np.abs(seg).mean():5.2f}  max {np.abs(seg).max():6.2f}")
