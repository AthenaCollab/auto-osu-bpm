"""score_sections.py result.json truth.json name:start:end ...  (beat index ranges)
Reports grid error and detected-beat error per section, plus snapped fraction."""
import json, sys
import numpy as np

res = json.load(open(sys.argv[1]))
truth = np.array(json.load(open(sys.argv[2]))) * 1000
segs, off = res["segments"], res["offset_ms"]
grid = []
for i, g in enumerate(segs):
    stop = segs[i + 1]["time_ms"] if i + 1 < len(segs) else truth[-1] + 1000
    k = 0
    while g["time_ms"] + k * g["beat_len"] < stop - 0.5:
        grid.append(g["time_ms"] + off + k * g["beat_len"]); k += 1
grid = np.array(grid)
beats = np.array(res["beats_s"]) * 1000
snapped = np.array(res["snapped"])


def nearest(x, ref):
    i = np.clip(np.searchsorted(x, ref), 1, len(x) - 1)
    a, b = ref - x[i - 1], ref - x[i]
    return np.where(np.abs(a) < np.abs(b), a, b), np.where(np.abs(a) < np.abs(b), i - 1, i)


dg, _ = nearest(grid, truth)
db, bi = nearest(beats, truth)
print(f"red lines: {len(segs)}")
for spec in sys.argv[3:]:
    name, a, b = spec.split(":"); a, b = int(a), int(b)
    g, d = np.abs(dg[a:b]), np.abs(db[a:b])
    sn = snapped[bi[a:b]].mean() * 100
    nl = sum(1 for s in segs if truth[a] <= s["time_ms"] < truth[min(b, len(truth) - 1)])
    print(f"  {name:12s} grid |mean| {g.mean():5.2f} max {g.max():6.2f} | beats |mean| {d.mean():5.2f} max {d.max():6.2f} "
          f"| snapped {sn:5.1f}% | red lines {nl}")
