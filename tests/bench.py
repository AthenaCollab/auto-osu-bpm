"""Accuracy benchmark against human-timed osu! maps (read-only on the Songs folder).

  python tests/bench.py run  <songs_dir> <out_dir> [ids...|long|all]   time each map's audio with AutoTimer
  python tests/bench.py score <songs_dir> <out_dir> [ids...]  compare with the map's red lines
  extra engine options for "run": set AT_ARGS, e.g. AT_ARGS="--strict-lines"; another engine file: AT_ENGINE

Metrics per song (our red-line grid vs the mapper's beats, over the span the mapper timed):
  hit@5/10/20  share of the mapper's beats that have one of our grid beats within 5/10/20 ms
  med          median signed offset of matched beats (ms; + = we are late)
  level        our beats per mapper beat (1.0 = same BPM level, 2.0 = double, 0.5 = half)
  lines        our red lines / the mapper's red lines
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

APP = Path(__file__).resolve().parents[1]
PY = APP / ".venv" / "Scripts" / "python.exe"
BENCH = {  # folder id prefix -> label
    "1587244": "TUYU - Envy (pop, 1 line)",
    "2488270": "Long Faces - Jane! (indie rock, 1 line)",
    "1370962": "Misato - CG901B (electronic, 1 line)",
    "beatmap-639318831328340186": "Nile - Permitting (metal, 1 line)",
    "2514335": "tolz - Telescope (electronic, 1 line)",
    "1287874": "S.F.A - Dienos Advento (1 line)",
    "1528188": "Lorna Shore - To The Hellfire",
    "2311166": "Cattle Decapitation - Your Disposal",
    "2122362": "Archspire - A Dark Horizontal",
    "2374910": "Judas Priest - Painkiller (live timing)",
    "2270581": "Ne Obliviscaris - Forget Not (live timing)",
    "2284018": "Kardashev - Snow-Sleep",
    "1064929": "Native Construct - Spark of the Archon",
    "2056117": "Dream Theater - Panic Attack",
}
LONG = {  # long songs (7-12 min) with live timing by other mappers: run with the id "long"
    "2354034": "Ne Obliviscaris - Within the Chamber (11m)",
    "2099620": "Ne Obliviscaris - Tapestry (11m)",
    "755311": "Ne Obliviscaris - Libera (12m)",
    "1624179": "Craving - Breath After Breath (7m)",
    "2093894": "Ne Obliviscaris - Plague Flowers (10m)",
    "2463676": "Deathguy - The Promised Land (11m)",
    "2307212": "Deathguy - Savage Seraphim (10m)",
    "597321": "Fleshgod Apocalypse - The Deceit (7m)",
}
LABEL = {**BENCH, **LONG}


def find(songs: Path, pid: str):
    for d in songs.iterdir():
        if d.is_dir() and d.name.startswith(pid):
            osus = sorted(d.glob("*.osu"))
            if osus:
                return d, osus[0]
    return None, None


def red_lines(osu: Path):
    sec, audio, red = None, None, []
    for line in osu.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("["):
            sec = s
            continue
        if s.startswith("AudioFilename:"):
            audio = s.split(":", 1)[1].strip()
        if sec == "[TimingPoints]" and s:
            f = s.split(",")
            if len(f) >= 2 and float(f[1]) > 0 and (len(f) < 7 or f[6].strip() == "1"):
                red.append((float(f[0]), float(f[1])))
    return audio, sorted(red)


def grid(lines, end_ms):
    out = []
    for i, (t0, L) in enumerate(lines):
        stop = lines[i + 1][0] if i + 1 < len(lines) else end_ms
        k = 0
        while t0 + k * L < stop - 0.5:
            out.append(t0 + k * L)
            k += 1
    return np.array(out)


def score_one(osu: Path, res: dict):
    _, hred = red_lines(osu)
    dur = res["duration_s"] * 1000
    hg = grid(hred, dur)
    sh = res["offset_ms"] + res.get("osu_sync_ms", 0.0)
    ours = grid([(round(g["time_ms"] + sh), g["beat_len"]) for g in res["segments"]], dur)
    # only where the mapper timed music, and only where we produced a grid
    hg = hg[(hg >= max(hred[0][0], ours[0] - 1)) & (hg <= min(dur - 500, ours[-1] + 1))]
    i = np.clip(np.searchsorted(ours, hg), 1, len(ours) - 1)
    d = np.where(np.abs(hg - ours[i - 1]) < np.abs(hg - ours[i]), hg - ours[i - 1], hg - ours[i])
    d = -d  # + = ours later than the mapper
    m = np.abs(d) <= 20
    span = (ours >= hg[0]) & (ours <= hg[-1])
    level = float(span.sum() / max(1, len(hg)))
    # level-matched: if we chose half / a third of the mapper's BPM, compare our beats with every
    # 2nd / 3rd mapper beat instead (a BPM convention, not a timing error)
    f = int(round(1 / level)) if level < 0.75 else 1
    hsub = hg[np.argmin([np.median(np.abs(hg[o::f, None] - ours[None, :]).min(axis=1)) for o in range(f)])::f] if f > 1 else hg
    j = np.clip(np.searchsorted(ours, hsub), 1, len(ours) - 1)
    dm = np.minimum(np.abs(hsub - ours[j - 1]), np.abs(hsub - ours[j]))
    # offset-corrected: mappers' global offsets differ by tens of ms (their choice, not something
    # an auto-timer can know) - shift our grid by the best constant and score beat placement only
    best = 0.0
    for shv in np.arange(-150, 151, 2):
        x = hsub
        jj = np.clip(np.searchsorted(ours + shv, x), 1, len(ours) - 1)
        dd = np.minimum(np.abs(x - ours[jj - 1] - shv), np.abs(x - ours[jj] - shv))
        best = max(best, float(np.mean(dd <= 10)))
    # any-level: per 30 s window our BPM may be p/q of the mapper's (2/3, 3/4: a dotted / triplet count,
    # a convention as much as an error); then only every q-th mapper beat should have one of ours on it.
    # Same best constant shift. Measures beat placement whatever BPM level either side chose.
    RAT = [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (3, 4), (4, 3), (3, 1), (1, 3), (4, 1), (1, 4)]
    def al(shv):
        hit, n = 0, 0
        for w0 in np.arange(hg[0], hg[-1] + 1, 30000):
            h = hg[(hg >= w0) & (hg < w0 + 30000)]
            o = ours[(ours >= w0 - 2000) & (ours < w0 + 32000)]
            if len(h) < 4 or len(o) < 4:
                n += len(h); continue
            r = np.median(np.diff(h)) / np.median(np.diff(o))
            p_, q_ = min(RAT, key=lambda x: abs(np.log(r * x[1] / x[0])))
            if abs(np.log(r * q_ / p_)) > 0.05:
                n += len(h); continue
            best_o = 0.0
            for off in range(q_):
                x = h[off::q_]
                jj = np.clip(np.searchsorted(o + shv, x), 1, len(o) - 1)
                dd = np.minimum(np.abs(x - o[jj - 1] - shv), np.abs(x - o[jj] - shv))
                best_o = max(best_o, float(np.mean(dd <= 10)))
            hit += best_o * len(h); n += len(h)
        return hit / max(1, n)
    al10 = max(al(shv) for shv in np.arange(-150, 151, 4))
    return {
        "oc10": best, "al10": al10,
        "hit5": float(np.mean(np.abs(d) <= 5)), "hit10": float(np.mean(np.abs(d) <= 10)),
        "hit20": float(np.mean(m)), "med": float(np.median(d[m])) if m.any() else float("nan"),
        "level": level, "lines": len(res["segments"]), "hlines": len(hred),
        "lv10": float(np.mean(dm <= 10)), "lv20": float(np.mean(dm <= 20)),
    }


def run_all(songs: Path, out: Path, ids: list):
    """Time the maps, AT_JOBS of them at once (default 2), with one live status line. The engine prints
    "@@progress <pct> <step>" lines (the GUI reads them too); results don't depend on the job count."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    jobs = max(1, int(os.environ.get("AT_JOBS", "2")))
    t_all, status, lock, done = time.time(), {}, threading.Lock(), [0]
    clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
    line = lambda msg: print("\r" + msg[:118].ljust(118), flush=True)  # finished songs print above the status line

    def one(n, pid):
        name, head = LABEL.get(pid, pid), f"[{n}/{len(ids)}]"
        d, osu = find(songs, pid)
        if not osu:
            with lock:
                done[0] += 1
                line(f"{head} missing {pid}")
            return
        audio, _ = red_lines(osu)
        o = out / pid
        o.mkdir(parents=True, exist_ok=True)
        t0, tail = time.time(), []
        p = subprocess.Popen([str(PY), os.environ.get("AT_ENGINE") or str(APP / "auto_osu_bpm.py"), str(d / audio), "--out", str(o), "--no-preview", *os.environ.get("AT_ARGS", "").split(),
                              *(["--cache-root", str(Path(os.environ["AT_CACHE"]) / pid / ".cache")] if os.environ.get("AT_CACHE") else [])],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for ln in p.stdout:
            if ln.startswith("@@progress"):
                _, pct, *step = ln.split()
                status[pid] = f"{name[:20]} {pct}% {' '.join(step)[:16]}"
            elif ln.strip():
                tail = [ln.rstrip()]
        ok = p.wait() == 0
        with lock:
            status.pop(pid, None)
            done[0] += 1
            line(f"{head} {name[:40]:40s} {'done' if ok else 'FAILED: ' + (tail or [''])[0][:60]}  {clock(time.time() - t0)}")

    print(f"{len(ids)} maps, {jobs} at once")
    with ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(one, n, pid) for n, pid in enumerate(ids, 1)]
        while not all(f.done() for f in futs):
            with lock:
                print("\r" + f"{done[0]}/{len(ids)} done  {clock(time.time() - t_all)} | {' | '.join(status.values())}"[:118].ljust(118),
                      end="", flush=True)
            time.sleep(1)
        for f in futs:
            f.result()  # re-raise a crash in the runner itself
    line(f"all {len(ids)} done in {clock(time.time() - t_all)}")


def main():
    mode, songs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    ids = sys.argv[4:] or list(BENCH)
    if ids == ["long"]:
        ids = list(LONG)
    elif ids == ["all"]:
        ids = list(BENCH) + list(LONG)
    if mode == "run":
        return run_all(songs, out, ids)
    rows = []
    for pid in ids:
        d, osu = find(songs, pid)
        if not osu:
            print("missing", pid); continue
        o = out / pid
        js = list(o.glob("*.timing.json"))
        if not js:
            print("no result", pid); continue
        s = score_one(osu, json.loads(js[0].read_text(encoding="utf-8")))
        rows.append(s)
        print(f"{LABEL.get(pid, pid)[:42]:42s} hit5 {s['hit5']:5.1%} hit10 {s['hit10']:5.1%} hit20 {s['hit20']:5.1%} "
              f"med {s['med']:+6.1f} level {s['level']:4.2f} lines {s['lines']:4d}/{s['hlines']} "
              f"| same-level hit10 {s['lv10']:5.1%} hit20 {s['lv20']:5.1%} | offset-corrected hit10 {s['oc10']:5.1%} any-level {s['al10']:5.1%}")
    if rows:
        k = lambda key: np.mean([r[key] for r in rows])
        print(f"{'MEAN':42s} hit5 {k('hit5'):5.1%} hit10 {k('hit10'):5.1%} hit20 {k('hit20'):5.1%} same-level hit10 {k('lv10'):5.1%} hit20 {k('lv20'):5.1%} offset-corrected hit10 {k('oc10'):5.1%} any-level {k('al10'):5.1%} "
              f"med {np.nanmedian([r['med'] for r in rows]):+6.1f}")


if __name__ == "__main__":
    main()
