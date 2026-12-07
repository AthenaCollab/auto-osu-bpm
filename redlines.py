"""Red lines from beat times: the part of AutoTimer that turns timed beats (ms) into osu! red lines.

Pure maths on beat times (numpy / scipy only, no audio, no AI model). `red_lines` is the plain-list entry point
a port (e.g. to Rust) is recorded and checked on; the engine (auto_osu_bpm.py) uses the functions directly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Segment:
    start_beat: int     # index into the beat array
    n: int              # beats covered until next red line
    time_ms: int        # red line time (integer ms)
    beat_len: float     # ms per beat
    meter: int
    on_downbeat: bool
    max_err_ms: float

    @property
    def bpm(self) -> float:
        return 60000.0 / self.beat_len


def split_islands(t):
    """Index ranges [a, b) of continuous beats; a long gap (silence / stop) starts a new island."""
    from scipy.ndimage import median_filter
    if len(t) < 3:
        return [(0, len(t))]
    ibi = np.diff(t)
    med = median_filter(ibi, size=9, mode="nearest")
    # a gap > 2 s (and > 4 typical beats) always cuts, even where several big gaps in a row (stray
    # beats before the music starts) fool the local median
    cuts = np.where((ibi > 1.75 * med) | (ibi > max(2000.0, 4 * float(np.median(ibi)))))[0] + 1
    edges = [0, *cuts.tolist(), len(t)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]


def steady_fit(t, use, tol, force=False, max_out=0.5, strict=False, check_tol=None):
    """Fit one constant tempo to beat times t (ms). Beats are numbered by where they fall on the
    grid, not by their position in the list, so a missed or doubled beat doesn't break the fit.
    Returns (L, c, k) with t ~ c + k*L, or None if the beats drift away from any single tempo
    (judged on the 9-beat running median of the errors, so detector jitter doesn't count).
    check_tol: limit for the drift checks when `tol` (which beats count as agreeing) is widened."""
    from scipy.ndimage import median_filter
    if use.sum() < 8:
        return None
    tu = t[use]
    L0 = float(np.median(np.diff(tu)))
    if L0 <= 0:
        return None

    def grow(seed):
        """Fit 16 beats around tu[seed], then keep doubling the window (refining the tempo before
        far-away beats are numbered - a tiny tempo error adds up over a song)."""
        L, c = L0, float(tu[seed])
        span = 8
        while True:
            lo_t, hi_t = tu[max(0, seed - span)], tu[min(len(tu) - 1, seed + span)]
            win = use & (t >= lo_t) & (t <= hi_t)
            for _ in range(3):
                k = np.round((t - c) / L)
                inl = win & (np.abs(t - (c + k * L)) <= 2.5 * tol)
                if len(np.unique(k[inl])) < 8:
                    return None
                L, c = np.polyfit(k[inl], t[inl], 1)
            if seed - span <= 0 and seed + span >= len(tu) - 1:
                k = np.round((t - c) / L)
                inl = use & (np.abs(t - (c + k * L)) <= 2.5 * tol)
                return float(L), float(c), inl
            span *= 2

    best = None
    for q in (0.1, 0.3, 0.5, 0.7, 0.9):  # several starting points; keep what most beats agree with
        g = grow(int(q * (len(tu) - 1)))
        if g and (best is None or g[2].sum() > best[2].sum()):
            best = g
    if best is None:
        return None
    L, c, inl = best
    k = np.round((t - c) / L)
    res = t - (c + k * L)
    ct = tol if check_tol is None else check_tol
    if not force:
        # 1) the tempo itself must hold everywhere: in every 32-beat stretch, the beat spacing
        #    (from pairs of beats, ignoring off-beat / wrong-hit beats) must match the line closely
        #    enough that it drifts < 2x the limit over the stretch. A real tempo change fails this;
        #    the tracker sitting on the off-beat for a while does not.
        tu = t[use]
        for st in range(0, len(tu), 32):
            seg = tu[st:st + 32]
            if len(seg) < 12:
                continue
            sl = []
            for i in range(len(seg)):
                for j in range(i + 4, len(seg), 3):
                    n = (seg[j] - seg[i]) / L
                    r = round(n)
                    if r > 0 and abs(n - r) < 0.2:
                        sl.append((seg[j] - seg[i]) / r)
            if len(sl) >= 10 and abs(float(np.median(sl)) - L) * len(seg) > 2 * ct:
                return None
        # 2) most beats agree, and the agreeing ones don't wander (1.5x the limit: on real mixes the
        #    snap lands on kick here and snare there, a few ms apart even on a click track)
        base = res[use] if strict else res[inl]  # strict: every confirmed beat must follow the line
        trend = median_filter(base, size=min(9, len(base) | 1), mode="nearest")
        if (inl.sum() < (1 - max_out) * use.sum() or np.abs(trend).max() > (1.0 if strict else 1.5) * ct
                or np.percentile(np.abs(res[inl]), 90) > 2.5 * tol):
            return None
    return float(L), float(c), k, inl


def steady_segment(t, snapped, is_db, tol, force, skip_lead, meter_default, meter_fixed):
    """Click-tracked / electronic: one rounded red line for the whole island, if it fits."""
    use = snapped if snapped.sum() >= 8 else np.ones(len(t), bool)
    fit = steady_fit(t, use, tol, force)
    if fit is None:
        return None
    L, c, k, use = fit
    Lr, cr = L, c
    for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):  # prefer a round BPM when it fits as well
        Lc = 60000.0 / (round(60000.0 / L / step) * step)
        cc = float(np.median(t[use] - k[use] * Lc))
        if np.percentile(np.abs(t[use] - (cc + k[use] * Lc)), 90) <= max(tol / 2, np.percentile(
                np.abs(t[use] - (c + k[use] * L)), 90) + 0.5):
            Lr, cr = Lc, cc
            break
    db_idx = np.where(is_db)[0]
    first = int(np.argmax(use))  # first trusted beat
    later = db_idx[db_idx >= first]
    s0 = int(later[0]) if skip_lead and len(later) and later[0] < first + 8 else (first if skip_lead else 0)
    T0 = int(round(cr + k[s0] * Lr))
    err = float(np.percentile(np.abs(t[use] - (cr + k[use] * Lr)), 95))
    g = Segment(s0, len(t) - 1 - s0, T0, Lr, 0, bool(is_db[s0]) or not len(db_idx), round(err, 2))
    assign_meters([g], db_idx, meter_default, meter_fixed)
    return [g]


def merge_steady(segs, t_ms, snapped, tol, strict=True, max_out=0.05, nice=False, check_tol=None):
    """Live segmentation splits whenever a beat strays past the limit, which on real recordings is
    often just detection jitter. Join neighbouring red lines whenever one steady tempo explains
    all their beats (same test as the steady check), and refit the joined line.
    strict=False (the step-tempo pass): a click-tracked song with tempo steps, timed with a live
    drift limit, comes out as dozens of lines following the snap noise (kick here, snare there) and
    slowly drifts off the click. Joined when one tempo explains 70% of the beats and their 9-beat
    running error stays within 1.5x the limit (a live drummer's drift doesn't), then rounded to a
    nice BPM when that fits as well (studio tempo maps use 162 / 153.45, not 161.96)."""
    i = 0
    while i < len(segs) - 1:
        a, b = segs[i], segs[i + 1]
        if a.start_beat + a.n != b.start_beat:
            i += 1
            continue
        lo, hi = a.start_beat, b.start_beat + b.n
        t, sn = t_ms[lo:hi + 1], snapped[lo:hi + 1]
        fit = steady_fit(t, sn, tol, max_out=max_out, strict=strict, check_tol=check_tol) if sn.sum() >= 8 else None
        if fit is None:
            i += 1
            continue
        L, c, k, inl = fit
        if nice:
            base90 = np.percentile(np.abs(t[inl] - (c + k[inl] * L)), 90)
            for step in (1.0, 0.5, 0.25, 0.05, 0.01):
                Lc = 60000.0 / (round(60000.0 / L / step) * step)
                cc = float(np.median(t[inl] - k[inl] * Lc))
                if np.percentile(np.abs(t[inl] - (cc + k[inl] * Lc)), 90) <= base90 + 0.5:
                    L, c = Lc, cc
                    break
        T0 = int(round(c + k[0] * L))
        err = float(np.percentile(np.abs(t[inl] - (c + k[inl] * L)), 95))
        segs[i] = Segment(lo, hi - lo, T0, L, a.meter, a.on_downbeat, round(err, 2))
        del segs[i + 1]
    return segs


def robust_segments(t, is_db, snapped, tv, tol, meter_fixed, min_beats, nice=True, skip_lead=True,
                    max_out=0.3, min_len=16, loose=(1.0,), fb_min=4, check_loose=1.5, trim_run=2):
    """Dense / fast music (metal, blast beats): the tracker and snapper put a good share of beats on
    the wrong hit (off-beats, flams, double-kick 16ths), so a red line that must pass through EVERY
    beat gets re-anchored on bad beats again and again. Instead each red line is the longest stretch
    one constant tempo explains for most confirmed beats (outliers ignored, the tempo checked to hold
    in every 32-beat stretch); its grid is the fit through the agreeing beats. Where no tempo holds for
    `min_len` beats (rubato, accelerando), the strict per-beat segmentation takes over for that piece."""
    N = len(t)
    db_idx = np.where(is_db)[0]
    s = int(db_idx[0]) if skip_lead and len(db_idx) and db_idx[0] < 8 else 0
    segs: list[Segment] = []

    def fit(a, n, ftol):
        if n < min_len or a + n > N - 1:
            return None
        return steady_fit(t[a:a + n + 1], snapped[a:a + n + 1], ftol, max_out=max_out,
                          check_tol=tol * min(ftol / tol, check_loose))

    def longest(a, ftol):
        """Longest stretch from beat a one tempo explains: grow x1.5 while it fits, bisect the edge."""
        n, best = min_len, None
        while a + n <= N - 1:
            f = fit(a, n, ftol)
            if f is None:
                break
            best = (n, f)
            if a + n == N - 1:
                return best
            n = min(N - 1 - a, int(n * 1.5) + 1)
        if best is not None:
            lo, hi = best[0], n
            while hi - lo > 1:
                mid = (lo + hi) // 2
                f = fit(a, mid, ftol)
                if f is not None:
                    lo, best = mid, (mid, f)
                else:
                    hi = mid
        return best

    while s < N - 1:
        best = None
        for x in loose:  # the drift limit first; looser only where nothing fits it
            best = longest(s, tol * x)
            if best is not None:
                break
        if best is None:  # no steady stretch here: strict red lines until a steady stretch can start
            win = min(N, s + min_len + 1)
            g = segment_beats(t[s:win], is_db[s:win], tv[s:win], 4, meter_fixed, max(min_beats, fb_min),
                              nice=nice, skip_lead=False)[0]
            if g.max_err_ms > 2.5 * tol:  # forcing fb_min beats would bridge a beat slip: don't
                g = segment_beats(t[s:win], is_db[s:win], tv[s:win], 4, meter_fixed, min_beats,
                                  nice=nice, skip_lead=False)[0]
            g.start_beat += s
            if segs:
                g.time_ms = max(g.time_ms, segs[-1].time_ms + 1)
            segs.append(g)
            s += g.n
            continue
        n, (L, c, k, inl) = best
        # a tempo change is usually let in by a few beats (outliers are tolerated): the line runs from
        # its first to its last `trim_run` confirmed beats in a row that agree within the drift limit;
        # beats before / after that belong to the tempo before / after the change
        good = np.abs(t[s:s + n + 1] - (c + k[:n + 1] * L)) <= 2.5 * tol
        conf = np.nonzero(snapped[s:s + n + 1])[0]
        gc = good[conf]
        runs = [j for j in range(len(conf) - trim_run + 1) if gc[j:j + trim_run].all()]
        start = int(conf[runs[0]]) if runs else 0
        end = int(conf[runs[-1] + trim_run - 1]) if runs else n
        if end - start < min_len // 2:
            start, end = 0, n
        if end < n:
            n = end
        if start > 0:  # strict red lines for the lead-in, then this line from its first agreeing beat
            for g in segment_beats(t[s:s + start + 1], is_db[s:s + start + 1], tv[s:s + start + 1], 4,
                                   meter_fixed, min_beats, nice=nice, skip_lead=False):
                g.start_beat += s
                if segs:
                    g.time_ms = max(g.time_ms, segs[-1].time_ms + 1)
                segs.append(g)
            s, n, k, inl = s + start, n - start, k[start:], inl[start:]
        if s + n < N - 1:
            for cand in range(n, max(min_len // 2 - 1, n - 4), -1):
                if is_db[s + cand]:
                    n = cand
                    break
        tt, kk, ii = t[s:s + n + 1], k[:n + 1], inl[:n + 1]
        if nice:  # a round BPM when it fits as well (click-tracked songs)
            base = np.percentile(np.abs(tt[ii] - (c + kk[ii] * L)), 90)
            for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
                Lc = 60000.0 / (round(60000.0 / L / step) * step)
                cc = float(np.median(tt[ii] - kk[ii] * Lc))
                if np.percentile(np.abs(tt[ii] - (cc + kk[ii] * Lc)), 90) <= max(tol / 2, base + 0.5):
                    L, c = Lc, cc
                    break
        T0 = int(round(c + kk[0] * L))
        if segs:
            T0 = max(T0, segs[-1].time_ms + 1)
        err = float(np.percentile(np.abs(tt[ii] - (c + kk[ii] * L)), 95))
        segs.append(Segment(s, n, T0, L, 0, bool(is_db[s]), round(err, 2)))
        s += n
    assign_meters(segs, db_idx, 4, meter_fixed)
    return segs


def build_segments(t_ms, mask, snapped, tolv, drift, mode, meter_fixed, min_beats, nice, robust=True, steps=False):
    """Islands first; per island a single steady red line (if it fits or is forced),
    otherwise greedy drift segmentation."""
    segs, kinds = [], []
    for n_isl, (a, b) in enumerate(split_islands(t_ms)):
        # unconfirmed beats at an island's edges (model guesses before the music starts / after
        # it stops) would only add stray red lines: start and end on beats a hit confirmed
        if snapped[a:b].sum() >= 4:
            conf = np.nonzero(snapped[a:b])[0]
            a, b = a + int(conf[0]), a + int(conf[-1]) + 1
        if b - a < 4:  # a stray beat or two before / after a long silence is not a section
            continue
        t, m, sn, tv = t_ms[a:b], mask[a:b], snapped[a:b], tolv[a:b]
        lead = n_isl == 0
        got = None
        if mode in ("auto", "steady") and b - a >= 8:
            got = steady_segment(t, sn, m, drift, mode == "steady", lead, 4, meter_fixed)
        kind = "steady"
        if got is None:
            if robust and mode == "auto" and b - a >= 16:
                got = robust_segments(t, m, sn, tv, drift, meter_fixed, min_beats, nice=nice, skip_lead=lead)
            else:
                got = segment_beats(t, m, tv, 4, meter_fixed, min_beats, nice=nice, skip_lead=lead)
            if mode != "live":
                got = merge_steady(got, t, sn, drift)
            kind = "live"
        for g in got:
            g.start_beat += a
        segs += got
        kinds.append(kind)
    return segs, kinds


def _fit(t, s, n, T0, tv):
    k = np.arange(1, n + 1, dtype=float)
    w = 1.0 / tv[s + 1:s + n + 1] ** 2          # confident (snapped) beats weigh more
    y = t[s + 1:s + n + 1] - T0
    L = float((w * k) @ y / ((w * k) @ k))
    return L, _err(t, s, n, T0, L, tv)


def _err(t, s, n, T0, L, tv):
    """Worst beat error relative to its tolerance (<= 1 means the red line fits)."""
    k = np.arange(0, n + 1, dtype=float)
    return float(np.max(np.abs(T0 + k * L - t[s:s + n + 1]) / tv[s:s + n + 1]))


def _raw_err(t, s, n, T0, L):
    k = np.arange(0, n + 1, dtype=float)
    return float(np.max(np.abs(T0 + k * L - t[s:s + n + 1])))


def _nice_beat_len(t, s, n, T0, L, tv):
    bpm = 60000.0 / L
    for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
        Lr = 60000.0 / (round(bpm / step) * step)
        if _err(t, s, n, T0, Lr, tv) <= 1:
            return Lr
    return None


def segment_beats(t_ms, is_db, tolv, meter_default, meter_fixed, min_beats, lookahead=6, nice=True, skip_lead=True):
    """tolv: per-beat tolerance in ms (unsnapped beats get a looser one)."""
    N = len(t_ms)
    t = t_ms.astype(float)
    tv = np.asarray(tolv, float)
    db_idx = np.where(is_db)[0]
    # start on the first downbeat if it is close to the start
    s = int(db_idx[0]) if skip_lead and len(db_idx) and db_idx[0] < 8 else 0
    T0 = int(round(t[s]))
    segs: list[Segment] = []
    while s < N - 1:
        best_n, fails, n = 1, 0, 1
        while s + n < N:
            _, e = _fit(t, s, n, T0, tv)
            if e <= 1:
                best_n, fails = n, 0
            else:
                fails += 1
                if fails > lookahead:
                    break
            n += 1
        n = max(best_n, min(min_beats, N - 1 - s))
        if s + n < N - 1:  # prefer ending on a downbeat (keeps barlines aligned)
            for cand in range(n, max(0, n - 8), -1):
                if is_db[s + cand] and _fit(t, s, cand, T0, tv)[1] <= 1:
                    n = cand
                    break
        L, e = _fit(t, s, n, T0, tv)
        Ln = _nice_beat_len(t, s, n, T0, L, tv) if nice else None
        if Ln is not None:
            L = Ln
            T1 = int(round(T0 + n * L))
        else:
            T1 = int(round(T0 + n * L))
            L = (T1 - T0) / n  # gapless endpoint math
        segs.append(Segment(s, n, T0, L, 0, bool(is_db[s]), round(_raw_err(t, s, n, T0, L), 2)))
        s, T0 = s + n, T1
    # last segment covers the tail; extend n to 0 already handled
    # meters from downbeat spacing
    assign_meters(segs, db_idx, meter_default, meter_fixed)
    return segs


def assign_meters(segs, db_idx, meter_default, meter_fixed, share=0.9, min_bars=4):
    """Meter per red line: meter_default unless the downbeats inside it clearly show another one (at least
    `min_bars` bars, `share` of them the same length). The tracker's downbeats are noisy: a plain majority vote
    matched the mappers' meters 46% of the time on the benchmark maps, this rule 67% (always 4: 68%)."""
    for g in segs:
        if meter_fixed:
            g.meter = meter_fixed
            continue
        d = db_idx[(db_idx >= g.start_beat) & (db_idx <= g.start_beat + g.n)]
        bars = np.diff(d)
        bars = bars[(bars >= 2) & (bars <= 9)]
        top = int(np.bincount(bars).argmax()) if len(bars) >= min_bars else 0
        g.meter = top if top and np.mean(bars == top) >= share else meter_default


def red_lines(t_ms: list[float], mask: list[bool], snapped: list[bool], tolv: list[float], drift: float,
              mode: str = "auto", meter_fixed: int = 0, min_beats: int = 1, nice: bool = True,
              robust: bool = True) -> tuple[list[dict], list[str]]:
    """Beat times (ms) -> red lines, plain lists in and out. mask: downbeat per beat, snapped: a hit confirmed the
    beat, tolv: per-beat tolerance (ms). Returns (red lines as dicts, section kinds)."""
    # the contract the Rust port keeps: wrong types -> TypeError, lists of different lengths -> ValueError
    num = lambda x: isinstance(x, (int, float))
    lists = (t_ms, mask, snapped, tolv)
    if not (all(isinstance(v, (list, tuple)) for v in lists) and all(map(num, t_ms)) and all(map(num, tolv))
            and all(isinstance(x, bool) for x in [*mask, *snapped]) and num(drift) and isinstance(mode, str)
            and isinstance(meter_fixed, int) and isinstance(min_beats, int) and isinstance(nice, bool)
            and isinstance(robust, bool)):
        raise TypeError("red_lines takes lists of numbers / bools, a number, a str, two ints and two bools")
    if len({len(v) for v in lists}) > 1:
        raise ValueError("t_ms, mask, snapped and tolv must have the same length")
    segs, kinds = build_segments(np.asarray(t_ms, float), np.asarray(mask, bool), np.asarray(snapped, bool),
                                 np.asarray(tolv, float), drift, mode, meter_fixed, min_beats, nice, robust)
    plain = lambda v: v.item() if isinstance(v, np.generic) else v  # numpy scalars -> Python int / float / bool
    return [{k: plain(v) for k, v in asdict(g).items()} for g in segs], list(kinds)
