//! The Rust port of `redlines.py`: beat times (ms) -> osu! red lines.
//!
//! Follows the Python line by line. Numeric details kept on purpose:
//! - `np.round` / Python `round()` round halves to even (`round_ties_even`);
//! - Python `round(x, 2)` is correctly rounded (`round2`);
//! - `np.percentile` is numpy's linear method with its two-sided lerp (`percentile`);
//! - scipy `median_filter(mode="nearest")` repeats the edge values (`median_filter`).
//!
//! `np.polyfit` (an SVD least squares) and numpy's dot products are matched to rounding only,
//! which `diff --float-tolerance` allows.

#![forbid(unsafe_code)]

use serde_json::{Value, json};

#[derive(Clone, Debug)]
pub struct Seg {
    pub start_beat: usize,
    pub n: usize,
    pub time_ms: i64,
    pub beat_len: f64,
    pub meter: i64,
    pub on_downbeat: bool,
    pub max_err_ms: f64,
}

pub struct Fit {
    pub l: f64,
    pub c: f64,
    pub k: Vec<f64>,
    pub inl: Vec<bool>,
}

const NICE_STEPS: [f64; 6] = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01];

/// `np.round(x)` and Python `round(x)`: halves to even.
fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

/// Python `round(x, 2)` on a float: the nearest 2-decimal value, ties to even.
pub fn round2(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.2}").parse().unwrap_or(x)
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

/// `np.median`.
fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let s = sorted(v);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// `np.percentile(v, p)` with numpy's default linear method.
fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let s = sorted(v);
    let n = s.len();
    let vi = (n as f64 - 1.0) * (p / 100.0);
    if vi >= (n - 1) as f64 {
        return s[n - 1];
    }
    let lo = vi.floor();
    let g = vi - lo;
    let (a, b) = (s[lo as usize], s[lo as usize + 1]);
    let d = b - a;
    if g >= 0.5 {
        b - d * (1.0 - g)
    } else {
        a + d * g
    }
}

/// scipy `median_filter(x, size, mode="nearest")` for an odd `size`.
fn median_filter(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len() as isize;
    let h = (size / 2) as isize;
    (0..n)
        .map(|i| {
            let w: Vec<f64> = (-h..=h)
                .map(|j| x[(i + j).clamp(0, n - 1) as usize])
                .collect();
            sorted(&w)[h as usize]
        })
        .collect()
}

fn diff(v: &[f64]) -> Vec<f64> {
    v.windows(2).map(|w| w[1] - w[0]).collect()
}

fn count(v: &[bool]) -> usize {
    v.iter().filter(|&&b| b).count()
}

fn pick<T: Copy>(v: &[T], m: &[bool]) -> Vec<T> {
    v.iter()
        .zip(m)
        .filter(|&(_, &keep)| keep)
        .map(|(&x, _)| x)
        .collect()
}

fn indices(m: &[bool]) -> Vec<usize> {
    m.iter()
        .enumerate()
        .filter(|&(_, &b)| b)
        .map(|(i, _)| i)
        .collect()
}

/// `np.polyfit(x, y, 1)` -> (slope, intercept), least squares on centred data.
fn polyfit1(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let (xm, ym) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        sxy += (a - xm) * (b - ym);
        sxx += (a - xm) * (a - xm);
    }
    let slope = sxy / sxx;
    (slope, ym - slope * xm)
}

/// |t[i] - (c + k[i] * l)| for the beats in `m`.
fn abs_res(t: &[f64], k: &[f64], m: &[bool], c: f64, l: f64) -> Vec<f64> {
    (0..t.len())
        .filter(|&i| m[i])
        .map(|i| (t[i] - (c + k[i] * l)).abs())
        .collect()
}

/// A round BPM when it fits as well: `60000 / (round(60000 / L / step) * step)`.
fn nice_len(l: f64, step: f64) -> f64 {
    60000.0 / (rint(60000.0 / l / step) * step)
}

pub fn steady_fit(
    t: &[f64],
    use_: &[bool],
    tol: f64,
    force: bool,
    max_out: f64,
    strict: bool,
    check_tol: Option<f64>,
) -> Option<Fit> {
    let nuse = count(use_);
    if nuse < 8 {
        return None;
    }
    let tu = pick(t, use_);
    let l0 = median(&diff(&tu));
    if l0 <= 0.0 {
        return None;
    }
    let numbered = |c: f64, l: f64, within: &[bool]| -> (Vec<f64>, Vec<bool>) {
        let k: Vec<f64> = t.iter().map(|&x| rint((x - c) / l)).collect();
        let inl = (0..t.len())
            .map(|i| within[i] && (t[i] - (c + k[i] * l)).abs() <= 2.5 * tol)
            .collect();
        (k, inl)
    };
    let grow = |seed: usize| -> Option<(f64, f64, Vec<bool>)> {
        let (mut l, mut c) = (l0, tu[seed]);
        let mut span = 8usize;
        loop {
            let (lo_t, hi_t) = (
                tu[seed.saturating_sub(span)],
                tu[(seed + span).min(tu.len() - 1)],
            );
            let win: Vec<bool> = (0..t.len())
                .map(|i| use_[i] && t[i] >= lo_t && t[i] <= hi_t)
                .collect();
            for _ in 0..3 {
                let (k, inl) = numbered(c, l, &win);
                let mut ks = pick(&k, &inl);
                ks.sort_by(f64::total_cmp);
                ks.dedup();
                if ks.len() < 8 {
                    return None;
                }
                (l, c) = polyfit1(&pick(&k, &inl), &pick(t, &inl));
            }
            if seed <= span && seed + span >= tu.len() - 1 {
                let (_, inl) = numbered(c, l, use_);
                return Some((l, c, inl));
            }
            span *= 2;
        }
    };
    let mut best: Option<(f64, f64, Vec<bool>)> = None;
    for q in [0.1, 0.3, 0.5, 0.7, 0.9] {
        if let Some(g) = grow((q * (tu.len() - 1) as f64) as usize)
            && best.as_ref().is_none_or(|b| count(&g.2) > count(&b.2))
        {
            best = Some(g);
        }
    }
    let (l, c, inl) = best?;
    let k: Vec<f64> = t.iter().map(|&x| rint((x - c) / l)).collect();
    let res: Vec<f64> = (0..t.len()).map(|i| t[i] - (c + k[i] * l)).collect();
    let ct = check_tol.unwrap_or(tol);
    if !force {
        // 1) the tempo must hold in every 32-beat stretch (spacing from pairs of beats)
        for seg in tu.chunks(32) {
            if seg.len() < 12 {
                continue;
            }
            let mut sl = Vec::new();
            for i in 0..seg.len() {
                for j in (i + 4..seg.len()).step_by(3) {
                    let n = (seg[j] - seg[i]) / l;
                    let r = rint(n);
                    if r > 0.0 && (n - r).abs() < 0.2 {
                        sl.push((seg[j] - seg[i]) / r);
                    }
                }
            }
            if sl.len() >= 10 && (median(&sl) - l).abs() * seg.len() as f64 > 2.0 * ct {
                return None;
            }
        }
        // 2) most beats agree, and the agreeing ones don't wander
        let base = pick(&res, if strict { use_ } else { &inl });
        let trend = median_filter(&base, 9.min(base.len() | 1));
        let worst = trend.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x.abs()));
        let res_inl: Vec<f64> = pick(&res, &inl).iter().map(|x| x.abs()).collect();
        if (count(&inl) as f64) < (1.0 - max_out) * nuse as f64
            || worst > if strict { 1.0 } else { 1.5 } * ct
            || percentile(&res_inl, 90.0) > 2.5 * tol
        {
            return None;
        }
    }
    Some(Fit { l, c, k, inl })
}

#[allow(clippy::too_many_arguments)]
fn steady_segment(
    t: &[f64],
    snapped: &[bool],
    is_db: &[bool],
    tol: f64,
    force: bool,
    skip_lead: bool,
    meter_default: i64,
    meter_fixed: i64,
) -> Option<Vec<Seg>> {
    let all = vec![true; t.len()];
    let use0 = if count(snapped) >= 8 { snapped } else { &all };
    let Fit { l, c, k, inl: use_ } = steady_fit(t, use0, tol, force, 0.5, false, None)?;
    let (mut lr, mut cr) = (l, c);
    let p90 = percentile(&abs_res(t, &k, &use_, c, l), 90.0);
    for step in NICE_STEPS {
        let lc = nice_len(l, step);
        let cc = median(
            &(0..t.len())
                .filter(|&i| use_[i])
                .map(|i| t[i] - k[i] * lc)
                .collect::<Vec<_>>(),
        );
        if percentile(&abs_res(t, &k, &use_, cc, lc), 90.0) <= (tol / 2.0).max(p90 + 0.5) {
            (lr, cr) = (lc, cc);
            break;
        }
    }
    let db_idx = indices(is_db);
    let first = use_.iter().position(|&u| u).unwrap_or(0);
    let later: Vec<usize> = db_idx.iter().copied().filter(|&d| d >= first).collect();
    let s0 = if skip_lead && !later.is_empty() && later[0] < first + 8 {
        later[0]
    } else if skip_lead {
        first
    } else {
        0
    };
    let t0 = rint(cr + k[s0] * lr) as i64;
    let err = percentile(&abs_res(t, &k, &use_, cr, lr), 95.0);
    let mut g = vec![Seg {
        start_beat: s0,
        n: t.len() - 1 - s0,
        time_ms: t0,
        beat_len: lr,
        meter: 0,
        on_downbeat: is_db[s0] || db_idx.is_empty(),
        max_err_ms: round2(err),
    }];
    assign_meters(&mut g, &db_idx, meter_default, meter_fixed);
    Some(g)
}

#[allow(clippy::too_many_arguments)]
pub fn merge_steady(
    mut segs: Vec<Seg>,
    t_ms: &[f64],
    snapped: &[bool],
    tol: f64,
    strict: bool,
    max_out: f64,
    nice: bool,
    check_tol: Option<f64>,
) -> Vec<Seg> {
    let mut i = 0;
    while i + 1 < segs.len() {
        let (a, b) = (&segs[i], &segs[i + 1]);
        if a.start_beat + a.n != b.start_beat {
            i += 1;
            continue;
        }
        let (lo, hi) = (a.start_beat, b.start_beat + b.n);
        if lo >= t_ms.len() {
            i += 1;
            continue;
        }
        let end = hi.min(t_ms.len() - 1);
        let (t, sn) = (&t_ms[lo..=end], &snapped[lo..=end]);
        let fit = if count(sn) >= 8 {
            steady_fit(t, sn, tol, false, max_out, strict, check_tol)
        } else {
            None
        };
        let Some(Fit {
            mut l,
            mut c,
            k,
            inl,
        }) = fit
        else {
            i += 1;
            continue;
        };
        if nice {
            let base90 = percentile(&abs_res(t, &k, &inl, c, l), 90.0);
            for step in [1.0, 0.5, 0.25, 0.05, 0.01] {
                let lc = nice_len(l, step);
                let cc = median(
                    &(0..t.len())
                        .filter(|&j| inl[j])
                        .map(|j| t[j] - k[j] * lc)
                        .collect::<Vec<_>>(),
                );
                if percentile(&abs_res(t, &k, &inl, cc, lc), 90.0) <= base90 + 0.5 {
                    (l, c) = (lc, cc);
                    break;
                }
            }
        }
        let err = percentile(&abs_res(t, &k, &inl, c, l), 95.0);
        segs[i] = Seg {
            start_beat: lo,
            n: hi - lo,
            time_ms: rint(c + k[0] * l) as i64,
            beat_len: l,
            meter: a.meter,
            on_downbeat: a.on_downbeat,
            max_err_ms: round2(err),
        };
        segs.remove(i + 1);
    }
    segs
}

#[allow(clippy::too_many_arguments)]
fn robust_segments(
    t: &[f64],
    is_db: &[bool],
    snapped: &[bool],
    tv: &[f64],
    tol: f64,
    meter_fixed: i64,
    min_beats: i64,
    nice: bool,
    skip_lead: bool,
) -> Vec<Seg> {
    // the Python defaults: max_out=0.3, min_len=16, loose=(1.0,), fb_min=4, check_loose=1.5, trim_run=2
    let (max_out, min_len, fb_min, check_loose, trim_run) = (0.3, 16usize, 4i64, 1.5, 2usize);
    let nn = t.len();
    let db_idx = indices(is_db);
    let mut s = if skip_lead && !db_idx.is_empty() && db_idx[0] < 8 {
        db_idx[0]
    } else {
        0
    };
    let mut segs: Vec<Seg> = Vec::new();
    let fit = |a: usize, n: usize, ftol: f64| -> Option<Fit> {
        if n < min_len || a + n > nn - 1 {
            return None;
        }
        steady_fit(
            &t[a..=a + n],
            &snapped[a..=a + n],
            ftol,
            false,
            max_out,
            false,
            Some(tol * (ftol / tol).min(check_loose)),
        )
    };
    let longest = |a: usize, ftol: f64| -> Option<(usize, Fit)> {
        let (mut n, mut best) = (min_len, None);
        while a + n < nn {
            let Some(f) = fit(a, n, ftol) else { break };
            best = Some((n, f));
            if a + n == nn - 1 {
                return best;
            }
            n = (nn - 1 - a).min((n as f64 * 1.5) as usize + 1);
        }
        if let Some((b0, _)) = &best {
            let (mut lo, mut hi) = (*b0, n);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if let Some(f) = fit(a, mid, ftol) {
                    lo = mid;
                    best = Some((mid, f));
                } else {
                    hi = mid;
                }
            }
        }
        best
    };
    let push = |segs: &mut Vec<Seg>, mut g: Seg| {
        if let Some(last) = segs.last() {
            g.time_ms = g.time_ms.max(last.time_ms + 1);
        }
        segs.push(g);
    };
    while s + 1 < nn {
        let Some((
            mut n,
            Fit {
                mut l,
                mut c,
                mut k,
                mut inl,
            },
        )) = longest(s, tol)
        else {
            // no steady stretch here: strict red lines until a steady stretch can start
            let win = nn.min(s + min_len + 1);
            let mut g = segment_beats(
                &t[s..win],
                &is_db[s..win],
                &tv[s..win],
                4,
                meter_fixed,
                min_beats.max(fb_min),
                nice,
                false,
            )
            .swap_remove(0);
            if g.max_err_ms > 2.5 * tol {
                g = segment_beats(
                    &t[s..win],
                    &is_db[s..win],
                    &tv[s..win],
                    4,
                    meter_fixed,
                    min_beats,
                    nice,
                    false,
                )
                .swap_remove(0);
            }
            g.start_beat += s;
            let step = g.n;
            push(&mut segs, g);
            s += step;
            continue;
        };
        // the line runs from its first to its last `trim_run` agreeing confirmed beats in a row
        let good: Vec<bool> = (0..=n)
            .map(|j| (t[s + j] - (c + k[j] * l)).abs() <= 2.5 * tol)
            .collect();
        let conf: Vec<usize> = (0..=n).filter(|&j| snapped[s + j]).collect();
        let runs: Vec<usize> = (0..(conf.len() + 1).saturating_sub(trim_run))
            .filter(|&j| (j..j + trim_run).all(|x| good[conf[x]]))
            .collect();
        let (mut start, mut end) = match (runs.first(), runs.last()) {
            (Some(&r0), Some(&r1)) => (conf[r0], conf[r1 + trim_run - 1]),
            _ => (0, n),
        };
        if end - start < min_len / 2 {
            (start, end) = (0, n);
        }
        if end < n {
            n = end;
        }
        if start > 0 {
            let r = s..=s + start;
            for mut g in segment_beats(
                &t[r.clone()],
                &is_db[r.clone()],
                &tv[r],
                4,
                meter_fixed,
                min_beats,
                nice,
                false,
            ) {
                g.start_beat += s;
                push(&mut segs, g);
            }
            (s, n) = (s + start, n - start);
            k.drain(..start);
            inl.drain(..start);
        }
        if s + n < nn - 1 {
            let lo = (min_len as isize / 2 - 1).max(n as isize - 4);
            if let Some(cand) = ((lo + 1).max(0) as usize..=n)
                .rev()
                .find(|&cand| is_db[s + cand])
            {
                n = cand;
            }
        }
        let (tt, kk, ii) = (&t[s..=s + n], &k[..=n], &inl[..=n]);
        if nice {
            let base = percentile(&abs_res(tt, kk, ii, c, l), 90.0);
            for step in NICE_STEPS {
                let lc = nice_len(l, step);
                let cc = median(
                    &(0..tt.len())
                        .filter(|&j| ii[j])
                        .map(|j| tt[j] - kk[j] * lc)
                        .collect::<Vec<_>>(),
                );
                if percentile(&abs_res(tt, kk, ii, cc, lc), 90.0) <= (tol / 2.0).max(base + 0.5) {
                    (l, c) = (lc, cc);
                    break;
                }
            }
        }
        let err = percentile(&abs_res(tt, kk, ii, c, l), 95.0);
        let g = Seg {
            start_beat: s,
            n,
            time_ms: rint(c + kk[0] * l) as i64,
            beat_len: l,
            meter: 0,
            on_downbeat: is_db[s],
            max_err_ms: round2(err),
        };
        push(&mut segs, g);
        s += n;
    }
    assign_meters(&mut segs, &db_idx, 4, meter_fixed);
    segs
}

/// Worst beat error of a line from `t0` at `l` ms per beat, relative to each beat's tolerance
/// (`tv = None`: in ms).
fn line_err(t: &[f64], s: usize, n: usize, t0: f64, l: f64, tv: Option<&[f64]>) -> f64 {
    (0..=n).fold(f64::NEG_INFINITY, |m, j| {
        let e = (t0 + j as f64 * l - t[s + j]).abs();
        m.max(tv.map_or(e, |tv| e / tv[s + j]))
    })
}

/// `_fit`: the weighted beat length from `t0` over beats s+1..=s+n, and its relative error.
fn fit_line(t: &[f64], s: usize, n: usize, t0: f64, tv: &[f64]) -> (f64, f64) {
    let (mut num, mut den) = (0.0, 0.0);
    for j in 1..=n {
        let wk = 1.0 / (tv[s + j] * tv[s + j]) * j as f64;
        num += wk * (t[s + j] - t0);
        den += wk * j as f64;
    }
    let l = num / den;
    (l, line_err(t, s, n, t0, l, Some(tv)))
}

#[allow(clippy::too_many_arguments)]
fn segment_beats(
    t: &[f64],
    is_db: &[bool],
    tv: &[f64],
    meter_default: i64,
    meter_fixed: i64,
    min_beats: i64,
    nice: bool,
    skip_lead: bool,
) -> Vec<Seg> {
    let lookahead = 6;
    let nn = t.len();
    let db_idx = indices(is_db);
    let mut s = if skip_lead && !db_idx.is_empty() && db_idx[0] < 8 {
        db_idx[0]
    } else {
        0
    };
    let mut t0 = rint(t[s]) as i64;
    let mut segs = Vec::new();
    while s + 1 < nn {
        let (mut best_n, mut fails, mut n) = (1usize, 0, 1usize);
        while s + n < nn {
            if fit_line(t, s, n, t0 as f64, tv).1 <= 1.0 {
                (best_n, fails) = (n, 0);
            } else {
                fails += 1;
                if fails > lookahead {
                    break;
                }
            }
            n += 1;
        }
        n = (best_n as i64).max(min_beats.min((nn - 1 - s) as i64)) as usize;
        if s + n < nn - 1 {
            // prefer ending on a downbeat (keeps barlines aligned)
            let lo = n.saturating_sub(8);
            if let Some(cand) = (lo + 1..=n)
                .rev()
                .find(|&c| is_db[s + c] && fit_line(t, s, c, t0 as f64, tv).1 <= 1.0)
            {
                n = cand;
            }
        }
        let (mut l, _) = fit_line(t, s, n, t0 as f64, tv);
        let ln = if nice {
            NICE_STEPS
                .iter()
                .map(|&step| 60000.0 / (rint(60000.0 / l / step) * step))
                .find(|&lr| line_err(t, s, n, t0 as f64, lr, Some(tv)) <= 1.0)
        } else {
            None
        };
        let t1;
        if let Some(lr) = ln {
            l = lr;
            t1 = rint(t0 as f64 + n as f64 * l) as i64;
        } else {
            t1 = rint(t0 as f64 + n as f64 * l) as i64;
            l = (t1 - t0) as f64 / n as f64; // gapless endpoint math
        }
        segs.push(Seg {
            start_beat: s,
            n,
            time_ms: t0,
            beat_len: l,
            meter: 0,
            on_downbeat: is_db[s],
            max_err_ms: round2(line_err(t, s, n, t0 as f64, l, None)),
        });
        (s, t0) = (s + n, t1);
    }
    assign_meters(&mut segs, &db_idx, meter_default, meter_fixed);
    segs
}

/// meter_default unless the downbeats inside a line clearly show another meter
/// (>= 4 bars of 2-9 beats, 90% of them the same length).
pub fn assign_meters(segs: &mut [Seg], db_idx: &[usize], meter_default: i64, meter_fixed: i64) {
    for g in segs {
        if meter_fixed != 0 {
            g.meter = meter_fixed;
            continue;
        }
        let d: Vec<usize> = db_idx
            .iter()
            .copied()
            .filter(|&x| x >= g.start_beat && x <= g.start_beat + g.n)
            .collect();
        let bars: Vec<usize> = d
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|b| (2..=9).contains(b))
            .collect();
        let mut top = 0;
        if bars.len() >= 4 {
            let mut c = [0usize; 10];
            for &b in &bars {
                c[b] += 1;
            }
            top = (0..10).fold(0, |best, v| if c[v] > c[best] { v } else { best });
        }
        let share = bars.iter().filter(|&&b| b == top).count() as f64 / bars.len().max(1) as f64;
        g.meter = if top != 0 && share >= 0.9 {
            top as i64
        } else {
            meter_default
        };
    }
}

fn split_islands(t: &[f64]) -> Vec<(usize, usize)> {
    if t.len() < 3 {
        return vec![(0, t.len())];
    }
    let ibi = diff(t);
    let med = median_filter(&ibi, 9);
    let big = 2000.0f64.max(4.0 * median(&ibi));
    let mut edges = vec![0];
    edges.extend(
        (0..ibi.len())
            .filter(|&i| ibi[i] > 1.75 * med[i] || ibi[i] > big)
            .map(|i| i + 1),
    );
    edges.push(t.len());
    edges
        .windows(2)
        .filter(|w| w[1] - w[0] >= 2)
        .map(|w| (w[0], w[1]))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_segments(
    t_ms: &[f64],
    mask: &[bool],
    snapped: &[bool],
    tolv: &[f64],
    drift: f64,
    mode: &str,
    meter_fixed: i64,
    min_beats: i64,
    nice: bool,
    robust: bool,
) -> (Vec<Seg>, Vec<String>) {
    let (mut segs, mut kinds) = (Vec::new(), Vec::new());
    for (n_isl, (mut a, mut b)) in split_islands(t_ms).into_iter().enumerate() {
        // start and end on beats a hit confirmed
        let conf = indices(&snapped[a..b]);
        if conf.len() >= 4 {
            (a, b) = (a + conf[0], a + conf[conf.len() - 1] + 1);
        }
        if b - a < 4 {
            continue;
        }
        let (t, m, sn, tv) = (&t_ms[a..b], &mask[a..b], &snapped[a..b], &tolv[a..b]);
        let lead = n_isl == 0;
        let mut got = None;
        if (mode == "auto" || mode == "steady") && b - a >= 8 {
            got = steady_segment(t, sn, m, drift, mode == "steady", lead, 4, meter_fixed);
        }
        let mut kind = "steady";
        let mut got = match got {
            Some(g) => g,
            None => {
                let mut g = if robust && mode == "auto" && b - a >= 16 {
                    robust_segments(t, m, sn, tv, drift, meter_fixed, min_beats, nice, lead)
                } else {
                    segment_beats(t, m, tv, 4, meter_fixed, min_beats, nice, lead)
                };
                if mode != "live" {
                    g = merge_steady(g, t, sn, drift, true, 0.05, false, None);
                }
                kind = "live";
                g
            }
        };
        for g in &mut got {
            g.start_beat += a;
        }
        segs.extend(got);
        kinds.push(kind.to_string());
    }
    (segs, kinds)
}

/// Port of `red_lines` (`redlines.py:404`).
///
/// `mode` defaults to `"auto"` in the source.
///
/// `meter_fixed` defaults to `0` in the source.
///
/// `min_beats` defaults to `1` in the source.
///
/// `nice` defaults to `True` in the source.
///
/// `robust` defaults to `True` in the source.
#[allow(clippy::too_many_arguments)]
pub fn red_lines(
    t_ms: Vec<f64>,
    mask: Vec<bool>,
    snapped: Vec<bool>,
    tolv: Vec<f64>,
    drift: f64,
    mode: String,
    meter_fixed: i64,
    min_beats: i64,
    nice: bool,
    robust: bool,
) -> Result<serde_json::Value, String> {
    let n = t_ms.len();
    if mask.len() != n || snapped.len() != n || tolv.len() != n {
        return Err("ValueError: t_ms, mask, snapped and tolv must have the same length".into());
    }
    let (segs, kinds) = build_segments(
        &t_ms,
        &mask,
        &snapped,
        &tolv,
        drift,
        &mode,
        meter_fixed,
        min_beats,
        nice,
        robust,
    );
    let segs: Vec<Value> = segs
        .iter()
        .map(|g| {
            json!({"start_beat": g.start_beat, "n": g.n, "time_ms": g.time_ms, "beat_len": g.beat_len,
                   "meter": g.meter, "on_downbeat": g.on_downbeat, "max_err_ms": g.max_err_ms})
        })
        .collect();
    Ok(json!({"$tuple": [segs, kinds]})) // a Python tuple, as the bridge marks it
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_and_python_rounding() {
        // Python: round(0.125, 2) == 0.12, round(0.375, 2) == 0.38, round(2.675, 2) == 2.67, round(1.005, 2) == 1.0
        assert_eq!(
            [0.125, 0.375, 2.675, 1.005].map(round2),
            [0.12, 0.38, 2.67, 1.0]
        );
        assert_eq!([0.5, 1.5, 2.5, -0.5].map(rint), [0.0, 2.0, 2.0, -0.0]);
    }

    #[test]
    fn numpy_percentile_and_median() {
        let v = [1.0, 7.0, 3.0, 4.0, 10.0];
        // np.percentile(v, 90) == 8.8, np.percentile(v, 95) == 9.4, np.median(v) == 4.0
        assert!((percentile(&v, 90.0) - 8.8).abs() < 1e-12);
        assert!((percentile(&v, 95.0) - 9.4).abs() < 1e-12);
        assert_eq!(median(&v), 4.0);
        assert_eq!(median(&[1.0, 2.0, 3.0, 10.0]), 2.5);
        // scipy median_filter([5, 1, 9, 2, 8], size=3, mode="nearest") == [5, 5, 2, 8, 8]
        assert_eq!(
            median_filter(&[5.0, 1.0, 9.0, 2.0, 8.0], 3),
            vec![5.0, 5.0, 2.0, 8.0, 8.0]
        );
    }
}
