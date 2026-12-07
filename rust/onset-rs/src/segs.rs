//! The engine's red-line fixes after the red lines are built (auto_osu_bpm.py: baseline_clamp, intro_steady,
//! intro_fix; redlines.py: merge_steady, assign_meters), on the red-line builder's own Rust code
//! (rust/redlines-rs: steady_fit, merge_steady, assign_meters). Red lines cross as tuples
//! (start_beat, n, time_ms, beat_len, meter, on_downbeat, max_err_ms), the Segment fields in order.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use redlines_rs::port::{Seg, assign_meters, merge_steady, round2, steady_fit};

type Row = (usize, usize, i64, f64, i64, bool, f64);

fn segs_in(rows: Vec<Row>) -> Vec<Seg> {
    rows.into_iter()
        .map(|r| Seg { start_beat: r.0, n: r.1, time_ms: r.2, beat_len: r.3, meter: r.4, on_downbeat: r.5, max_err_ms: r.6 })
        .collect()
}

fn segs_out(segs: Vec<Seg>) -> Vec<Row> {
    segs.into_iter()
        .map(|g| (g.start_beat, g.n, g.time_ms, g.beat_len, g.meter, g.on_downbeat, g.max_err_ms))
        .collect()
}

fn bpm(g: &Seg) -> f64 {
    60000.0 / g.beat_len
}

/// Python's `a // b` on floats.
fn floordiv(a: f64, b: f64) -> f64 {
    let mut m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 && ((b < 0.0) != (m < 0.0)) {
        m += b;
        div -= 1.0;
    }
    let _ = m;
    if div == 0.0 {
        return (0.0f64).copysign(a / b);
    }
    let f = div.floor();
    if div - f > 0.5 { f + 1.0 } else { f }
}

fn mean_bool(v: impl Iterator<Item = bool>) -> f64 {
    let (mut n, mut k) = (0usize, 0usize);
    for x in v {
        n += 1;
        k += x as usize;
    }
    k as f64 / n as f64
}

pub fn baseline_clamp(segs: &mut [Seg], base_bpm: f64, tol: f64, short: usize) -> usize {
    let (mut fixed, mut changed) = (0, true);
    while changed {
        changed = false;
        for l in 1..=3 {
            for i in 0..(segs.len() + 1).saturating_sub(l) {
                if segs[i..i + l].iter().any(|g| g.n > short) {
                    continue;
                }
                let refs: Vec<f64> = [i.checked_sub(1), Some(i + l).filter(|&k| k < segs.len())]
                    .into_iter()
                    .flatten()
                    .map(|k| bpm(&segs[k]))
                    .collect();
                if refs.is_empty()
                    || (refs.len() == 2 && (refs[0] / refs[1] - 1.0).abs() > tol)
                    || (refs.len() == 1 && base_bpm > 0.0 && (refs[0] / base_bpm - 1.0).abs() > 0.15)
                {
                    continue; // tempo is changing here
                }
                let r = refs.iter().fold(0.0, |s, x| s + x) / refs.len() as f64;
                let lim = if l == 1 && segs[i].n <= 2 { tol * 0.75 } else { tol }; // a lone 1-2 beat line: 6%
                if segs[i..i + l].iter().all(|g| (bpm(g) / r - 1.0).abs() > lim) {
                    segs[i..i + l].iter_mut().for_each(|g| g.beat_len = 60000.0 / r);
                    fixed += l;
                    changed = true;
                }
            }
        }
    }
    fixed
}

#[allow(clippy::too_many_arguments)]
pub fn intro_steady(segs: &mut Vec<Seg>, t_ms: &[f64], snapped: &[bool], drift: f64, max_ms: f64, near: f64, frac: f64) -> usize {
    if segs.len() < 3 {
        return 0;
    }
    let t0s = segs[0].time_ms as f64;
    let tol = (2.0 * drift).max(12.0);
    for j in (2..segs.len()).rev() {
        // end before segs[j]; longest first
        let te = segs[j].time_ms as f64;
        if te - t0s > max_ms {
            continue;
        }
        let w: Vec<usize> = (0..t_ms.len()).filter(|&i| t_ms[i] >= t0s - 1.0 && t_ms[i] < te - 1.0).collect();
        if w.len() < 16 {
            break;
        }
        let t: Vec<f64> = w.iter().map(|&i| t_ms[i]).collect();
        let sn: Vec<bool> = w.iter().map(|&i| snapped[i]).collect();
        let use_ = if sn.iter().filter(|&&s| s).count() >= 12 { sn.clone() } else { vec![true; t.len()] };
        let Some(fit) = steady_fit(&t, &use_, tol, false, 0.3, false, Some(25.0)) else { continue };
        let (l, c) = (fit.l, fit.c);
        if !l.is_finite() || l <= 0.0 || mean_bool((0..t.len()).map(|i| (t[i] - (c + fit.k[i] * l)).abs() <= near)) < frac {
            continue;
        }
        let start = c + ((t[0] - c) / l).round_ties_even() * l;
        let n = ((te - start) / l).round_ties_even();
        if n < 16.0 || ((te - start) / n - l).abs() * n > tol {
            continue; // must join the next line
        }
        let t0 = start.round_ties_even();
        let lj = (te - t0) / n;
        let err = (0..t.len())
            .filter(|&i| sn[i])
            .map(|i| (t[i] - (t0 + ((t[i] - t0) / lj).round_ties_even() * lj)).abs())
            .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| if x > m || x.is_nan() { x } else { m })))
            .unwrap_or(0.0);
        let g0 = segs[0].clone();
        let joined = Seg { start_beat: g0.start_beat, n: n as usize, time_ms: t0 as i64, beat_len: lj, max_err_ms: round2(err), ..g0 };
        segs.splice(..j, [joined]);
        return j;
    }
    0
}

#[allow(clippy::too_many_arguments)]
pub fn intro_fix(
    segs: &mut Vec<Seg>,
    t_ms: &[f64],
    snapped: &[bool],
    start_ms: f64,
    drift: f64,
    min_n: usize,
    min_snap: f64,
    need: f64,
) -> PyResult<usize> {
    let Some(ai) = segs.iter().position(|g| {
        let (a, b) = (g.start_beat.min(snapped.len()), (g.start_beat + g.n + 1).min(snapped.len()));
        g.n >= min_n && a < b && mean_bool(snapped[a..b].iter().copied()) >= min_snap
    }) else {
        return Ok(0);
    };
    let a_ = segs[ai].clone();
    if a_.meter == 0 {
        return Err(PyValueError::new_err("integer modulo by zero (red line meter 0)"));
    }
    let (l, t) = (a_.beat_len, a_.time_ms as f64);
    let pre: Vec<usize> = (0..t_ms.len()).filter(|&i| t_ms[i] < t - 0.5 * l).collect();
    let s0 = start_ms.max(0.0);
    let mut first = pre.first().map_or(s0, |&i| t_ms[i]);
    if start_ms < t - l {
        first = first.min(s0);
    }
    if t - first < 1.5 * l {
        return Ok(0);
    }
    let mut step = l; // grid the intro beats are judged against (L / 2 when they sit on the off-beat)
    if pre.len() >= 4 {
        let tol = |i: usize| if snapped[i] { (2.0 * drift).max(12.0) } else { 30.0 };
        let on = mean_bool(pre.iter().map(|&i| {
            let x = t_ms[i];
            (x - (t - ((t - x) / l).round_ties_even() * l)).abs() <= tol(i)
        }));
        // beats on the line's beats OR half-way between them = the same tempo
        let h = l / 2.0;
        let half = mean_bool(pre.iter().map(|&i| {
            let x = t_ms[i];
            (x - (t - ((t - x) / h).round_ties_even() * h)).abs() <= tol(i)
        }));
        if on < need && half < need - 0.1 {
            return Ok(0);
        }
        if on < need {
            step = h;
        }
    }
    let meter = a_.meter as f64;
    let mut k = ((t - first) / l - 0.25).ceil();
    let km = (k / meter).ceil() * meter; // prefer whole bars so the barlines continue
    if km - k < meter && t - km * l >= 0.0 {
        k = km;
    }
    k = k.min(floordiv(t, l));
    if k < 1.0 {
        return Ok(0);
    }
    let t0 = (t - k * l).round_ties_even();
    let err = pre
        .iter()
        .filter(|&&i| snapped[i])
        .map(|&i| (t_ms[i] - (t0 + ((t_ms[i] - t0) / step).round_ties_even() * step)).abs())
        .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| if x > m || x.is_nan() { x } else { m })))
        .unwrap_or(0.0);
    let sb = pre.first().copied().unwrap_or(a_.start_beat);
    let k = k as i64;
    if k.rem_euclid(a_.meter) == 0 {
        // whole bars: one red line - the solid one moved back, its beat length kept exactly
        let e = round2(err);
        let seg = Seg { start_beat: sb, n: a_.n + k as usize, time_ms: t0 as i64, max_err_ms: if a_.max_err_ms >= e { a_.max_err_ms } else { e }, ..a_ };
        segs.splice(..=ai, [seg]);
    } else {
        let seg = Seg {
            start_beat: sb,
            n: k as usize,
            time_ms: t0 as i64,
            beat_len: (t - t0) / k as f64,
            meter: a_.meter,
            on_downbeat: false,
            max_err_ms: round2(err),
        };
        segs.splice(..ai, [seg]);
    }
    Ok(ai.max(1))
}

// ----------------------------------------------------------------------------- Python bindings

#[pyfunction(name = "baseline_clamp")]
#[pyo3(signature = (segs, base_bpm, tol=0.08, short=8))]
fn py_baseline_clamp(segs: Vec<Row>, base_bpm: f64, tol: f64, short: usize) -> (Vec<Row>, usize) {
    let mut s = segs_in(segs);
    let n = baseline_clamp(&mut s, base_bpm, tol, short);
    (segs_out(s), n)
}

fn check(t: &[f64], s: &[bool]) -> PyResult<()> {
    if t.len() == s.len() { Ok(()) } else { Err(PyValueError::new_err("t_ms and snapped must have the same length")) }
}

#[pyfunction(name = "intro_steady")]
#[pyo3(signature = (segs, t_ms, snapped, drift, max_ms=90000.0, near=20.0, frac=0.9))]
fn py_intro_steady(
    segs: Vec<Row>,
    t_ms: Vec<f64>,
    snapped: Vec<bool>,
    drift: f64,
    max_ms: f64,
    near: f64,
    frac: f64,
) -> PyResult<(Vec<Row>, usize)> {
    check(&t_ms, &snapped)?;
    let mut s = segs_in(segs);
    let n = intro_steady(&mut s, &t_ms, &snapped, drift, max_ms, near, frac);
    Ok((segs_out(s), n))
}

#[pyfunction(name = "intro_fix")]
#[pyo3(signature = (segs, t_ms, snapped, start_ms, drift, min_n=16, min_snap=0.7, need=0.8))]
#[allow(clippy::too_many_arguments)]
fn py_intro_fix(
    segs: Vec<Row>,
    t_ms: Vec<f64>,
    snapped: Vec<bool>,
    start_ms: f64,
    drift: f64,
    min_n: usize,
    min_snap: f64,
    need: f64,
) -> PyResult<(Vec<Row>, usize)> {
    check(&t_ms, &snapped)?;
    let mut s = segs_in(segs);
    let n = intro_fix(&mut s, &t_ms, &snapped, start_ms, drift, min_n, min_snap, need)?;
    Ok((segs_out(s), n))
}

#[pyfunction(name = "merge_steady")]
#[pyo3(signature = (segs, t_ms, snapped, tol, strict=true, max_out=0.05, nice=false, check_tol=None))]
#[allow(clippy::too_many_arguments)]
fn py_merge_steady(
    segs: Vec<Row>,
    t_ms: Vec<f64>,
    snapped: Vec<bool>,
    tol: f64,
    strict: bool,
    max_out: f64,
    nice: bool,
    check_tol: Option<f64>,
) -> PyResult<Vec<Row>> {
    check(&t_ms, &snapped)?;
    if t_ms.is_empty() {
        return Ok(segs);
    }
    Ok(segs_out(merge_steady(segs_in(segs), &t_ms, &snapped, tol, strict, max_out, nice, check_tol)))
}

#[pyfunction(name = "assign_meters")]
#[pyo3(signature = (segs, db_idx, meter_default, meter_fixed))]
fn py_assign_meters(segs: Vec<Row>, db_idx: Vec<usize>, meter_default: i64, meter_fixed: i64) -> Vec<Row> {
    let mut s = segs_in(segs);
    assign_meters(&mut s, &db_idx, meter_default, meter_fixed);
    segs_out(s)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_baseline_clamp, m)?)?;
    m.add_function(wrap_pyfunction!(py_intro_steady, m)?)?;
    m.add_function(wrap_pyfunction!(py_intro_fix, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_steady, m)?)?;
    m.add_function(wrap_pyfunction!(py_assign_meters, m)?)?;
    Ok(())
}
