//! The engine's beat clean-up and drum-hit snapping (auto_osu_bpm.py), line by line, with numpy's numbers:
//! - `np.mean` / `np.median` of float32 stay float32 (numpy's pairwise sum), so do the snap thresholds
//!   (numpy 2 keeps `0.12 * float32` in float32);
//! - `np.round` / `round()` round halves to even; `np.arange` with a float step is numpy's fill
//!   (start + i * (second - start));
//! - scipy `median_filter` (mode "nearest"), `maximum_filter1d` and `gaussian_filter1d` (mode "reflect",
//!   its symmetric-kernel sum order) are exact.
//!
//! Only `np.exp` / `np.log10` (libm vs numpy's own) and the tie order of `np.histogram`'s unstable sort can
//! differ in the last bit; they feed argmax / threshold choices, so the beats come out the same.

use crate::{SR, pairwise_sum};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::cmp::Ordering;

fn cmp(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(cmp);
    s
}

/// `np.median` of float64.
fn median(v: &[f64]) -> f64 {
    let s = sorted(v);
    let n = s.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => s[n / 2],
        _ => (s[n / 2 - 1] + s[n / 2]) / 2.0,
    }
}

/// `np.median` of float32 (the two middle values averaged in float32).
fn median32(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = s.len();
    match n {
        0 => f32::NAN,
        _ if n % 2 == 1 => s[n / 2],
        _ => (s[n / 2 - 1] + s[n / 2]) / 2.0,
    }
}

/// `np.mean` of float32.
fn mean32(v: &[f32]) -> f32 {
    (0f32 + pairwise_sum(v)) / v.len() as f32
}

/// scipy `median_filter(x, size, mode="nearest")`, odd size.
fn median_filter(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len() as isize;
    let h = (size / 2) as isize;
    (0..n)
        .map(|i| sorted(&(-h..=h).map(|j| x[(i + j).clamp(0, n - 1) as usize]).collect::<Vec<_>>())[h as usize])
        .collect()
}

/// scipy `maximum_filter1d(x, size)` for an odd size (any mode that reflects: the edge window is the clamped one).
fn maximum_filter(x: &[f32], size: usize) -> Vec<f32> {
    let n = x.len();
    let h = size / 2;
    let mut out = Vec::with_capacity(n);
    let mut q = std::collections::VecDeque::<usize>::new(); // indices, values decreasing
    let mut next = 0;
    for i in 0..n {
        while next < n && next <= i + h {
            while q.back().is_some_and(|&k| x[k] <= x[next]) {
                q.pop_back();
            }
            q.push_back(next);
            next += 1;
        }
        while q.front().is_some_and(|&k| k + h < i) {
            q.pop_front();
        }
        out.push(x[q[0]]);
    }
    out
}

fn diff(v: &[f64]) -> Vec<f64> {
    v.windows(2).map(|w| w[1] - w[0]).collect()
}

fn argsort(v: &[f64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..v.len()).collect();
    o.sort_by(|&a, &b| cmp(&v[a], &v[b])); // stable, like kind="stable"
    o
}

/// Sorts beats (stable) and carries the flags along.
fn sort3(b: &mut Vec<f64>, m: &mut Vec<bool>, s: &mut Vec<bool>) {
    let o = argsort(b);
    *b = o.iter().map(|&i| b[i]).collect();
    *m = o.iter().map(|&i| m[i]).collect();
    *s = o.iter().map(|&i| s[i]).collect();
}

/// First index of the first max (`np.argmax`).
fn argmax<T: PartialOrd + Copy>(v: &[T]) -> usize {
    let mut j = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[j] {
            j = i;
        }
    }
    j
}

/// `b0 + (b1 - b0) * np.arange(1, k) / k`
fn fill_between(b0: f64, b1: f64, k: usize) -> impl Iterator<Item = f64> {
    (1..k).map(move |j| b0 + (b1 - b0) * j as f64 / k as f64)
}

/// `np.arange(start, stop, step)` for floats.
fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    if len.is_nan() || len <= 0.0 {
        return vec![];
    }
    let len = len as usize;
    let delta = (start + step) - start;
    (0..len).map(|i| if i == 1 { start + step } else { start + i as f64 * delta }).collect()
}

/// Start of the first run of 8 beats in a row with gaps < 2 s.
fn first_run(b: &[f64]) -> Option<usize> {
    let ok: Vec<bool> = b.windows(2).map(|w| w[1] - w[0] < 2.0).collect();
    ok.windows(7).position(|w| w.iter().all(|&x| x))
}

// ----------------------------------------------------------------------------- beat clean-up (batch 1)

pub fn clean_beats(mut b: Vec<f64>, mut m: Vec<bool>, mut sn: Vec<bool>, win: usize) -> (Vec<f64>, Vec<bool>, Vec<bool>) {
    for _ in 0..3 {
        if b.len() < 4 {
            break;
        }
        let ibi = diff(&b);
        let med = median_filter(&ibi, win);
        let mut drop: Vec<usize> = vec![];
        for i in 0..ibi.len() {
            if ibi[i] >= 0.55 * med[i] {
                continue;
            }
            let mut best: Option<(bool, f64, usize)> = None;
            for j in [i, i + 1] {
                if drop.contains(&j) || j == 0 || j == b.len() - 1 {
                    continue;
                }
                let c = (sn[j], ((b[j + 1] - b[j - 1]) - med[i]).abs(), j);
                if best.is_none_or(|x| (c.0, c.1, c.2).partial_cmp(&(x.0, x.1, x.2)) == Some(Ordering::Less)) {
                    best = Some(c);
                }
            }
            if let Some(c) = best {
                drop.push(c.2);
            }
        }
        if !drop.is_empty() {
            let keep: Vec<bool> = (0..b.len()).map(|i| !drop.contains(&i)).collect();
            let k = |v: &[bool]| v.iter().zip(&keep).filter(|p| *p.1).map(|p| *p.0).collect::<Vec<_>>();
            b = b.iter().zip(&keep).filter(|p| *p.1).map(|p| *p.0).collect();
            (m, sn) = (k(&m), k(&sn));
            continue;
        }
        let mut added = false;
        for i in 0..ibi.len() {
            let r = ibi[i] / med[i];
            let k = r.round_ties_even();
            if (2.0..=4.0).contains(&k) && (r - k).abs() < 0.12 * k {
                let fill: Vec<f64> = fill_between(b[i], b[i + 1], k as usize).collect();
                m.extend(std::iter::repeat_n(false, fill.len()));
                sn.extend(std::iter::repeat_n(false, fill.len()));
                b.extend(fill);
                added = true;
            }
        }
        if !added {
            break;
        }
        sort3(&mut b, &mut m, &mut sn);
    }
    (b, m, sn)
}

pub fn octave_fix(b: &[f64], m: &[bool]) -> (Vec<f64>, Vec<bool>, usize) {
    if b.len() < 16 {
        return (b.to_vec(), m.to_vec(), 0);
    }
    let ibi = diff(b);
    let o = argsort(&ibi);
    let mut cw = Vec::with_capacity(o.len());
    let mut acc = 0.0;
    for &i in &o {
        acc += ibi[i];
        cw.push(acc);
    }
    let half = acc / 2.0;
    let reference = ibi[o[cw.partition_point(|&c| c < half)]];
    let ratio: Vec<f64> = median_filter(&ibi, 9).iter().map(|x| x / reference).collect();
    let dense = |r: f64| 0.42 < r && r < 0.58;
    let sparse = |r: f64| 1.75 < r && r < 2.3;
    let (mut nb, mut nm, mut changed, mut i) = (vec![], vec![], 0, 0);
    while i < ibi.len() {
        let r = ratio[i];
        if !(dense(r) || sparse(r)) {
            nb.push(b[i]);
            nm.push(m[i]);
            i += 1;
            continue;
        }
        let is_dense = dense(r);
        let test = |x: f64| if is_dense { dense(x) } else { sparse(x) };
        let mut j = i;
        while j + 1 < ibi.len() && test(ratio[j + 1]) {
            j += 1;
        }
        let (rb, rm) = (&b[i..j + 2], &m[i..j + 2]);
        let (mut kb, mut km): (Vec<f64>, Vec<bool>);
        if is_dense {
            let par = rm.iter().position(|&x| x).unwrap_or(0) % 2; // keep the parity holding the downbeats
            kb = rb[par..].iter().step_by(2).copied().collect();
            km = rm[par..].iter().step_by(2).copied().collect();
            if kb.last() != rb.last() {
                kb.push(rb[rb.len() - 1]);
                km.push(rm[rm.len() - 1]);
            }
            changed += rb.len() - kb.len();
        } else {
            let mid: Vec<f64> = rb.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
            changed += mid.len();
            kb = sorted(&[rb, &mid].concat());
            let downs: Vec<f64> = rb.iter().zip(rm).filter(|p| *p.1).map(|p| *p.0).collect();
            km = kb.iter().map(|x| downs.contains(x)).collect();
        }
        nb.extend(&kb[..kb.len() - 1]);
        nm.extend(&km[..km.len() - 1]);
        i = j + 1;
    }
    nb.push(b[b.len() - 1]);
    nm.push(m[m.len() - 1]);
    (nb, nm, changed)
}

/// scipy `gaussian_filter1d(h, sigma)`: truncate 4, mode "reflect", its symmetric-kernel sum order.
fn gaussian_filter(h: &[f64], sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as isize;
    let s2 = sigma * sigma;
    let phi: Vec<f64> = (-r..=r).map(|x| (-0.5 / s2 * (x * x) as f64).exp()).collect();
    let tot = 0.0 + pairwise_sum(&phi);
    let w: Vec<f64> = phi.iter().map(|p| p / tot).collect();
    let n = h.len() as isize;
    let at = |i: isize| {
        let i = if i < 0 { -i - 1 } else if i >= n { 2 * n - i - 1 } else { i };
        h[i.clamp(0, n - 1) as usize]
    };
    (0..n)
        .map(|l| {
            let mut o = at(l) * w[r as usize];
            for j in -r..0 {
                o += (at(l + j) + at(l - j)) * w[(r + j) as usize];
            }
            o
        })
        .collect()
}

pub fn main_bpm(ms: &[f64], snapped: &[bool]) -> f64 {
    let ibi = diff(ms);
    if ibi.len() < 8 {
        return if ibi.is_empty() { 0.0 } else { 60000.0 / median(&ibi) };
    }
    let mut use_: Vec<bool> = snapped.windows(2).map(|w| w[0] && w[1]).collect();
    if use_.iter().filter(|&&u| u).count() < 8 {
        use_ = vec![true; ibi.len()];
    }
    let loc = median_filter(&ibi, 9);
    let (x, w): (Vec<f64>, Vec<f64>) = (0..ibi.len()).filter(|&i| use_[i]).map(|i| (60000.0 / loc[i], ibi[i])).unzip();
    // np.histogram(x, np.arange(30, 600, 0.5), weights=w): differences of the weights' cumulative sum
    let edges = arange(30.0, 600.0, 0.5);
    let o = argsort(&x);
    let sx: Vec<f64> = o.iter().map(|&i| x[i]).collect();
    let mut cw = vec![0.0];
    for &i in &o {
        cw.push(cw[cw.len() - 1] + w[i]);
    }
    let ne = edges.len();
    let cum: Vec<f64> = edges
        .iter()
        .enumerate()
        .map(|(e, &v)| cw[if e + 1 < ne { sx.partition_point(|&s| s < v) } else { sx.partition_point(|&s| s <= v) }])
        .collect();
    let hist = diff(&cum);
    let mut mode = edges[argmax(&gaussian_filter(&hist, 3.0))] + 0.25;
    let sel: Vec<usize> = (0..x.len()).filter(|&i| (x[i] / mode - 1.0).abs() < 0.04).collect();
    if sel.len() >= 4 {
        let xs: Vec<f64> = sel.iter().map(|&i| x[i]).collect();
        let o = argsort(&xs);
        let mut cw = Vec::with_capacity(o.len());
        let mut acc = 0.0;
        for &k in &o {
            acc += w[sel[k]];
            cw.push(acc);
        }
        mode = xs[o[cw.partition_point(|&c| c < acc / 2.0)]];
    }
    mode
}

/// Keep flags for `silence_gate`: a beat goes when its +-50 ms has RMS < thresh dB (all float32).
pub fn silence_keep(b: &[f64], y: &[f32], thresh: f32) -> Vec<bool> {
    let half = (0.05 * SR) as i64;
    b.iter()
        .map(|&t| {
            let c = (t * SR) as i64;
            let (lo, hi) = ((c - half).max(0) as usize, ((c + half).max(0) as usize).min(y.len()));
            if lo >= hi {
                return false;
            }
            let sq: Vec<f32> = y[lo..hi].iter().map(|v| v * v).collect();
            20f32 * (mean32(&sq).sqrt() + 1e-9f32).log10() >= thresh
        })
        .collect()
}

// ----------------------------------------------------------------------------- drum-hit snapping (batch 2)

/// The engine's Snapper: finds the attack of a hit near a given time in one signal.
#[pyclass(frozen)]
pub struct Snapper {
    env: Vec<f32>,
    et: Vec<f64>,
    dt: f64,
    ctx: usize,
    gfloor: f32,
    lmax: Vec<f32>,
    emax: Vec<f32>,
    e: Vec<f32>,
}

#[pymethods]
impl Snapper {
    /// env: onset strength (float32 bytes) every `hop` samples, gfloor: its 90th percentile * 0.02 (as numpy
    /// computes it), e: the attack envelope (float32 bytes).
    #[new]
    fn new(env: &Bound<'_, PyBytes>, hop: usize, gfloor: f32, e: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let env = crate::floats(env.as_bytes())?;
        if env.len() < 2 || hop == 0 {
            return Err(PyValueError::new_err("need 2+ onset frames and a positive hop"));
        }
        let et: Vec<f64> = (0..env.len()).map(|k| (k * hop) as f64 / SR).collect();
        let dt = et[1] - et[0];
        Ok(Snapper {
            lmax: maximum_filter(&env, (4.0 / dt) as usize | 1),
            emax: maximum_filter(&env, (0.016 / dt) as usize | 1),
            ctx: (0.3 / dt) as usize,
            e: crate::floats(e.as_bytes())?,
            env,
            et,
            dt,
            gfloor,
        })
    }

    #[pyo3(signature = (bt, win, sigma=0.010))]
    fn snap(&self, bt: f64, win: f64, sigma: f64) -> Option<f64> {
        let (env, et) = (&self.env, &self.et);
        let lo = et.partition_point(|&x| x < bt - win);
        let hi = et.partition_point(|&x| x <= bt + win);
        if hi < lo + 3 {
            return None;
        }
        let s = if sigma >= 0.6 * win { sigma } else { 0.6 * win };
        let w: Vec<f64> = (lo..hi)
            .map(|k| {
                let q = (et[k] - bt) / s;
                env[k] as f64 * (-0.5 * (q * q)).exp()
            })
            .collect();
        let j = argmax(&w);
        let local = &env[lo.saturating_sub(self.ctx)..(hi + self.ctx).min(env.len())];
        // prominence is judged against the *local* level, so quiet passages snap as well as loud ones
        let thr = (2f32 * median32(local)).max(0.12f32 * self.lmax[lo + j]).max(self.gfloor);
        if env[lo + j] < thr {
            return None;
        }
        let k = lo + j;
        let mut off = 0f32;
        if 0 < k && k < env.len() - 1 {
            let (a, b, c) = (env[k - 1], env[k], env[k + 1]);
            let den = a - 2f32 * b + c;
            if den < 0.0 {
                off = (0.5f32 * (a - c) / den).clamp(-0.5, 0.5);
            }
        }
        Some(self.refine_attack((k as f64 + off as f64) * self.dt))
    }
}

impl Snapper {
    /// Attack time = where energy first reaches -12 dB of the hit's peak (+-12 / 10 ms).
    fn refine_attack(&self, t: f64) -> f64 {
        let a = (((t - 0.012) * SR) as i64).max(0);
        let b = (((t + 0.010) * SR) as i64).min(self.e.len() as i64);
        if b - a < 8 {
            return t;
        }
        let seg = &self.e[a as usize..b as usize];
        let pk = argmax(seg);
        let lim = 0.063f32 * seg[pk];
        (a as f64 + seg[..=pk].iter().position(|&v| v >= lim).unwrap_or(pk) as f64) / SR
    }

    /// `score(t)` of tempo_check: mean of the +-8 ms onset maximum at these times (None under 3).
    fn score(&self, t: &[f64]) -> Option<f64> {
        if t.len() < 3 {
            return None;
        }
        let last = self.emax.len() as f64 - 1.0;
        let v: Vec<f32> = t.iter().map(|&x| self.emax[(x / self.dt).round_ties_even().clamp(0.0, last) as usize]).collect();
        Some(mean32(&v) as f64)
    }
}

fn pts(t0: f64, l: f64, t1: f64) -> Vec<f64> {
    arange(t0, t1 - 0.5 * l, l).into_iter().map(|x| x / 1000.0).collect()
}

/// tempo_check's search for one stretch: its own grid's score (pieces: (start ms, beat length, end ms)) and
/// the best grid at the main BPM (tempo +-1.5%, start +-15 ms) -> (own, (score, beat length, shift)).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn tempo_fit(
    sn: PyRef<'_, Snapper>,
    pieces: Vec<(f64, f64, f64)>,
    t0: f64,
    t1: f64,
    main: f64,
) -> (Option<f64>, Option<(f64, f64, i64)>) {
    let own = sn.score(&pieces.iter().flat_map(|&(a, l, b)| pts(a, l, b)).collect::<Vec<_>>());
    if own.is_none_or(|o| o <= 0.0) {
        return (own, None);
    }
    let mut best: Option<(f64, f64, i64)> = None;
    let step = (1.015 - 0.985) / 30.0;
    for i in 0..31 {
        let f = if i == 30 { 1.015 } else { i as f64 * step + 0.985 };
        let l = 60000.0 / (main * f);
        for sh in -15..=15i64 {
            if let Some(sc) = sn.score(&pts(t0 + sh as f64, l, t1))
                && best.is_none_or(|b| sc > b.0)
            {
                best = Some((sc, l, sh));
            }
        }
    }
    (own, best)
}

fn snap_any(sns: &[PyRef<'_, Snapper>], t: f64, win: f64) -> Option<f64> {
    sns.iter().find_map(|s| s.snap(t, win, 0.010))
}

/// `np.mean` of the 1-2 tempo predictions from the two snapped beats before / after beat i.
fn predict(b: &[f64], ok: &[bool], i: usize) -> Option<(f64, f64)> {
    let mut p = vec![];
    if i >= 2 && ok[i - 1] && ok[i - 2] {
        p.push((2.0 * b[i - 1] - b[i - 2], b[i - 1] - b[i - 2]));
    }
    if i + 2 < b.len() && ok[i + 1] && ok[i + 2] {
        p.push((2.0 * b[i + 1] - b[i + 2], b[i + 2] - b[i + 1]));
    }
    if p.is_empty() {
        return None;
    }
    let n = p.len() as f64;
    Some((p.iter().fold(0.0, |s, x| s + x.0) / n, p.iter().fold(0.0, |s, x| s + x.1) / n))
}

pub fn snap_beats(beats: &[f64], sns: &[PyRef<'_, Snapper>], window: f64, latency: f64) -> (Vec<f64>, Vec<bool>) {
    let n = beats.len();
    let mut b = beats.to_vec();
    let mut ok = vec![false; n];
    let ibi: Vec<f64> = match n {
        0 => vec![],
        1 => vec![0.5],
        _ => (0..n)
            .map(|i| match i {
                0 => b[1] - b[0],
                _ if i == n - 1 => b[n - 1] - b[n - 2],
                _ => (b[i + 1] - b[i - 1]) / 2.0,
            })
            .collect(),
    };
    let try_at = |b: &mut [f64], ok: &mut [bool], i: usize, t: f64, step: f64| {
        let win = if window <= 0.22 * step { window } else { 0.22 * step }; // never reach a neighbouring 8th/16th
        snap_any(sns, t, win).map(|r| {
            b[i] = r + latency;
            ok[i] = true;
        })
    };
    for i in 0..n {
        let t = b[i];
        try_at(&mut b, &mut ok, i, t, ibi[i]);
    }
    for _ in 0..4 {
        let mut changed = false;
        for i in (0..n).chain((0..n).rev()) {
            if !ok[i]
                && let Some(pr) = predict(&b, &ok, i)
                && try_at(&mut b, &mut ok, i, pr.0, pr.1).is_some()
            {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..n {
        // no hit anywhere: trust the local tempo over the model
        if !ok[i]
            && let Some(pr) = predict(&b, &ok, i)
            && (b[i] - pr.0).abs() > 0.008
        {
            b[i] = pr.0;
        }
    }
    (b, ok)
}

type Beats = (Vec<f64>, Vec<bool>, Vec<bool>);
type Repaired = (Vec<f64>, Vec<bool>, Vec<bool>, usize);

fn gaps(b: &[f64], win: usize) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let ibi = diff(b);
    let med = median_filter(&ibi, win);
    let r: Vec<f64> = ibi.iter().zip(&med).map(|(a, m)| a / m).collect();
    let good = r.iter().map(|x| (x - 1.0).abs() <= 0.08).collect(); // a 10% tempo jump for one beat is a wrong beat
    (med, r, good)
}

fn respace_runs((b, m, sn): &mut Beats, total: &mut usize, win: usize) -> bool {
    let (med, r, good) = gaps(b, win);
    let mut fixes = vec![];
    let mut i = 0;
    while i < r.len() {
        if good[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j + 1 < r.len() && !good[j + 1] && j - i < 16 {
            j += 1;
        }
        let l = median(&med[i.saturating_sub(4)..(j + 5).min(med.len())]);
        let mut best: Option<(usize, f64, usize, usize, usize)> = None;
        for lo in (i.saturating_sub(2)..=i).rev() {
            // widen by 0..2 gaps on either side
            for hi in j..(j + 3).min(r.len()) {
                if (lo..i).any(|x| !good[x]) || (j + 1..=hi).any(|x| !good[x]) {
                    continue;
                }
                let t = b[hi + 1] - b[lo];
                let n = (t / l).round_ties_even();
                if n < 1.0 || (hi == lo && n == 1.0) {
                    continue; // one gap -> one beat changes nothing
                }
                let dev = (t / n / l - 1.0).abs();
                let widen = (i - lo) + (hi - j);
                if dev <= (if widen == 0 { 0.10 } else { 0.06 })
                    && best.is_none_or(|x| (widen, dev).partial_cmp(&(x.0, x.1)) == Some(Ordering::Less))
                {
                    best = Some((widen, dev, lo, hi, n as usize));
                }
            }
        }
        if let Some(x) = best {
            fixes.push((x.2, x.3, x.4));
        }
        i = j + 1;
    }
    if fixes.is_empty() {
        return false;
    }
    let mut keep = vec![true; b.len()];
    let mut add = vec![];
    for &(lo, hi, n) in &fixes {
        keep[lo + 1..hi + 1].iter_mut().for_each(|k| *k = false);
        add.extend(fill_between(b[lo], b[hi + 1], n));
        *total += hi - lo;
    }
    let pick = |v: &[bool]| v.iter().zip(&keep).filter(|p| *p.1).map(|p| *p.0).collect::<Vec<_>>();
    let nb: Vec<f64> = b.iter().zip(&keep).filter(|p| *p.1).map(|p| *p.0).chain(add.iter().copied()).collect();
    let (mut nm, mut ns) = (pick(m), pick(sn));
    nm.extend(std::iter::repeat_n(false, add.len()));
    ns.extend(std::iter::repeat_n(false, add.len()));
    (*b, *m, *sn) = (nb, nm, ns);
    sort3(b, m, sn);
    true
}

fn fix_slips((b, _, sn): &mut Beats, total: &mut usize, win: usize) -> bool {
    let (med, r, good) = gaps(b, win);
    let slips: Vec<usize> = (0..r.len())
        .filter(|&i| !good[i] && ((r[i] - 1.5).abs() < 0.15 || (r[i] - 0.5).abs() < 0.15))
        .collect();
    let (mut shifted, mut q) = (false, 0);
    while q + 1 < slips.len() {
        let (i, j) = (slips[q], slips[q + 1]);
        if j - i <= 96 {
            let d = (r[i] - 1.0) * med[i]; // 1.5 -> half a beat earlier, 0.5 -> later
            b[i + 1..j + 1].iter_mut().for_each(|x| *x -= d);
            sn[i + 1..j + 1].iter_mut().for_each(|x| *x = false);
            *total += j - i;
            shifted = true;
            q += 2;
        } else {
            q += 1;
        }
    }
    shifted
}

pub fn repair_beats(mut x: Beats, sns: &[PyRef<'_, Snapper>], latency: f64, win: usize) -> (Beats, usize) {
    let mut total = 0;
    for _ in 0..4 {
        if x.0.len() < 10 {
            break;
        }
        let mut changed = false;
        for _ in 0..10 {
            if !respace_runs(&mut x, &mut total, win) {
                break;
            }
            changed = true;
        }
        if fix_slips(&mut x, &mut total, win) {
            changed = true;
            sort3(&mut x.0, &mut x.1, &mut x.2);
        }
        if !changed {
            break;
        }
    }
    if total > 0 && !sns.is_empty() {
        // repaired beats: snap tightly to a hit at their new place
        let (b, m, sn) = &mut x;
        for k in (0..b.len()).filter(|&k| !sn[k]).collect::<Vec<_>>() {
            if let Some(t) = snap_any(sns, b[k], 0.012) {
                (b[k], sn[k]) = (t + latency, true);
            }
        }
        sort3(b, m, sn);
    }
    (x, total)
}

pub fn backfill_intro(b: &[f64], m: &[bool], sn: &Snapper, start_s: f64, win: f64, ratio: f64) -> (Vec<f64>, Vec<bool>, usize) {
    let unchanged = || (b.to_vec(), m.to_vec(), 0);
    if b.len() < 8 {
        return unchanged();
    }
    let Some(i0) = first_run(b) else { return unchanged() };
    let first = b[i0];
    let ibi = median(&diff(&b[i0..(i0 + 9).min(b.len())]));
    if ibi.is_nan() || ibi <= 0.0 || first - start_s < 1.2 * ibi {
        return unchanged();
    }
    let on: Vec<f32> = sn.env.iter().copied().filter(|&v| v > 0.0).collect();
    let thr = (ratio * if on.is_empty() { 1.0 } else { mean32(&on) as f64 }) as f32;
    let (mut out, mut t) = (vec![], first - ibi);
    let stop = if start_s - 0.05 > 0.0 { start_s - 0.05 } else { 0.0 };
    while t >= stop {
        let lo = sn.et.partition_point(|&x| x < t - win);
        let hi = sn.et.partition_point(|&x| x <= t + win);
        if lo < hi {
            let j = argmax(&sn.env[lo..hi]);
            if sn.env[lo + j] >= thr {
                t = sn.et[lo + j];
            }
        }
        out.push(t);
        t -= ibi;
    }
    if out.is_empty() {
        return unchanged();
    }
    out.reverse();
    let n = out.len();
    out.extend(&b[i0..]);
    let mut nm = vec![false; n];
    nm.extend(&m[i0..]);
    (out, nm, n)
}

// ----------------------------------------------------------------------------- Python bindings

fn check_len(a: usize, b: usize) -> PyResult<()> {
    if a == b { Ok(()) } else { Err(PyValueError::new_err("beats and flags must have the same length")) }
}

#[pyfunction(name = "clean_beats")]
#[pyo3(signature = (b, m, sn, win=9))]
fn py_clean_beats(b: Vec<f64>, m: Vec<bool>, sn: Vec<bool>, win: usize) -> PyResult<Beats> {
    check_len(b.len(), m.len())?;
    check_len(b.len(), sn.len())?;
    Ok(clean_beats(b, m, sn, win | 1))
}

#[pyfunction(name = "octave_fix")]
fn py_octave_fix(b: Vec<f64>, m: Vec<bool>) -> PyResult<(Vec<f64>, Vec<bool>, usize)> {
    check_len(b.len(), m.len())?;
    Ok(octave_fix(&b, &m))
}

#[pyfunction(name = "main_bpm")]
fn py_main_bpm(ms: Vec<f64>, snapped: Vec<bool>) -> PyResult<f64> {
    check_len(ms.len(), snapped.len())?;
    Ok(main_bpm(&ms, &snapped))
}

/// Keep flags of silence_gate: y float32 bytes, thresh the (float32) dB threshold.
#[pyfunction(name = "silence_keep")]
fn py_silence_keep(b: Vec<f64>, y: &Bound<'_, PyBytes>, thresh: f32) -> PyResult<Vec<bool>> {
    Ok(silence_keep(&b, &crate::floats(y.as_bytes())?, thresh))
}

#[pyfunction(name = "snap_beats")]
fn py_snap_beats(beats: Vec<f64>, snappers: Vec<PyRef<'_, Snapper>>, window: f64, latency: f64) -> (Vec<f64>, Vec<bool>) {
    snap_beats(&beats, &snappers, window, latency)
}

#[pyfunction(name = "repair_beats")]
#[pyo3(signature = (b, m, sn, snappers, latency, win=9))]
fn py_repair_beats(
    b: Vec<f64>,
    m: Vec<bool>,
    sn: Vec<bool>,
    snappers: Vec<PyRef<'_, Snapper>>,
    latency: f64,
    win: usize,
) -> PyResult<Repaired> {
    check_len(b.len(), m.len())?;
    check_len(b.len(), sn.len())?;
    let ((b, m, sn), total) = repair_beats((b, m, sn), &snappers, latency, win | 1);
    Ok((b, m, sn, total))
}

#[pyfunction(name = "backfill_intro")]
#[pyo3(signature = (b, m, sn, start_s, win=0.030, ratio=0.25))]
fn py_backfill_intro(
    b: Vec<f64>,
    m: Vec<bool>,
    sn: PyRef<'_, Snapper>,
    start_s: f64,
    win: f64,
    ratio: f64,
) -> PyResult<(Vec<f64>, Vec<bool>, usize)> {
    check_len(b.len(), m.len())?;
    Ok(backfill_intro(&b, &m, &sn, start_s, win, ratio))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Snapper>()?;
    m.add_function(wrap_pyfunction!(py_clean_beats, m)?)?;
    m.add_function(wrap_pyfunction!(py_octave_fix, m)?)?;
    m.add_function(wrap_pyfunction!(py_main_bpm, m)?)?;
    m.add_function(wrap_pyfunction!(py_silence_keep, m)?)?;
    m.add_function(wrap_pyfunction!(py_snap_beats, m)?)?;
    m.add_function(wrap_pyfunction!(py_repair_beats, m)?)?;
    m.add_function(wrap_pyfunction!(py_backfill_intro, m)?)?;
    m.add_function(wrap_pyfunction!(tempo_fit, m)?)?;
    Ok(())
}
