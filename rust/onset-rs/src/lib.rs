//! The engine's signal processing in Rust (`auto_osu_bpm.onset_env` / `attack_envelope` / `stretch_22k`):
//! - `onset_strength`: librosa `onset.onset_strength(sr=44100, center=True)` with n_fft / n_mels /
//!   fmax given - mel power spectrum in dB, positive frame-to-frame rise, mean over the bands;
//! - `attack_envelope`: scipy `sosfiltfilt` (odd padding) of a 2nd-order high-pass, then the
//!   mean energy over `k` samples (`np.convolve(.., mode="same")`);
//! - `time_stretch`: librosa `effects.time_stretch` (STFT 2048 / 512, phase vocoder, ISTFT), on up to 4 threads;
//! - beats.rs: the beat clean-up and drum-hit snapping, segs.rs: the red-line fixes (bit-identical to the
//!   engine's Python, which stays as the fallback).
//!
//! Audio crosses as little-endian float32 bytes (`y.tobytes()`), results come back the same way
//! (`np.frombuffer(.., np.float32)`). Each step follows the Python libraries' dtypes and order;
//! the FFT and the band sums are not bit-identical, so results match to float32 rounding.

#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use realfft::RealFftPlanner;

mod beats;
mod segs;

const SR: f64 = 44100.0;

fn floats(b: &[u8]) -> PyResult<Vec<f32>> {
    if !b.len().is_multiple_of(4) {
        return Err(PyValueError::new_err("audio must be float32 bytes"));
    }
    Ok(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

fn bytes<'py>(py: Python<'py>, v: &[f32]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

/// librosa's Slaney mel scale.
const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
fn logstep() -> f64 {
    6.4f64.ln() / 27.0
}
fn hz_to_mel(f: f64) -> f64 {
    let min_log_mel = MIN_LOG_HZ / F_SP;
    if f >= MIN_LOG_HZ { min_log_mel + (f / MIN_LOG_HZ).ln() / logstep() } else { f / F_SP }
}
fn mel_to_hz(m: f64) -> f64 {
    let min_log_mel = MIN_LOG_HZ / F_SP;
    if m >= min_log_mel { MIN_LOG_HZ * (logstep() * (m - min_log_mel)).exp() } else { F_SP * m }
}

/// `np.linspace(start, stop, n)`.
fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + start).collect();
    v[n - 1] = stop;
    v
}

/// `librosa.filters.mel(sr, n_fft, n_mels, fmax, norm="slaney", dtype=float32)`, each band as
/// (first bin, weights).
fn mel_bands(n_fft: usize, n_mels: usize, fmax: f64) -> Vec<(usize, Vec<f32>)> {
    let nb = n_fft / 2 + 1;
    let val = 1.0 / (n_fft as f64 * (1.0 / SR));
    let fftfreqs: Vec<f64> = (0..nb).map(|k| k as f64 * val).collect();
    let mel_f: Vec<f64> = linspace(hz_to_mel(0.0), hz_to_mel(fmax), n_mels + 2).into_iter().map(mel_to_hz).collect();
    (0..n_mels)
        .map(|i| {
            let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
            let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
            let w: Vec<f32> = fftfreqs
                .iter()
                .map(|&f| {
                    let (lower, upper) = (-(mel_f[i] - f) / d0, (mel_f[i + 2] - f) / d1);
                    let tri = 0.0f64.max(lower.min(upper)) as f32;
                    (tri as f64 * enorm) as f32
                })
                .collect();
            let first = w.iter().position(|&x| x != 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&x| x != 0.0).map_or(first, |l| l + 1);
            (first, w[first..last].to_vec())
        })
        .collect()
}

fn onset(y: &[f32], hop: usize, n_fft: usize, n_mels: usize, fmax: f64) -> Vec<f32> {
    let n_frames = 1 + y.len() / hop; // centred: n_fft / 2 zeros on each side
    let (w, bands) = (hann_n(n_fft), mel_bands(n_fft, n_mels, fmax));
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(n_fft);
    let mut db = vec![0f32; n_frames * n_mels];
    // frames are independent: split over the threads
    let per = n_frames.div_ceil(threads()) * n_mels;
    std::thread::scope(|sc| {
        for (c, chunk) in db.chunks_mut(per).enumerate() {
            let (fft, w, bands) = (&fft, &w, &bands);
            sc.spawn(move || {
                let (mut frame, mut spec) = (fft.make_input_vec(), fft.make_output_vec());
                let mut power = vec![0f32; n_fft / 2 + 1];
                for (r, row) in chunk.chunks_mut(n_mels).enumerate() {
                    let t = c * per / n_mels + r;
                    for (i, x) in frame.iter_mut().enumerate() {
                        let j = (t * hop + i).wrapping_sub(n_fft / 2);
                        *x = if j < y.len() { y[j] as f64 * w[i] } else { 0.0 };
                    }
                    fft.process(&mut frame, &mut spec).expect("buffer sizes come from the plan");
                    for (p, c) in power.iter_mut().zip(&spec) {
                        // stored as complex64, then abs(): hypot of the f32 parts (exact squares in f64)
                        let (re, im) = (c.re as f32 as f64, c.im as f32 as f64);
                        let m = (re * re + im * im).sqrt() as f32;
                        *p = m * m;
                    }
                    for (d, (first, wb)) in row.iter_mut().zip(bands) {
                        let s: f64 = wb.iter().zip(&power[*first..]).map(|(&a, &b)| a as f64 * b as f64).sum();
                        *d = 10.0 * (s as f32).max(1e-10).log10();
                    }
                }
            });
        }
    });
    let floor = db.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) - 80.0; // top_db
    db.iter_mut().for_each(|x| *x = x.max(floor));
    // lag 1, then shifted right by lag + n_fft / (2 hop) frames (zeros) and cut to n_frames
    let shift = 1 + n_fft / (2 * hop);
    (0..n_frames)
        .map(|t| {
            if t < shift {
                return 0.0;
            }
            let (a, b) = (&db[(t - shift) * n_mels..][..n_mels], &db[(t - shift + 1) * n_mels..][..n_mels]);
            let mut s = 0f32;
            for m in 0..n_mels {
                s += 0f32.max(b[m] - a[m]);
            }
            s / n_mels as f32
        })
        .collect()
}

/// scipy `sosfilt` for one section, direct form II transposed, in place.
fn sosfilt(x: &mut [f64], s: &[f64; 6], mut z: [f64; 2]) {
    for v in x.iter_mut() {
        let xc = *v;
        let yn = s[0] * xc + z[0];
        z[0] = s[1] * xc - s[4] * yn + z[1];
        z[1] = s[2] * xc - s[5] * yn;
        *v = yn;
    }
}

fn attack(y: &[f32], sos: &[f64; 6], zi: &[f64; 2], k: usize) -> PyResult<Vec<f32>> {
    let (n, edge) = (y.len(), 9); // padlen = 3 * ntaps, ntaps = 3 for one full section
    if n <= edge {
        return Err(PyValueError::new_err(format!(
            "The length of the input vector x must be greater than padlen, which is {edge}."
        )));
    }
    // odd extension, in the input's float32
    let mut x: Vec<f64> = Vec::with_capacity(n + 2 * edge);
    x.extend((1..=edge).rev().map(|i| (2.0 * y[0] - y[i]) as f64));
    x.extend(y.iter().map(|&v| v as f64));
    x.extend((1..=edge).map(|i| (2.0 * y[n - 1] - y[n - 1 - i]) as f64));
    let x0 = x[0];
    sosfilt(&mut x, sos, [zi[0] * x0, zi[1] * x0]);
    x.reverse();
    let y0 = x[0];
    sosfilt(&mut x, sos, [zi[0] * y0, zi[1] * y0]);
    x.reverse();
    let e: Vec<f64> = x[edge..edge + n].iter().map(|v| v * v).collect();
    // np.convolve(e, ones(k) / k, "same"): out[i] = sum(e[i - k/2 .. i + (k-1)/2]) / k
    let (left, right) = (k / 2, (k - 1) / 2);
    let mut out = Vec::with_capacity(n);
    let mut s: f64 = e[..right.min(n)].iter().sum();
    let inv = 1.0 / k as f64;
    for i in 0..n {
        if i + right < n {
            s += e[i + right];
        }
        if i > left {
            s -= e[i - left - 1];
        }
        out.push((s * inv) as f32);
    }
    Ok(out)
}

const TS_FFT: usize = 2048;
/// One STFT column as (|X|, angle), float32.
type Column = (Vec<f32>, Vec<f32>);
const TS_HOP: usize = 512;

/// Hann window (periodic) of `n` points, as scipy computes it.
fn hann_n(n: usize) -> Vec<f64> {
    let fac = linspace(-std::f64::consts::PI, std::f64::consts::PI, n + 1);
    fac[..n].iter().map(|&x| 0.5 + 0.5 * x.cos()).collect()
}

/// Up to 4 threads (the engine runs at below-normal priority).
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

/// `f(i)` for i in 0..n, split over the threads, in order.
fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let per = n.div_ceil(threads()).max(1);
    std::thread::scope(|sc| {
        let f = &f;
        let hs: Vec<_> = (0..n).step_by(per).map(|a| sc.spawn(move || (a..(a + per).min(n)).map(f).collect::<Vec<T>>())).collect();
        hs.into_iter().flat_map(|h| h.join().expect("stretch worker")).collect()
    })
}

/// librosa `effects.time_stretch(y, rate=rate)` (n_fft 2048, hop 512): STFT -> `phase_vocoder` ->
/// ISTFT of length `round(len / rate)`. Works in blocks of output frames (not both whole spectrograms):
/// the block's STFT columns and inverse FFTs on several threads, the phase vocoder split by frequency bin
/// (each bin's phase runs on in time order), the overlap-add in frame order - the same sums as one thread.
fn stretch(y: &[f32], rate: f64) -> Vec<f32> {
    type C = realfft::num_complex::Complex<f64>;
    const BLOCK: usize = 1024;
    let nb = TS_FFT / 2 + 1;
    let w = hann_n(TS_FFT);
    let mut planner = RealFftPlanner::<f64>::new();
    let (fwd, inv) = (planner.plan_fft_forward(TS_FFT), planner.plan_fft_inverse(TS_FFT));
    let n_in = 1 + y.len() / TS_HOP; // centred STFT frames
    let length = (y.len() as f64 / rate).round_ties_even() as usize;
    let n_steps = (n_in as f64 / rate).ceil() as usize; // np.arange(0, n_in, rate)
    let n_out = n_steps.min((length + TS_FFT).div_ceil(TS_HOP));

    // one STFT column as librosa stores it (complex64), kept as (|X|, angle) in float32
    let column = |c: usize| -> Column {
        if c >= n_in {
            return (vec![0.0; nb], vec![0.0; nb]); // np.pad(..., (0, 2)) beyond the end
        }
        let (mut frame, mut spec) = (fwd.make_input_vec(), fwd.make_output_vec());
        for (i, x) in frame.iter_mut().enumerate() {
            let j = (c * TS_HOP + i).wrapping_sub(TS_FFT / 2);
            *x = if j < y.len() { y[j] as f64 * w[i] } else { 0.0 };
        }
        fwd.process(&mut frame, &mut spec).expect("buffer sizes come from the plan");
        spec.iter()
            .map(|z| {
                let (re, im) = (z.re as f32, z.im as f32);
                (((re as f64).powi(2) + (im as f64).powi(2)).sqrt() as f32, im.atan2(re))
            })
            .unzip()
    };
    let val = 1.0 / (TS_FFT as f64 * (1.0 / (2.0 * std::f64::consts::PI)));
    let phi: Vec<f64> = (0..nb).map(|k| TS_HOP as f64 * (k as f64 * val)).collect();
    let two_pi = 2.0 * std::f64::consts::PI;

    let mut out = vec![0f32; length];
    let mut acc: Vec<f32> = column(0).1; // phase_acc = angle(D[:, 0])
    let per_bins = nb.div_ceil(threads());
    for t0 in (0..n_out).step_by(BLOCK) {
        let t1 = (t0 + BLOCK).min(n_out);
        let c0 = (t0 as f64 * rate) as usize;
        let cols = par_map(((t1 - 1) as f64 * rate) as usize + 2 - c0, |i| column(c0 + i));
        // phase vocoder, bins split over threads: rows [t - t0][k - k0] of each thread's bins
        let parts: Vec<Vec<C>> = std::thread::scope(|sc| {
            let (cols, phi) = (&cols, &phi);
            let hs: Vec<_> = acc
                .chunks_mut(per_bins)
                .enumerate()
                .map(|(j, acc)| {
                    sc.spawn(move || {
                        let k0 = j * per_bins;
                        let mut rows = Vec::with_capacity((t1 - t0) * acc.len());
                        for t in t0..t1 {
                            let step = t as f64 * rate;
                            let i0 = step as usize - c0;
                            let alpha = step % 1.0;
                            let ((m0, a0), (m1, a1)) = (&cols[i0], &cols[i0 + 1]);
                            for (q, a) in acc.iter_mut().enumerate() {
                                let k = k0 + q;
                                let mag = (1.0 - alpha) * m0[k] as f64 + alpha * m1[k] as f64;
                                let (s, c) = a.sin_cos(); // phasor: complex64(cos, sin) *= mag
                                rows.push(C::new((c as f64 * mag) as f32 as f64, (s as f64 * mag) as f32 as f64));
                                let mut d = (a1[k] - a0[k]) as f64 - phi[k];
                                d -= two_pi * (d / two_pi).round_ties_even();
                                *a = (*a as f64 + (phi[k] + d)) as f32;
                            }
                        }
                        rows
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("stretch worker")).collect()
        });
        // inverse FFTs: each frame's windowed float32 samples, as f64
        let frames = par_map(t1 - t0, |r| {
            let (mut ibuf, mut obuf) = (inv.make_input_vec(), inv.make_output_vec());
            let mut k = 0;
            for part in &parts {
                let width = part.len() / (t1 - t0);
                ibuf[k..k + width].copy_from_slice(&part[r * width..(r + 1) * width]);
                k += width;
            }
            ibuf[0].im = 0.0; // irfft ignores these
            ibuf[nb - 1].im = 0.0;
            inv.process(&mut ibuf, &mut obuf).expect("buffer sizes come from the plan");
            obuf.iter().zip(&w).map(|(&v, wi)| wi * (v / TS_FFT as f64) as f32 as f64).collect::<Vec<f64>>() // irfft in float32, times the window
        });
        // overlap-add into float32 at t * hop - n_fft / 2 (the centred start is cut), in frame order
        for (r, fr) in frames.iter().enumerate() {
            for (i, &v) in fr.iter().enumerate() {
                let j = ((t0 + r) * TS_HOP + i).wrapping_sub(TS_FFT / 2);
                if j < length {
                    out[j] = (out[j] as f64 + v) as f32;
                }
            }
        }
    }
    // window_sumsquare over n_out frames, from n_fft / 2, in float32
    let mut wss = vec![0f32; TS_FFT + TS_HOP * (n_out.max(1) - 1)];
    for f in 0..n_out {
        for (i, wi) in w.iter().enumerate() {
            let x = &mut wss[f * TS_HOP + i];
            *x = (*x as f64 + wi * wi) as f32;
        }
    }
    for (j, o) in out.iter_mut().enumerate() {
        let s = wss.get(j + TS_FFT / 2).copied().unwrap_or(0.0);
        if s > f32::MIN_POSITIVE {
            *o /= s;
        }
    }
    out
}

/// Time-stretched float32 audio (librosa `time_stretch`, same pitch; rate 0.5 = half speed).
#[pyfunction]
fn time_stretch<'py>(py: Python<'py>, y: &Bound<'py, PyBytes>, rate: f64) -> PyResult<Bound<'py, PyBytes>> {
    if rate.is_nan() || rate <= 0.0 {
        return Err(PyValueError::new_err("rate must be a positive number"));
    }
    let y = floats(y.as_bytes())?;
    Ok(bytes(py, &stretch(&y, rate)))
}

/// numpy's float32 / float64 `add.reduce` (pairwise, 8 accumulators, blocks of 128), started from 0.
fn pairwise_sum<T: Copy + Default + std::ops::Add<Output = T> + std::ops::AddAssign>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(T::default(), |r, &x| r + x);
    }
    if n <= 128 {
        let mut r: [T; 8] = a[..8].try_into().expect("8 items");
        let full = n - n % 8;
        for blk in a[8..full].as_chunks::<8>().0 {
            for (acc, &x) in r.iter_mut().zip(blk) {
                *acc += x;
            }
        }
        let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[full..].iter().fold(res, |s, &x| s + x);
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// `np.mean(pad[i * hop:i * hop + frame] ** 2)` for i < nfr, pad = y with frame / 2 zeros on each side.
fn frame_power(y: &[f32], hop: usize, frame: usize, nfr: usize) -> Vec<f32> {
    let h = frame / 2;
    let mut pad = vec![0f32; y.len() + 2 * h];
    pad[h..h + y.len()].iter_mut().zip(y).for_each(|(p, &v)| *p = v * v);
    (0..nfr)
        .map(|i| {
            let a = (i * hop).min(pad.len());
            let s = &pad[a..(a + frame).min(pad.len())];
            if s.is_empty() { f32::NAN } else { (0f32 + pairwise_sum(s)) / s.len() as f32 }
        })
        .collect()
}

/// Mean energy per frame (float32 bytes), exactly as the engine's `frame_db` computes it with numpy.
#[pyfunction]
fn frame_energy<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyBytes>,
    hop: usize,
    frame: usize,
    nfr: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if hop == 0 || frame == 0 {
        return Err(PyValueError::new_err("hop and frame must be positive"));
    }
    let y = floats(y.as_bytes())?;
    Ok(bytes(py, &frame_power(&y, hop, frame, nfr)))
}

/// Onset strength of float32 audio at 44.1 kHz, one value per `hop` samples (float32 bytes).
/// Defaults: the engine's Snapper; librosa's own defaults are n_fft=2048, n_mels=128, fmax=22050.
#[pyfunction]
#[pyo3(signature = (y, hop, n_fft=1024, n_mels=64, fmax=16000.0))]
fn onset_strength<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyBytes>,
    hop: usize,
    n_fft: usize,
    n_mels: usize,
    fmax: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    if hop == 0 || n_fft < 2 || !n_fft.is_multiple_of(2) || n_mels == 0 || fmax.is_nan() || fmax <= 0.0 {
        return Err(PyValueError::new_err("hop, n_mels and fmax must be positive, n_fft even"));
    }
    let y = floats(y.as_bytes())?;
    Ok(bytes(py, &onset(&y, hop, n_fft, n_mels, fmax)))
}

/// Energy envelope of high-passed float32 audio (`sos`, `zi`: one scipy section and its sosfilt_zi).
#[pyfunction]
fn attack_envelope<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyBytes>,
    sos: [f64; 6],
    zi: [f64; 2],
    k: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if k == 0 {
        return Err(PyValueError::new_err("k must be positive"));
    }
    let y = floats(y.as_bytes())?;
    Ok(bytes(py, &attack(&y, &sos, &zi, k)?))
}

#[pymodule]
fn onset_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(onset_strength, m)?)?;
    m.add_function(wrap_pyfunction!(attack_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(time_stretch, m)?)?;
    m.add_function(wrap_pyfunction!(frame_energy, m)?)?;
    beats::register(m)?;
    segs::register(m)
}
