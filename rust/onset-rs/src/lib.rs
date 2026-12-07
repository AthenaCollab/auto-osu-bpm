//! The engine's two per-signal envelopes, in Rust (`auto_osu_bpm.onset_env` / `attack_envelope`):
//! - `onset_strength`: librosa `onset.onset_strength(sr=44100, n_fft=1024, n_mels=64, fmax=16000,
//!   center=True)` - mel power spectrum in dB, positive frame-to-frame rise, mean over the bands;
//! - `attack_envelope`: scipy `sosfiltfilt` (odd padding) of a 2nd-order high-pass, then the
//!   mean energy over `k` samples (`np.convolve(.., mode="same")`).
//!
//! Audio crosses as little-endian float32 bytes (`y.tobytes()`), results come back the same way
//! (`np.frombuffer(.., np.float32)`). Each step follows the Python libraries' dtypes and order;
//! the FFT and the band sums are not bit-identical, so results match to float32 rounding.

#![forbid(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use realfft::RealFftPlanner;

const SR: f64 = 44100.0;
const N_FFT: usize = 1024;
const N_MELS: usize = 64;
const FMAX: f64 = 16000.0;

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

/// `librosa.filters.mel(sr, n_fft, n_mels, fmax=FMAX, norm="slaney", dtype=float32)`, each band as
/// (first bin, weights).
fn mel_bands() -> Vec<(usize, Vec<f32>)> {
    let nb = N_FFT / 2 + 1;
    let val = 1.0 / (N_FFT as f64 * (1.0 / SR));
    let fftfreqs: Vec<f64> = (0..nb).map(|k| k as f64 * val).collect();
    let mel_f: Vec<f64> = linspace(hz_to_mel(0.0), hz_to_mel(FMAX), N_MELS + 2).into_iter().map(mel_to_hz).collect();
    (0..N_MELS)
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

/// scipy `get_window("hann", N_FFT)` (periodic): `0.5 + 0.5 cos(linspace(-pi, pi, N + 1)[:-1])`.
fn hann() -> Vec<f64> {
    let fac = linspace(-std::f64::consts::PI, std::f64::consts::PI, N_FFT + 1);
    fac[..N_FFT].iter().map(|&x| 0.5 + 0.5 * x.cos()).collect()
}

fn onset(y: &[f32], hop: usize) -> Vec<f32> {
    let n_frames = 1 + y.len() / hop; // centred: N_FFT / 2 zeros on each side
    let (w, bands) = (hann(), mel_bands());
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT);
    let mut db = vec![0f32; n_frames * N_MELS];
    // frames are independent: up to 4 threads (the engine runs at below-normal priority)
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let per = n_frames.div_ceil(threads) * N_MELS;
    std::thread::scope(|sc| {
        for (c, chunk) in db.chunks_mut(per).enumerate() {
            let (fft, w, bands) = (&fft, &w, &bands);
            sc.spawn(move || {
                let (mut frame, mut spec) = (fft.make_input_vec(), fft.make_output_vec());
                let mut power = vec![0f32; N_FFT / 2 + 1];
                for (r, row) in chunk.chunks_mut(N_MELS).enumerate() {
                    let t = c * per / N_MELS + r;
                    for (i, x) in frame.iter_mut().enumerate() {
                        let j = (t * hop + i).wrapping_sub(N_FFT / 2);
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
    // lag 1, then shifted right by lag + N_FFT / (2 hop) frames (zeros) and cut to n_frames
    let shift = 1 + N_FFT / (2 * hop);
    (0..n_frames)
        .map(|t| {
            if t < shift {
                return 0.0;
            }
            let (a, b) = (&db[(t - shift) * N_MELS..][..N_MELS], &db[(t - shift + 1) * N_MELS..][..N_MELS]);
            let mut s = 0f32;
            for m in 0..N_MELS {
                s += 0f32.max(b[m] - a[m]);
            }
            s / N_MELS as f32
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

/// Onset strength of float32 audio at 44.1 kHz, one value per `hop` samples (float32 bytes).
#[pyfunction]
fn onset_strength<'py>(py: Python<'py>, y: &Bound<'py, PyBytes>, hop: usize) -> PyResult<Bound<'py, PyBytes>> {
    if hop == 0 {
        return Err(PyValueError::new_err("hop must be positive"));
    }
    let y = floats(y.as_bytes())?;
    Ok(bytes(py, &onset(&y, hop)))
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
    Ok(())
}
