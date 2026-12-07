"""The AI models on ONNX Runtime, without PyTorch: Demucs (htdemucs) drum separation and Beat This! beat tracking.
DirectML runs them on any DirectX 12 GPU (NVIDIA, AMD, Intel), else the CPU. The networks are exported by
training/export_onnx.py; the steps around them (STFT, chunking, overlap-add, peak picking) are numpy ports of
demucs 4.0.1 (`demucs.separate -n htdemucs --two-stems drums --shifts 0`) and beat_this 1.1 (Audio2Beats, minimal
postprocessing). tests/test_ai_models.py checks them against the originals."""
import math
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "tools" / "models"
DEMUCS_ONNX = MODEL_DIR / "htdemucs.onnx"


def beat_this_onnx(checkpoint: str) -> Path:
    """A Beat This! name (final0, small0, ...) -> its exported model; a .onnx path as it is."""
    return Path(checkpoint) if checkpoint.lower().endswith(".onnx") else MODEL_DIR / f"beat_this-{checkpoint}.onnx"


def available(path: Path) -> bool:
    if not Path(path).is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def session(path: Path, device: str | None):
    """An inference session on the GPU (DirectML) unless device is "cpu" or there is none. -> (session, "gpu"|"cpu")"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    prov = ["CPUExecutionProvider"]
    if device != "cpu" and "DmlExecutionProvider" in ort.get_available_providers():
        so.enable_mem_pattern = False  # DirectML needs both
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")  # DML's fused kernels corrupt htdemucs' output
        try:
            s = ort.InferenceSession(str(path), so, providers=["DmlExecutionProvider"] + prov)
            return s, "gpu"
        except Exception as e:  # e.g. the GPU's memory is taken by another run
            print(f"[onnx] GPU unavailable ({str(e).splitlines()[0][:120]}) - using the CPU", flush=True)
    return ort.InferenceSession(str(path), providers=prov), "cpu"


def _progress(i: int, n: int) -> None:
    # "NN%|" is what the GUI reads off demucs' progress bar; \r keeps the console to one line
    print(f"\r[demucs] {100 * i // n:3d}%| chunk {i}/{n}", end="\n" if i == n else "", flush=True)


# --------------------------------------------------------------------------- STFT (torch.stft / istft, center=True)
def _hann(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)  # torch.hann_window: periodic


def stft(x: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    """torch.stft(normalized=True, center=True, pad_mode="reflect", onesided) of (..., n) -> (..., nfft//2+1, frames)"""
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(nfft // 2, nfft // 2)], mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(xp, nfft, axis=-1)[..., ::hop, :]
    z = np.fft.rfft(frames * _hann(nfft), axis=-1) * np.float32(nfft ** -0.5)
    return np.swapaxes(z, -1, -2).astype(np.complex64)


def istft(z: np.ndarray, hop: int, length: int) -> np.ndarray:
    """torch.istft(normalized=True, center=True, length=length) of (..., F, frames); nfft must be a multiple of hop."""
    nfft = 2 * z.shape[-2] - 2
    T, r = z.shape[-1], nfft // hop
    win = _hann(nfft)
    fr = np.fft.irfft(np.swapaxes(z, -1, -2) * np.float32(nfft ** 0.5), n=nfft, axis=-1).astype(np.float32) * win
    blocks = fr.reshape(*fr.shape[:-1], r, hop)
    y = np.zeros(z.shape[:-2] + (hop * (T + r - 1),), np.float32)
    env = np.zeros(hop * (T + r - 1), np.float32)
    w2 = (win * win).reshape(r, hop)
    for k in range(r):
        y[..., k * hop: (k + T) * hop] += blocks[..., :, k, :].reshape(*blocks.shape[:-3], T * hop)
        env[k * hop: (k + T) * hop] += np.tile(w2[k], T)
    s = nfft // 2
    y, env = y[..., s: s + length], env[s: s + length]
    return y / np.where(env > 1e-11, env, 1)


# --------------------------------------------------------------------------- Demucs
SEGMENT = 343980  # htdemucs' training segment: 7.8 s at 44.1 kHz
HOP, NFFT = 1024, 4096
DRUMS = 0  # htdemucs.sources = [drums, bass, other, vocals]


def _spec(x: np.ndarray) -> np.ndarray:
    """HTDemucs._spec: (C, n) -> (C, 2048, ceil(n / hop)) complex"""
    n = x.shape[-1]
    le = math.ceil(n / HOP)
    pad = HOP // 2 * 3
    z = stft(np.pad(x, ((0, 0), (pad, pad + le * HOP - n)), mode="reflect"), NFFT, HOP)[..., :-1, :]
    return z[..., 2: 2 + le]


def _ispec(z: np.ndarray, length: int) -> np.ndarray:
    """HTDemucs._ispec: (C, 2048, T) complex -> (C, length)"""
    z = np.pad(z, ((0, 0), (0, 1), (2, 2)))
    pad = HOP // 2 * 3
    le = HOP * math.ceil(length / HOP) + 2 * pad
    return istft(z, HOP, le)[..., pad: pad + length]


def _drums_chunk(sess, x: np.ndarray) -> np.ndarray:
    """htdemucs on one (2, SEGMENT) chunk of the normalised mix -> its (2, SEGMENT) drum stem"""
    z = _spec(x)
    C, F, T = z.shape
    mag = np.stack([z.real, z.imag], 1).reshape(1, 2 * C, F, T).astype(np.float32)  # complex as channels
    spec, wave = sess.run(None, {"mix": x[None].astype(np.float32), "mag": mag})
    m = spec[0, DRUMS].reshape(C, 2, F, T)
    return _ispec(m[:, 0] + 1j * m[:, 1], SEGMENT) + wave[0, DRUMS]


def separate(sess, wav: np.ndarray, progress=_progress) -> np.ndarray:
    """demucs.separate's drum stem of a (2, n) float32 mix (split into 7.8 s chunks, 25 % overlap, no shifts)."""
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std(ddof=1)
    x = (wav - mean) / std
    n = x.shape[-1]
    stride = int(0.75 * SEGMENT)
    weight = np.concatenate([np.arange(1, SEGMENT // 2 + 1), np.arange(SEGMENT - SEGMENT // 2, 0, -1)]).astype(np.float32)
    weight /= weight.max()
    out = np.zeros((2, n), np.float32)
    total = np.zeros(n, np.float32)
    offsets = range(0, n, stride)
    for i, off in enumerate(offsets):
        clen = min(n - off, SEGMENT)
        start = off - (SEGMENT - clen) // 2  # a short last chunk is centred: real audio on the left, zeros after the end
        a, b = max(0, start), min(n, start + SEGMENT)
        chunk = np.pad(x[:, a:b], ((0, 0), (a - start, start + SEGMENT - b)))
        y = _drums_chunk(sess, chunk)[:, (SEGMENT - clen) // 2:][:, :clen]
        out[:, off: off + clen] += weight[:clen] * y
        total[off: off + clen] += weight[:clen]
        progress(i + 1, len(offsets))
    return out / total * std + mean


def rescale(y: np.ndarray) -> np.ndarray:
    """demucs' save_audio clip="rescale"; libsndfile then makes the 16-bit samples, as torchaudio's save does"""
    return y / max(1.01 * float(np.abs(y).max()), 1)


def separate_drums(wav_path: Path, drums_path: Path, device: str | None) -> None:
    """mix.wav -> drums.wav like `demucs.separate -n htdemucs --two-stems drums --shifts 0` (GPU, CPU if that fails)."""
    import soundfile as sf
    mix, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sr != 44100 or mix.shape[1] != 2:
        raise ValueError(f"{wav_path}: expected 44.1 kHz stereo, got {sr} Hz x {mix.shape[1]}")
    sess, dev = session(DEMUCS_ONNX, device)
    for attempt in ("first", "cpu"):
        print(f"[demucs] separating drums on {dev} ...", flush=True)
        try:
            drums = separate(sess, mix.T)
            break
        except Exception as e:  # e.g. out of VRAM
            if dev == "cpu":
                raise
            print(f"\n[demucs] GPU run failed ({str(e).splitlines()[0][:120]}) - retrying on CPU", flush=True)
            sess, dev = session(DEMUCS_ONNX, "cpu")
    tmp = drums_path.with_suffix(".tmp.wav")
    sf.write(str(tmp), rescale(drums).T, sr, subtype="PCM_16")
    tmp.replace(drums_path)  # never leave a half-written stem in the cache


# --------------------------------------------------------------------------- Beat This!
CHUNK, BORDER = 1500, 6  # frames (50 per second)


class BeatThis:
    """Beat This! frame logits from audio, as beat_this.inference.Audio2Frames does it."""

    def __init__(self, path: Path, device: str | None):
        self.sess, self.device = session(path, device)
        self.path = path

    def _run(self, spect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            b, d = self.sess.run(None, {"spect": spect[None]})
        except Exception as e:
            if self.device == "cpu":
                raise
            print(f"[beat_this] GPU run failed ({str(e).splitlines()[0][:120]}) - retrying on CPU", flush=True)
            self.sess, self.device = session(self.path, "cpu")
            b, d = self.sess.run(None, {"spect": spect[None]})
        return b[0], d[0]

    def logits(self, y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        if sr != 22050:
            import soxr
            y = soxr.resample(y, in_rate=sr, out_rate=22050)
        # linear magnitude spectrogram; the model file holds the mel filterbank and log1p(1000 x)
        spect = np.ascontiguousarray(np.abs(stft(np.asarray(y, np.float32), 1024, 441)).T)
        T = len(spect)
        starts = np.arange(-BORDER, T - BORDER, CHUNK - 2 * BORDER)
        if T > CHUNK - 2 * BORDER:
            starts[-1] = T - (CHUNK - BORDER)
        beat = np.full(T, -1000.0, np.float32)
        down = np.full(T, -1000.0, np.float32)
        for s in starts[::-1]:  # keep_first: earlier chunks overwrite later ones
            a, b = max(s, 0), min(s + CHUNK, T)
            chunk = np.pad(spect[a:b], ((max(0, -s), max(0, min(BORDER, s + CHUNK - T))), (0, 0)))
            pb, pd = self._run(chunk)
            beat[s + BORDER: s + CHUNK - BORDER] = pb[BORDER:-BORDER]
            down[s + BORDER: s + CHUNK - BORDER] = pd[BORDER:-BORDER]
        return beat, down


def _peaks(logits: np.ndarray) -> np.ndarray:
    """Frames that are the maximum of their +-3 frame window and above 0, adjacent ones merged to their mean."""
    mx = np.lib.stride_tricks.sliding_window_view(np.pad(logits, 3, constant_values=-np.inf), 7).max(1)
    out, c = [], 0
    for p2 in np.flatnonzero((logits == mx) & (logits > 0)).tolist():
        if out and p2 - out[-1] <= 1:  # out[-1] is the running mean of the group (beat_this.deduplicate_peaks)
            c += 1
            out[-1] += (p2 - out[-1]) / c
        else:
            out.append(p2)
            c = 1
    return np.array(out)


def frames2beats(beat: np.ndarray, down: np.ndarray, fps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """beat_this' minimal postprocessing: beat and downbeat times (s); each downbeat moved to its nearest beat."""
    bt = _peaks(beat) / fps
    dt = _peaks(down) / fps
    if len(bt):
        dt = bt[np.abs(bt[None] - dt[:, None]).argmin(1)] if len(dt) else dt
    return bt, np.unique(dt)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1 / (1 + np.exp(-x.astype(np.float32)))).astype(np.float32)
