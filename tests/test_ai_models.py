"""ai_models.py's numpy steps against the demucs / beat_this code they replace (skipped without torch, demucs and
beat_this; the ONNX networks themselves are checked by training/export_onnx.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
pytest.importorskip("demucs")
pytest.importorskip("beat_this")
import ai_models as am  # noqa: E402

rng = np.random.default_rng(0)


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / (np.abs(np.asarray(b)).max() + 1e-12))


def test_stft_and_demucs_spec_match_torch():
    from demucs.htdemucs import HTDemucs
    from demucs.spec import ispectro, spectro
    x = rng.standard_normal((2, 50000)).astype(np.float32)
    z = spectro(torch.from_numpy(x), 4096, 1024)
    assert rel(am.stft(x, 4096, 1024), z.numpy()) < 1e-5
    assert rel(am.istft(z.numpy(), 1024, 50000), ispectro(z, 1024, length=50000).numpy()) < 1e-5
    m = HTDemucs(["drums", "bass", "other", "vocals"])  # only _spec / _ispec are used: no weights needed
    zs = m._spec(torch.from_numpy(x))
    assert rel(am._spec(x), zs.numpy()) < 1e-5
    assert rel(am._ispec(zs.numpy(), 50000), m._ispec(zs, 50000).numpy()) < 1e-5


def _fake_chunk(x):  # position-dependent and nonlinear, so a misplaced chunk or weight shows
    return np.tanh(x) * np.linspace(0.5, 1.5, x.shape[-1], dtype=np.float32)


@pytest.mark.parametrize("n", [am.SEGMENT // 3, am.SEGMENT * 3 + 12345])
def test_separate_chunking_matches_apply_model(monkeypatch, n):
    from demucs.apply import apply_model
    from demucs.htdemucs import HTDemucs

    class Fake(HTDemucs):
        def forward(self, mix):
            out = torch.from_numpy(_fake_chunk(mix[0].numpy()))
            return out[None, None].repeat(1, len(self.sources), 1, 1)

    model = Fake(["drums", "bass", "other", "vocals"], segment=7.8).eval()
    wav = (rng.standard_normal((2, n)) * 0.2).astype(np.float32)
    ref = wav.mean(0)
    x = torch.from_numpy((wav - ref.mean()) / ref.std(ddof=1))
    want = apply_model(model, x[None], shifts=0, split=True, overlap=0.25)[0, 0].numpy() * ref.std(ddof=1) + ref.mean()
    monkeypatch.setattr(am, "_drums_chunk", lambda sess, c: _fake_chunk(c))
    got = am.separate(None, wav, progress=lambda i, k: None)
    assert rel(got, want) < 1e-5


@pytest.mark.parametrize("T", [700, 1500, 4321])
def test_beat_this_chunking_matches(T):
    from beat_this.inference import split_predict_aggregate
    spect = rng.random((T, 513), dtype=np.float32)

    def net(c):  # any per-frame function of the chunk, with a dependence on the position in the chunk
        return c.sum(-1) * np.linspace(1, 2, len(c), dtype=np.float32), c[:, 0] - np.float32(0.5)

    def tnet(c):
        b, d = net(c[0].numpy())
        return {"beat": torch.from_numpy(b)[None], "downbeat": torch.from_numpy(d)[None]}

    want = split_predict_aggregate(torch.from_numpy(spect), 1500, 6, "keep_first", tnet)
    bt = am.BeatThis.__new__(am.BeatThis)
    bt._run = net
    import types
    bt.logits = types.MethodType(am.BeatThis.logits, bt)
    am_stft = am.stft
    try:
        am.stft = lambda y, nfft, hop: spect.T  # feed the spectrogram directly
        got = bt.logits(np.zeros(10, np.float32), 22050)
    finally:
        am.stft = am_stft
    assert np.array_equal(got[0], want["beat"].numpy())
    assert np.array_equal(got[1], want["downbeat"].numpy())


def test_beat_this_spectrogram_matches_torchaudio():
    import torchaudio
    y = rng.standard_normal(30000).astype(np.float32)
    want = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=441, normalized="frame_length", power=1)(torch.from_numpy(y))
    assert rel(np.abs(am.stft(y, 1024, 441)), want.numpy()) < 1e-5


def test_frames2beats_matches_postprocessor():
    from beat_this.model.postprocessor import Postprocessor
    pp = Postprocessor("minimal")
    for _ in range(20):
        b = (rng.standard_normal(3000) * 4).astype(np.float32)
        d = (rng.standard_normal(3000) * 4 - 2).astype(np.float32)
        b[100:103] = 9  # a plateau: merged to its mean
        wb, wd = pp(torch.from_numpy(b), torch.from_numpy(d))
        gb, gd = am.frames2beats(b, d)
        assert np.array_equal(gb, wb) and np.array_equal(gd, wd)
