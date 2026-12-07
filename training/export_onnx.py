"""Export the AI models to ONNX for ai_models.py (the app itself needs no PyTorch). Needs torch, demucs and beat_this.
  python training/export_onnx.py demucs                 -> tools/models/htdemucs.onnx
  python training/export_onnx.py beat_this [final0]     -> tools/models/beat_this-final0.onnx
  python training/export_onnx.py beat_this my.ckpt      -> my.onnx next to the checkpoint (use it with --checkpoint my.onnx)
Each export is checked against the PyTorch model when onnxruntime is installed."""
import sys
from pathlib import Path

import numpy as np
import torch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import ai_models  # noqa: E402


class DemucsCore(torch.nn.Module):
    """HTDemucs.forward between _magnitude and _mask (eval, one 7.8 s segment): (mix, CaC spectrogram) ->
    (frequency-branch spectrogram, time-branch waveform), both de-normalised. STFT / iSTFT stay in numpy."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix, mag):
        from einops import rearrange
        self_ = self.m
        x = mag
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(self_.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(self_.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = self_.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and self_.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = self_.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + self_.freq_emb_scale * emb
            saved.append(x)
        if self_.crosstransformer:
            if self_.bottom_channels:
                f = x.shape[2]
                x = rearrange(x, "b c f t-> b c (f t)")
                x = self_.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = self_.channel_upsampler_t(xt)
            x, xt = self_.crosstransformer(x, xt)
            if self_.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)")
                x = self_.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = self_.channel_downsampler_t(xt)
        for idx, decode in enumerate(self_.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = self_.depth - len(self_.tdecoder)
            if idx >= offset:
                tdec = self_.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(self_.sources)
        x = x.view(B, S, -1, Fq, T) * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, mix.shape[-1]) * stdt[:, None] + meant[:, None]
        return x, xt


class BeatThisNet(torch.nn.Module):
    """Linear magnitude spectrogram (1, T, 513) -> beat and downbeat logits (1, T): LogMelSpect's mel filterbank and
    log1p(1000 x), then the network."""

    def __init__(self, model):
        super().__init__()
        from beat_this.preprocessing import LogMelSpect
        self.model = model
        self.register_buffer("fb", LogMelSpect().spect_class.mel_scale.fb.clone())

    def forward(self, spect):
        y = self.model(torch.log1p(1000 * torch.matmul(spect, self.fb)))
        return y["beat"], y["downbeat"]


def check(path, net, feeds):
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: export not checked")
        return
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for feed in feeds:
        with torch.no_grad():
            want = net(*[torch.from_numpy(v) for v in feed.values()])
        got = s.run(None, feed)
        err = max(float(np.abs(g - w.numpy()).max() / (np.abs(w.numpy()).max() + 1e-9)) for g, w in zip(got, want))
        print(f"onnx vs torch {[v.shape for v in feed.values()]}: max relative error {err:.1e}")
        assert err < 1e-3, err


def export_demucs(out: Path):
    from demucs.pretrained import get_model
    bag = get_model("htdemucs")
    assert len(bag.models) == 1
    m = bag.models[0].eval()
    assert m.sources[ai_models.DRUMS] == "drums" and int(m.segment * m.samplerate) == ai_models.SEGMENT
    net = DemucsCore(m).eval()
    mix = torch.randn(1, 2, ai_models.SEGMENT)
    mag = m._magnitude(m._spec(mix))
    torch.onnx.export(net, (mix, mag), str(out), input_names=["mix", "mag"], output_names=["spec", "wave"],
                      opset_version=17, dynamo=False)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, ai_models.SEGMENT)).astype(np.float32) * 0.3
    z = ai_models._spec(x)
    C, F, T = z.shape
    check(out, net, [{"mix": x[None], "mag": np.stack([z.real, z.imag], 1).reshape(1, 2 * C, F, T).astype(np.float32)}])


def export_beat_this(checkpoint: str, out: Path):
    from beat_this.inference import load_model
    net = BeatThisNet(load_model(checkpoint, "cpu")).eval()
    spect = torch.rand(1, ai_models.CHUNK, 513)
    torch.onnx.export(net, (spect,), str(out), input_names=["spect"], output_names=["beat", "downbeat"],
                      dynamic_axes={"spect": {1: "T"}, "beat": {1: "T"}, "downbeat": {1: "T"}},
                      opset_version=17, dynamo=False)
    rng = np.random.default_rng(0)
    check(out, net, [{"spect": rng.random((1, T, 513), dtype=np.float32)} for T in (ai_models.CHUNK, 812)])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    ai_models.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # not under no_grad: there nn.MultiheadAttention takes its fused fast path, which has no ONNX export
    if what == "demucs":
        export_demucs(ai_models.DEMUCS_ONNX)
    elif what == "beat_this":
        ck = sys.argv[2] if len(sys.argv) > 2 else "final0"
        export_beat_this(ck, Path(ck).with_suffix(".onnx") if ck.endswith(".ckpt") else ai_models.beat_this_onnx(ck))
    else:
        sys.exit(__doc__)
    print("done")
