"""Builds training/AutoTimer_finetune.ipynb (the Colab notebook). Edit the cells here, then run:
  python training/make_notebook.py
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# AutoTimer: fine-tune Beat This! on osu! timing

Teaches AutoTimer's beat tracker (Beat This! `final0`) from human-timed osu! maps.

**Before you start**
1. *Runtime → Change runtime type → GPU* (A100 is fastest; L4 works, about 2–3× slower).
2. Upload `osu_beats.zip` to Google Drive, in a folder `AutoTimer` (so: `MyDrive/AutoTimer/osu_beats.zip`).
3. *Runtime → Run all*. Keep the tab open: if Colab disconnects, run all again; finished steps are skipped
   and training resumes from its last checkpoint.

**What happens**

| step | what | A100 time |
|---|---|---|
| 3 | unpack the dataset | 2 min |
| 4 | separate the drums with Demucs (same as the app), make spectrograms + speed / pitch variants | 1–1.5 h |
| 5 | check every map's timing against the original model: drop broken timing, fix small offsets | 5 min |
| 6 | fine-tune | 1–2 h |
| 7 | save `autotimer_osu.ckpt` to Drive and compare it with the original model | 5 min |

The dataset and the model are made from copyrighted songs: keep them in your own Drive, don't share them.
""")

code(r"""
#@title 1. Settings + Google Drive
DRIVE_DIR = "/content/drive/MyDrive/AutoTimer"   # holds osu_beats.zip; results are saved here too
EPOCHS = 20          # passes over the data (each pass sees every song ~7 times in 30 s excerpts)
LR = 1e-4            # learning rate (the original training used 8e-4 from scratch; fine-tuning needs less)
BATCH = 8
RESUME = True        # continue the last unfinished training run if there is one
TEMPO_AUG = {"min": -20, "max": 20, "stride": 8}   # time-stretched copies: -20, -12, -4, +4, +12, +20 %
PITCH_AUG = {"min": -2, "max": 2}                 # pitch-shifted copies: -2 ... +2 semitones
MASK_AUG = {"kind": "permute", "min_count": 1, "max_count": 6, "min_len": 0.1, "max_len": 2.0,
            "min_parts": 5, "max_parts": 9}        # shuffles short pieces of the spectrogram (done on the fly)
DROP_BELOW = 0.5     # step 5: drop a map whose timing matches the original model's beats less than this (F-measure, any level)

import os, json, shutil, subprocess, sys, time
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
import torch
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > GPU"
print(torch.cuda.get_device_name(0), "|", os.cpu_count(), "CPU cores")
ZIP = Path(DRIVE_DIR) / "osu_beats.zip"
assert ZIP.exists(), f"Upload osu_beats.zip to {DRIVE_DIR} first"
DATA = Path("/content/data")          # Beat This! data folder (spectrograms + annotations)
SRC = Path("/content/osu_beats")      # the unpacked upload
RUNS = Path(DRIVE_DIR) / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
""")

code(r"""
#@title 2. Install Beat This!, Demucs and helpers (2 min)
!pip -q install "beat_this @ https://github.com/CPJKU/beat_this/archive/main.zip" pytorch_lightning pedalboard demucs mir_eval soxr onnx
!wget -q -O /content/ai_models.py https://raw.githubusercontent.com/AthenaCollab/auto-osu-bpm/main/ai_models.py
!wget -q -O /content/export_onnx.py https://raw.githubusercontent.com/AthenaCollab/auto-osu-bpm/main/training/export_onnx.py
!wget -q -O /content/auto_osu_bpm.py https://raw.githubusercontent.com/AthenaCollab/auto-osu-bpm/main/auto_osu_bpm.py
!wget -q -O /content/redlines.py https://raw.githubusercontent.com/AthenaCollab/auto-osu-bpm/main/redlines.py
print("ok")
""")

code(r"""
#@title 3. Unpack the dataset
if not (SRC / "annotations/osu/single.split").exists():
    !unzip -q -o "{ZIP}" -d /content
stems = [l.split("\t")[0] for l in (SRC / "annotations/osu/single.split").read_text().splitlines() if l.strip()]
parts = dict(l.split("\t") for l in (SRC / "annotations/osu/single.split").read_text().splitlines() if l.strip())
print(len(stems), "songs:", sum(v == "train" for v in parts.values()), "train,", sum(v == "val" for v in parts.values()), "val")
""")

code(r'''
#@title 4. Separate drums + make spectrograms (1-1.5 h on an A100; a rerun skips finished songs)
# Two versions of every song, as two Beat This! datasets:
#   osu_mix  the song itself
#   osu_app  what AutoTimer feeds Beat This!: 80% Demucs drums + 20% mix where the drums play (the app's adaptive blend)
import numpy as np, soundfile as sf, soxr
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/content")
import auto_osu_bpm as at
from beat_this.dataset.augment import precomputed_augmentation_filenames
from pedalboard import time_stretch

_t = np.random.randn(22050 * 4).astype(np.float32)
_r = len(time_stretch(_t[None], 22050, stretch_factor=1.2)[0]) / len(_t)
assert abs(_r - 1 / 1.2) < 0.02, f"pedalboard stretch direction unexpected ({_r:.3f})"

SETS = ("osu_mix", "osu_app")
AUG_FILES = precomputed_augmentation_filenames({"tempo": TEMPO_AUG, "pitch": PITCH_AUG})
for ds in SETS:
    dst = DATA / "annotations" / ds
    if not (dst / "annotations" / "beats").exists():
        shutil.copytree(SRC / "annotations/osu/annotations/beats", dst / "annotations" / "beats")
    for f in ("info.json", "single.split"):
        if not (dst / f).exists():
            shutil.copy(SRC / "annotations/osu" / f, dst / f)
print(len(stems), "songs x", len(SETS), "versions x", len(AUG_FILES), "spectrograms each")

# the spectrogram worker lives in a file so it can run in clean "spawn" processes (no CUDA state copied)
Path("/content/spect_worker.py").write_text("""
import os, numpy as np, torch
from pathlib import Path
from pedalboard import time_stretch
from beat_this.preprocessing import LogMelSpect
torch.set_num_threads(1)
_mel = None
def make_spects(sig22, out_dir, files):
    global _mel
    if _mel is None:
        _mel = LogMelSpect()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in files:
        p = out_dir / fn
        if p.exists():
            continue
        name = fn[:-4]
        if name == "track":
            y = sig22
        elif "_ts" in name:   # tempo +p %: the audio plays 1 + p/100 times faster (Beat This!'s convention)
            y = time_stretch(sig22[None], 22050, stretch_factor=1 + int(name.split("_ts")[1]) / 100)[0]
        else:
            y = time_stretch(sig22[None], 22050, stretch_factor=1.0,
                             pitch_shift_in_semitones=int(name.split("_ps")[1]))[0]
        with torch.no_grad():
            s = _mel(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))).numpy().astype(np.float16)
        tmp = str(p)[:-4] + ".tmp.npy"
        np.save(tmp, s)
        os.replace(tmp, p)
    return str(out_dir)
""")
import importlib, spect_worker
importlib.reload(spect_worker)

def finished(s):
    return all((DATA / "audio/spectrograms" / ds / s / fn).exists() for ds in SETS for fn in AUG_FILES)

todo = [s for s in stems if not finished(s)]
print(len(todo), "songs to process")
if todo:
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    demucs = get_model("htdemucs")
    DRUMS = demucs.sources.index("drums")

    def drum_stem(y):
        """Same as the app: demucs.separate -n htdemucs --shifts 0 (normalize, separate, rescale if it would clip)."""
        wav = torch.from_numpy(np.ascontiguousarray(y.T))
        ref = wav.mean(0)
        wav = (wav - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            src = apply_model(demucs, wav[None], device="cuda", shifts=0, split=True, overlap=0.25, progress=False)[0]
        d = src[DRUMS] * ref.std() + ref.mean()
        d = d / max(1.01 * float(d.abs().max()), 1.0)
        return d.mean(0).numpy()

    pool = ProcessPoolExecutor(max(1, os.cpu_count() - 1), mp_context=mp.get_context("spawn"))
    pending, t0, bypass = [], time.time(), 0
    for i, s in enumerate(todo):
        y, sr = sf.read(SRC / "audio" / f"{s}.ogg", dtype="float32", always_2d=True)
        assert sr == at.SR, (s, sr)
        mix, drums = y.mean(1), drum_stem(y)
        n = min(len(mix), len(drums))
        mix, drums = mix[:n], drums[:n]
        if at.demucs_smeared(mix, drums)[0]:   # the app skips Demucs on drumless / chiptune songs, so do we
            app, bypass = mix, bypass + 1
        else:
            app = at.adaptive_blend(mix, drums)[0]
        for ds, sig in (("osu_mix", mix), ("osu_app", app)):
            sig22 = soxr.resample(sig, at.SR, 22050).astype(np.float32)
            pending.append(pool.submit(spect_worker.make_spects, sig22, str(DATA / "audio/spectrograms" / ds / s), AUG_FILES))
        while len(pending) > 2 * os.cpu_count():
            pending.pop(0).result()
        if i % 10 == 0 or i == len(todo) - 1:
            el = time.time() - t0
            print(f"{i + 1}/{len(todo)} songs | {el / 60:.0f} min | about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left")
    for f in pending:
        f.result()
    pool.shutdown()
    print(f"done; Demucs skipped on {bypass} drumless songs")
print("all spectrograms ready:", all(finished(s) for s in stems))
''')

code(r'''
#@title 5. Check the timing against the original model (drops broken maps, fixes small offsets)
import mir_eval, pandas as pd
from beat_this.inference import Spect2Frames
from beat_this.model.postprocessor import Postprocessor
pp = Postprocessor("minimal", 50)
s2f = Spect2Frames("final0", device="cuda")

def fm(ref, est):
    return mir_eval.beat.f_measure(mir_eval.beat.trim_beats(ref), mir_eval.beat.trim_beats(est))

shifts_ms = np.arange(-50, 51, 2)
rows = []
for s in stems:
    spect = torch.from_numpy(np.load(DATA / "audio/spectrograms/osu_app" / s / "track.npy").astype(np.float32)).cuda()
    bl, dl = s2f(spect)
    prob = torch.sigmoid(bl).cpu().numpy()
    pred = np.asarray(pp(bl, dl)[0])
    t = np.loadtxt(SRC / "annotations/osu/annotations/beats" / f"{s}.beats", ndmin=2)[:, 0]
    fr = np.arange(len(prob)) / 50.0
    score = [np.interp(t + sh / 1000.0, fr, prob).mean() for sh in shifts_ms]
    best = int(shifts_ms[int(np.argmax(score))])
    tt = t + best / 1000.0
    levels = {"same": tt, "double": np.sort(np.r_[tt, (tt[:-1] + tt[1:]) / 2]), "half": tt[::2], "half_off": tt[1::2]}
    f = {k: fm(v, pred) for k, v in levels.items()}
    rows.append({"stem": s, "part": parts[s], "shift_ms": best, "f_same": f["same"], "f_any": max(f.values()),
                 "model_level": max(f, key=f.get)})
df = pd.DataFrame(rows)
bias = float(df.shift_ms.median())      # the original model's own latency vs osu! timing: kept as it is
df["fix_ms"] = df.shift_ms - bias       # per-map correction on top of that
df["drop"] = (df.f_any < DROP_BELOW) | (df.fix_ms.abs() >= 40)
df.to_csv(Path(DRIVE_DIR) / "label_check.csv", index=False)
print(f"model bias {bias:+.0f} ms | per-map fixes: median |fix| {df.fix_ms.abs().median():.0f} ms, "
      f"{(df.fix_ms.abs() >= 6).sum()} maps shifted by 6+ ms")
print(f"dropped {int(df['drop'].sum())} of {len(df)} maps (timing doesn't match the music): saved in label_check.csv")
print("model hears a different level than the mapper (kept, that's what we teach):",
      df[~df["drop"]].model_level.value_counts().to_dict())
display(df.sort_values("f_any").head(15)[["stem", "f_any", "shift_ms", "model_level", "drop"]])

keep = df[~df["drop"]]
for ds in SETS:
    a = DATA / "annotations" / ds
    for r in keep.itertuples():
        ann = np.loadtxt(SRC / "annotations/osu/annotations/beats" / f"{r.stem}.beats", ndmin=2)
        if abs(r.fix_ms) >= 6:
            ann[:, 0] += r.fix_ms / 1000.0
        ann = ann[ann[:, 0] >= 0]
        np.savetxt(a / "annotations/beats" / f"{r.stem}.beats", ann, fmt=["%.5f", "%d"], delimiter="\t")
    (a / "single.split").write_text("".join(f"{r.stem}\t{r.part}\n" for r in keep.itertuples()))
print("training on", int((keep.part == "train").sum()), "songs, validating on", int((keep.part == "val").sum()))
del s2f
torch.cuda.empty_cache()
''')

code(r'''
#@title 6. Fine-tune (1-2 h on an A100). Checkpoints go to Drive, so a disconnect loses at most one epoch.
import inspect, pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from beat_this.dataset.dataset import BeatDataModule
from beat_this.model.pl_module import PLBeatThis
from beat_this.inference import load_checkpoint
torch.set_float32_matmul_precision("high")

class FineTune(PLBeatThis):
    def on_after_batch_transfer(self, batch, dataloader_idx):
        batch["spect"] = batch["spect"].float()   # spectrograms are stored as float16 to save disk
        return batch

dm = BeatDataModule(DATA, batch_size=BATCH, train_length=1500, num_workers=min(8, os.cpu_count()),
                    augmentations={"tempo": TEMPO_AUG, "pitch": PITCH_AUG, "mask": MASK_AUG},
                    test_dataset="none", length_based_oversampling_factor=1)
dm.setup("fit")

runs = sorted(p for p in RUNS.iterdir() if (p / "last.ckpt").exists() and not (p / "FINISHED").exists())
resume = runs[-1] / "last.ckpt" if RESUME and runs else None
run_dir = resume.parent if resume else RUNS / time.strftime("%Y%m%d-%H%M")
run_dir.mkdir(parents=True, exist_ok=True)

ck = load_checkpoint("final0")
hp = {k: v for k, v in ck["hyper_parameters"].items() if k in inspect.signature(PLBeatThis).parameters}
hp.update(lr=LR, max_epochs=EPOCHS, warmup_steps=300, pos_weights=dm.get_train_positive_weights(widen_target_mask=3))
model = FineTune(**hp)
model.load_state_dict(ck["state_dict"])

ckpt_cb = ModelCheckpoint(dirpath=run_dir, filename="best", monitor="val_F-measure_beat", mode="max",
                          save_top_k=1, save_last=True, enable_version_counter=False)
trainer = pl.Trainer(max_epochs=EPOCHS, accelerator="gpu", devices=1,
                     precision="bf16-mixed" if torch.cuda.get_device_capability()[0] >= 8 else "16-mixed",  # bf16: A100 / L4 and newer
                     callbacks=[ckpt_cb, LearningRateMonitor("step")], gradient_clip_val=1.0,
                     log_every_n_steps=50, default_root_dir="/content/lightning", num_sanity_val_steps=0)
print("run folder:", run_dir, "| resuming" if resume else "| new run")
trainer.fit(model, dm, ckpt_path=str(resume) if resume else None)
(run_dir / "FINISHED").write_text(str(ckpt_cb.best_model_score))
print("best val F-measure:", ckpt_cb.best_model_score)
''')

code(r'''
#@title 7. Save autotimer_osu.onnx (+ .ckpt) to Drive + compare with the original model on the validation songs
import mir_eval, pandas as pd
from beat_this.inference import Spect2Frames
from beat_this.model.postprocessor import Postprocessor
pp = Postprocessor("minimal", 50)
done_runs = sorted(p for p in RUNS.iterdir() if (p / "FINISHED").exists() and (p / "best.ckpt").exists())
best = done_runs[-1] / "best.ckpt"
full = torch.load(best, map_location="cpu", weights_only=False)
hp_out = json.loads(json.dumps(dict(full["hyper_parameters"]), default=float))
OUT = Path(DRIVE_DIR) / "autotimer_osu.ckpt"
torch.save({"state_dict": full["state_dict"], "hyper_parameters": hp_out}, OUT)
print("saved", OUT, f"({OUT.stat().st_size / 1e6:.0f} MB) from", best)
!python /content/export_onnx.py beat_this "{OUT}"
print("saved", OUT.with_suffix(".onnx"), "(what AutoTimer uses: it runs without PyTorch)")

val = [l.split("\t")[0] for l in (DATA / "annotations/osu_app/single.split").read_text().splitlines()
       if l.strip().endswith("\tval")]

def evaluate(ckpt, ds):
    s2f = Spect2Frames(ckpt, device="cuda")
    out = []
    for s in val:
        spect = torch.from_numpy(np.load(DATA / "audio/spectrograms" / ds / s / "track.npy").astype(np.float32)).cuda()
        bl, dl = s2f(spect)
        est = np.asarray(pp(bl, dl)[0])
        ref = np.loadtxt(DATA / "annotations" / ds / "annotations/beats" / f"{s}.beats", ndmin=2)[:, 0]
        r, e = mir_eval.beat.trim_beats(ref), mir_eval.beat.trim_beats(est)
        cmlc, cmlt, amlc, amlt = mir_eval.beat.continuity(r, e)
        d = np.abs(ref[:, None] - est[None, :]).min(1) if len(est) else np.full(len(ref), 1.0)
        out.append({"F-measure": mir_eval.beat.f_measure(r, e), "same level (CMLt)": cmlt, "any level (AMLt)": amlt,
                    "within 20 ms": float((d <= 0.020).mean())})
    return pd.DataFrame(out).mean()

for ds, label in (("osu_app", "drum blend (what the app uses)"), ("osu_mix", "plain mix")):
    t = pd.DataFrame({"original final0": evaluate("final0", ds), "fine-tuned": evaluate(str(OUT), ds)})
    print(f"\n{len(val)} validation songs, {label}:")
    display(t.style.format("{:.1%}"))
print("\nNext: download autotimer_osu.onnx from", DRIVE_DIR, "and pick it in AutoTimer (Settings > Beat model > Choose...).")
''')

md(r"""
## Use the model
1. In Google Drive, download `AutoTimer/autotimer_osu.onnx` (about 80 MB). The `.ckpt` next to it is the
   PyTorch original, for further training; AutoTimer itself has no PyTorch.
2. Put it in your AutoTimer folder (anywhere works).
3. AutoTimer → **Beat model → Choose...** → pick the file. **Built-in** switches back.
   Command line: `python auto_osu_bpm.py song.mp3 --checkpoint autotimer_osu.onnx`.

Results made with the new model are saved separately from the built-in model's, so you can compare both.

**Is it better?** Step 7 compares on held-out songs, but the real test is AutoTimer's benchmark (red lines
vs mappers, within 10 ms): `AT_ARGS="--checkpoint autotimer_osu.onnx" python tests/bench.py run ...`.
The benchmark maps were kept out of the training data.
""")

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("AutoTimer_finetune.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
print("wrote", out)
