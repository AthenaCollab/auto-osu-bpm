# Fine-tuning AutoTimer's beat tracker on osu! maps

AutoTimer's beat tracker is Beat This! (`final0`). It was trained on general music datasets with few
live-drummer metal songs, and none of them are osu! timing. Here it learns from human-timed osu! maps instead.
You train it on Google Colab and then pick the result in AutoTimer.

## 1. Make the dataset (on your PC)

```powershell
.venv\Scripts\python.exe training\export_osu_dataset.py "$env:LOCALAPPDATA\osu!" "$env:USERPROFILE\Documents\AutoTimer Training\osu_beats" --zip
```

- Takes about 30 minutes for ~700 songs and only reads your osu! folder.
- For every song it writes the timed part of the audio (44.1 kHz stereo OGG) plus its beats and downbeats,
  taken from the mapper's red lines.
- Labels are shifted +20 ms because osu! plays hits about 20 ms early.
- Left out:
  - the 30 benchmark and test maps, other mapsets of the same songs, and packs or marathons whose difficulty
    names, audio files or tags name a test song
  - speed-changed copies (`audio_1.2.mp3`)
  - duplicate songs
  - gimmick BPMs
  - maps with under 30 s of timing
- `skipped.csv` lists every map that was left out and why. `manifest.csv` describes every song that was kept.
- Output: `osu_beats.zip` (about 2–3 GB).

## 2. Train on Colab

1. Upload `osu_beats.zip` to Google Drive into a folder named `AutoTimer`. The path must be
   `MyDrive/AutoTimer/osu_beats.zip`.
2. Open https://colab.research.google.com → **File → Upload notebook** → `training/AutoTimer_finetune.ipynb`.
3. Choose **Runtime → Change runtime type → A100 GPU**. L4 also works but is 2–3× slower.
4. Choose **Runtime → Run all**. Allow Drive access when asked.
5. Wait about 2.5–3.5 hours on an A100. Keep the tab open. If Colab disconnects, run all again:
   - finished spectrograms are skipped
   - training resumes from its last checkpoint on Drive

What the notebook does:

| step | what |
|---|---|
| 4 | Separates the drums with Demucs, as the app does, and builds the signal the app feeds the tracker (80% drums where they play). It also makes spectrograms of that signal and of the plain mix, with ±20% tempo and ±2 semitone copies. |
| 5 | Checks every map against the original model: drops maps whose timing doesn't match the music, corrects small per-map offsets, and saves `label_check.csv` to Drive. |
| 6 | Fine-tunes from `final0` (learning rate 1e-4, 20 epochs) and keeps the epoch with the best validation score. |
| 7 | Saves `MyDrive/AutoTimer/autotimer_osu.onnx` (and the PyTorch `.ckpt`) and prints the original model and the fine-tuned model side by side on held-out songs. |

## 3. Use it

- Download `autotimer_osu.onnx` from Drive (step 7 exports it next to `autotimer_osu.ckpt`; AutoTimer runs
  without PyTorch, so it needs the `.onnx`. An older `.ckpt` converts with
  `python training/export_onnx.py beat_this autotimer_osu.ckpt` in an environment with torch and beat_this).
- In AutoTimer, go to **Beat model → Choose...** and pick the file. **Built-in** switches back.
- Command line: `--checkpoint path\to\autotimer_osu.onnx`.

Timings made with the new model are cached separately from the built-in model's timings.

Check that it really is better with the benchmark (the benchmark maps were never trained on):

```powershell
$env:AT_ARGS = "--checkpoint C:\path\to\autotimer_osu.onnx"
.venv\Scripts\python.exe tests\bench.py run "$env:LOCALAPPDATA\osu!\Songs" tests\bench_out\ft all
.venv\Scripts\python.exe tests\bench.py score "$env:LOCALAPPDATA\osu!\Songs" tests\bench_out\ft all
```

## Notes

- The dataset and the model are made from copyrighted songs. Keep them in your own Drive and don't commit
  or share them.
- Settings are at the top of the notebook: epochs, learning rate, augmentation, and the drop threshold.
- If the fine-tuned model is worse on the benchmark, try:
  - a lower learning rate (5e-5)
  - fewer epochs
  - a stricter `DROP_BELOW` (0.6)
- `make_notebook.py` builds the notebook. Edit the notebook's cells there, then run it.
