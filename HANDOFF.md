# AutoTimer — handoff for a new developer

Everything about this project in one place: what it does, how to run it, how the code is laid out, why
each part works the way it does, how accuracy is measured, what was tried and dropped, and what is still
open. Written 2026-12-05. `README.md` is the end-user guide; this file is for whoever works on the code.

---

## 1. What it is

AutoTimer automatically times songs for **osu!** (red lines / `[TimingPoints]`) and **StepMania /
ArrowVortex** (`.sm` with `#OFFSET`, `#BPMS`, `#TIMESIGNATURES`). It is built for songs that ordinary BPM
detectors fail on: live drummers with tempo drift, sudden tempo changes, blast beats and double-kick
metal, half-time breakdowns, silence breaks, quiet passages, drumless intros. Click-tracked songs get a
single clean red line.

Two parts:

| file | what |
|---|---|
| `auto_osu_bpm.py` | the **engine** (CLI). Does all the audio analysis and writes every output file. |
| `AutoTimer.pyw` | the **desktop app** (Tkinter). Runs the engine as a subprocess, shows results, writes into `.osu`, creates beatmaps. |

The project owner maps **osu!mania 4K** (mostly tech-death / black metal), times with BPM fix = Double,
and judges results in the osu! editor. That is the main use case.

**Status:** working and in daily use. Latest engine timing version: `TIMING_VERSION = "2026-12-06a"`.
Weakest area: fast live-drummer metal where the beat tracker hops between on- and off-beat (see §9).

---

## 2. Quick start

Requirements: Windows and internet. **`Install AutoTimer.bat`** (runs `setup.ps1`) needs no Python or FFmpeg:
it downloads `uv` into `tools\uv\`, a uv-managed Python 3.11 into `tools\python\` (includes tkinter),
creates `.venv`, installs `requirements.txt` (ONNX Runtime with DirectML, no PyTorch; an update uninstalls
the torch / demucs / beat_this of v1.3 and older), FFmpeg (gyan.dev essentials) into `tools\ffmpeg\bin\`,
downloads the two ONNX models from the `models-v1` release into `tools\models\`, self-tests, deletes the uv
cache and makes the desktop shortcut (`-NoShortcut` skips it; `-Cpu` is accepted and ignored). Re-running it
repairs/continues. The venv points at `tools\python`, so moving the folder needs a re-run. Any DirectX 12
GPU (NVIDIA, AMD, Intel) speeds the models up; the CPU works but Demucs is slow (~70 s for a 3-min song).

```powershell
& ".\Install AutoTimer.bat"                              # or: powershell -ExecutionPolicy Bypass -File setup.ps1 [-NoShortcut]
.\.venv\Scripts\pythonw.exe AutoTimer.pyw               # the app (or double-click AutoTime.bat)
.\.venv\Scripts\python.exe auto_osu_bpm.py "song.mp3" --tempo-mult 2 --osu "map.osu"   # CLI
.\.venv\Scripts\python.exe auto_osu_bpm.py --help
```

- **Models on ONNX** (`ai_models.py`): `tools\models\htdemucs.onnx` (174 MB) and `beat_this-final0.onnx` (83 MB),
  made by `training\export_onnx.py` (needs torch + demucs + beat_this; checks the export against PyTorch). Only the
  networks are ONNX; STFT / iSTFT, Demucs' 7.8 s chunking with 25 % overlap, Beat This!'s 1500-frame chunks and
  peak picking are numpy ports, checked against the originals by `tests/test_ai_models.py` (skips without torch).
  The Beat This! file takes the linear spectrogram: mel filterbank + log1p(1000 x) are inside it.
- **DirectML**: `ep.dml.disable_graph_fusion = 1` is required. With DML's fused kernels htdemucs' output is noise
  (found by comparing every intermediate tensor; each operator alone is right). Same speed without fusion.
  A failed GPU session (e.g. VRAM taken by another run) falls back to the CPU.
- **Results vs PyTorch**: stems match PyTorch on the CPU to <=1 LSB; PyTorch CUDA differs from both by ~32 LSB.
  Beat This! beats are identical. Timings shift a little on every map (the pipeline reacts to tiny stem changes,
  as it did between CPU and CUDA PyTorch before); 15-map bench mean hit10 23.7 -> 23.9 %, hit20 40.2 -> 40.0 %,
  any-level 73.3 -> 71.3 %. Runs are deterministic (two fresh DirectML runs: identical stems and maps).
  TIMING_VERSION was not bumped: cached stems / beats / saved timings stay valid.
- With no ONNX model installed (or a `.ckpt` given) the engine falls back to the demucs / beat_this packages
  (PyTorch) if they are installed, else it says to re-run the installer / convert the .ckpt.
- The engine puts `tools\ffmpeg\bin` first on PATH at import (so Demucs sees it too). `ffmpeg_exe()` then
  uses PATH, then `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*` (fresh winget installs).
- The desktop shortcut "AutoTimer" points at `.venv\Scripts\pythonw.exe AutoTimer.pyw` (made by the installer
  with `WScript.Shell`).

---

## 3. Repository layout

```
auto-osu-bpm/
  auto_osu_bpm.py        engine (~1640 lines)
  AutoTimer.pyw          desktop app (~860 lines)
  AutoTime.bat           no args: opens the app; files dropped on it: CLI run in a console
  Install AutoTimer.bat  double-click installer (runs setup.ps1)
  installer\             AutoTimer-Setup.exe source: Install-AutoTimer.ps1 (downloads releases/latest/download/AutoTimer.zip
                         into %LOCALAPPDATA%\Programs\AutoTimer, runs setup.ps1), Setup.cs (C# wrapper), build.ps1
                         (csc + git archive -> installer\dist\; upload both files to each new release)
  ai_models.py           Demucs + Beat This! on ONNX Runtime / DirectML (numpy around the exported networks)
  setup.ps1              self-contained install: uv, Python 3.11, requirements, FFmpeg, ONNX models, shortcut
  tools\                 created by the installer (uv, python, ffmpeg, models); not in git
  docs\index.html        GitHub Pages download page
  requirements.txt       librosa, soundfile, scipy, numpy, soxr, onnxruntime-directml 1.24.4, tkinterdnd2, pillow
  settings.json          app settings (written by the app; per user)
  autotimer.log          app errors (pythonw has no console - see §6)
  README.md              end-user guide
  HANDOFF.md             this file
  backups_before_metal/  copy of engine + README before the "robust segmentation" change (kept for reference)
  tests/                 generators, scorers, benchmarks, GUI drivers (§7)
  training\              fine-tune Beat This! on osu! maps: export_osu_dataset.py (+ osudb.py) -> osu_beats.zip,
                         AutoTimer_finetune.ipynb (Colab; built by make_notebook.py), README.md = steps.
                         Result: a .ckpt + its .onnx (export_onnx.py, run by the notebook) for --checkpoint / the
                         app's Beat model picker (cache tag = name + file hash). The app runs .onnx; .ckpt needs torch
  tests/out/, tests/bench_out/   test outputs (scratch, safe to delete)
```

Everything the app produces for a song goes to the **output folder** (default
`%USERPROFILE%\Documents\AutoTimer Output`), never into the osu! song folder:

```
AutoTimer Output\
  <beatmap folder name or song name>\
    audio.timing.txt        [TimingPoints] block (osu! times, sync applied)
    audio.sm                ArrowVortex / StepMania (no osu! sync)
    audio.preview.flac      song + metronome clicks generated FROM the red lines (no osu! sync)
    audio.timing.json       everything (see §5.9)
    backups\                .osu copies made before writing into a map
    old files\              files older versions left inside song folders (moved here automatically)
  .cache\<stem>_<key>\      mix.wav, drums.wav (Demucs), beats_<name>_<ckpt>_v1.npz (Beat This cache; _v2 with --track-pad 2)
  .timings\<audiohash16>_<settingshash10>.json   saved timings (§5.8)
```

---

## 4. Pipeline (engine `main()`)

In order. Function names are in `auto_osu_bpm.py`.

1. **Output location** — `--out` (exact) / `--out-root` (+ subfolder from `song_out_name`) / default
   output root. `tidy_song_folder` moves files older versions left next to the song into `old files\`
   (only AutoTimer's own files; an `.ogg` an `.osu` still uses is left alone).
2. **Decode** — `prepare_audio`: FFmpeg → 44.1 kHz stereo `mix.wav` in the cache. MP3s are timed as
   they are (an optional `--mp3-to-ogg` copy goes to the output folder, never the song folder).
3. **Saved timing?** — `library_file` / `load_saved_timing`: same audio bytes + same timing settings +
   same `TIMING_VERSION` → reuse and jump to step 14 (§5.8). Otherwise:
4. **Drum stem** — `separate_drums` → `ai_models.separate_drums`: what `demucs.separate -n htdemucs --two-stems drums
   --shifts 0` does, on ONNX Runtime (GPU via DirectML, CPU fallback; `--cpu` forces CPU for everything), cached. **Demucs bypass** (guide v5, `demucs_smeared`):
   if the stem's transient sharpness (p99 / mean onset strength) < 0.75 × the mix's, Demucs smeared the
   attacks (chiptune / synth / no drums) → drums dropped, mix only (`--no-demucs-bypass` to keep them).
   Bench stems are 1.5–2.5× sharper than their mixes; `tests/make_chiptune.py` is the case it is for.
5. **Adaptive blend** — `adaptive_blend`: per 0.25 s, 80% drums + 20% mix where the drums make up a real
   share of the sound (judged relative to the mix, so quiet drums still count), 100% mix elsewhere.
   `--blend abs` = guide v5's absolute −30 dBFS floor (`abs_blend`, cache name `blendabs`).
6. **Beat tracking** — `CachedTracker` → Beat This! (`ai_models.BeatThis` = `Audio2Beats` with `dbn=False` so
   tempo can move freely, on ONNX Runtime) on the blend (`--track-on auto`). Beats + downbeats; cached per song (`beats_<name>_<ckpt>_v1.npz`).
   With `--speed auto` (default) it also tracks `half_speed(blend)` (resample to 22.05 kHz +
   `librosa.effects.time_stretch(rate=0.5)`, beat times × 0.5). `track_level` compares `rough_bpm` of
   both to get `level` (0.5/1/2 = how fast the half-speed count is vs normal). Steps 7–13 run on both
   candidates; half wins when its red lines/min < `HALF_LPM_RATIO` (0.85) × normal's and its snapped
   share drops by < `HALF_SNAP_DROP` (0.12). When half wins, `level` is recomputed from the two
   *finished* main BPMs (`track_level(song_bpm, half_bpm)`; the raw-beat estimate was wrong on
   Kardashev). `level` is saved with the timing; the BPM fix uses `tempo_mult / level`, so "Double"
   keeps meaning "double the normal-speed count". Before timing, `fill_from` fills the **song start**
   (before each tracking's first 8-beat run) from the other tracking (×2 → midpoints added, ×0.5 →
   every other beat): half-speed tracking often finds nothing in quiet intros. Only the start: filling
   mid-song gaps too gave messy breakdown lines (Lorna Shore 55 → 42%).
   `--select window` (guide v5, opt-in): also tracks `double_speed(blend)` (rate 2, beats × 2, cache
   `blend_double`), then `window_select` builds the normal-count and half-count candidates: per 4 s window
   (`--sel-window`) the tracking whose beats score best on 0.6 × tracker confidence (`--sel-w-ai`) +
   0.4 × `phys_score` (4-band `multiband_env` of the mix, ±25 ms, vs the window's p95) wins, the reference
   getting `--sel-bonus` (0.02). Every candidate is first brought to the reference's count (`to_level`:
   midpoints / every other beat) so switching never changes the BPM level. Where the best confidence <
   0.45 (`--dsp-conf`) and there is sound, `librosa.beat.beat_track` on the 4-band envelope may take over
   (`--no-dsp-fallback`). The speed choice then runs on the two merged candidates as usual.
   The tracker also returns its frame-wise beat probability (sigmoid of the beat logits, 50 fps), cached
   as `p` in the same npz; `CachedTracker.confidence` gets it for the chosen tracking (one extra model
   pass for caches made before this) and it is saved with the timing (`conf`, `conf_dt`) for the radar.
7. **Silence gate** — `silence_gate`: drop beats where the mix is 50 dB under the song's loud parts.
   (After clean + octave fix, `backfill_intro` — guide v4: if the audio starts > 1.2 beats before the
   first 8-beat run, beats are walked back at that run's tempo to the audio start, each snapped to the
   strongest mix onset within ±30 ms if ≥ 0.25 × mean onset, stray beats before the run replaced.)
8. **Clean** — `clean_beats`: drop doubled beats, fill 2–4× gaps, respace misplaced pairs.
9. **Octave fix** — `octave_fix`: runs at ~2/3/4× or 0.5× the main tempo are folded back.
10. **Snap** — `Snapper` + `snap_beats`: each beat moves to the attack of the nearest drum hit (drum
    stem first, then mix). Attack = first point where 0.5 ms energy reaches −12 dB of the hit's peak
    (`refine_attack`; a level threshold, because Demucs leaves faint pre-echo that fools slope detectors).
    The "is it a hit" test is relative to the surrounding ±2 s, so quiet parts snap like loud ones.
    Window ±45 ms, capped at 22% of a beat. Second pass: where the tracker drifted too far, predict from
    two snapped neighbours and snap there (walks through quiet passages).
11. **Repair** — `clean_beats` again, then `repair_beats` (§5.4).
12. **Red lines** — `build_segments` per island (`split_islands` cuts at long gaps; islands < 4 beats are
    dropped): `steady_segment` (one line for click-tracked sections) → else `robust_segments` (§5.3) →
    `merge_steady` joins neighbours one tempo explains. After the speed choice (it counts lines/min;
    joining earlier flipped Kardashev), the **step merge** (`--steps`, default; `STEPS_TOL` 0.8):
    `merge_steady(strict=False, max_out=0.3, nice=True, check_tol=0.8 × drift)` joins neighbours one tempo
    explains for 70% of the beats with a 9-beat running error ≤ 1.5 × 0.8 × drift, rounded to the roundest
    BPM (1 / 0.5 / 0.25 / 0.05 / 0.01) that fits as well. For click-tracked songs with tempo steps.
13. **Main-BPM baseline** — `main_bpm`, `baseline_clamp`, `tempo_check` (§5.5); then the **intro fix**
    (off with `--no-intro-fix`): `intro_steady` joins the red lines from the start that one tempo explains
    (`steady_fit`, window ending at a red line within 90 s, longest first, ≥ 90% of beats within 20 ms, must
    join the next line within 12 ms) into one; `intro_fix` carries the first solid line (≥ 16 beats, ≥ 70%
    snapped) back over the lines / empty start before it when ≥ 80% of the intro beats sit on its grid
    (12–15 ms snapped, 30 ms not) or there are < 4 of them (whole bars: the solid line itself moves back,
    beat length unchanged). `split_islands` now also cuts at any gap > 2 s and > 4 typical beats (stray
    beats before the music made 3–5 BPM lines in Urn). Then `save_timing`.
14. **BPM fix** — `--tempo-mult 2|0.5` divides/multiplies `beat_len` of the finished red lines (§5.6).
15. **Spots to check** — `check_spots`: short off-tempo lines, lines whose worst beat > drift, ≥4
    unconfirmed beats in a row, ≥6 beats in a row under tracker confidence `CONF_LOW` (0.65; Beat This!
    only reports beats above 0.5, clear parts are 0.9–1.0 — the guide's 0.45 would never fire; beats the
    engine inserted itself show ~0.0–0.1), and an unclear start timed from the first clear section;
    merged within 2 s, in osu! time; JSON `check_spots`, drawn on the graph.
16. **Outputs** — `osu_lines` (osu! sync + offset applied here), `.timing.txt`, `write_sm`,
    `write_preview`, optional `write_into_osu` (`--osu` in place with backup / `--into` copy), JSON.

The engine prints `@@progress <pct> <msg>` and finally `@@result <json path>`; the app parses those.

---

## 5. Design decisions and why (with the evidence)

### 5.1 osu! sync = −20 ms (`--osu-sync`)
Measured, not guessed. `tests/offset_survey.py` over **60 single-red-line maps by 8 mappers**: drum hits in
our FFmpeg-decoded audio sit a median **+19 ms** after the mapper's beat (IQR +4…+28). The project owner's
own **34 hand-timed maps** (`tests/offset_mine.py`): median **+23 ms** (IQR +18…+30). It is *not* the MP3
LAME delay (files with and without the gapless tag show the same offset). Applied only to osu! output;
`.sm` and preview stay in the audio timeline. Individual mappers still differ ±10–40 ms → the Offset setting.

### 5.2 Steady (click-tracked) detection — `steady_fit`
Beats are numbered by **where they fall on the grid**, not their list index, so a missed / doubled /
off-beat beat does not break the fit. The fit grows outward from several seeds (16 beats, doubling) so a
tiny tempo error doesn't accumulate; the seed most beats agree with wins. Accept if: in every 32-beat
stretch the beat spacing (from pairs, ignoring off-beat beats) matches the line within 2× drift over the
stretch; and the agreeing beats' running-median error stays within 1.5× drift (1.0× in `strict` mode,
used for merges). Result: pop / electronic / click-tracked metal maps that mappers time with 1 red line
now also get 1 (TUYU, Misato, Nile "Permitting": 100% within 10 ms).

### 5.3 Robust segmentation — `robust_segments` (default; `--strict-lines` = old greedy builder)
In blast beats / double-kick 16ths / flams, 15–40% of detected beats sit on a hit next to the beat. The old
greedy builder (`segment_beats`) had to pass every beat within the drift limit, re-anchored on those wrong
hits, and produced hundreds of red lines with absurd BPMs. Robust: each red line is the longest stretch one
constant tempo explains for ≥70% of confirmed beats (within the drift limit — a 2× "loose" pass was
removed because it let grid points drift 11–18 ms on clean tracks), trimmed to where beats agree tightly.
Fallback to strict greedy only where no tempo holds for 16 beats; those fallback lines are forced to ≥4
beats unless that would bridge a beat slip (it once produced a 164 ms error).

### 5.4 Beat-gap repair — `repair_beats`
The single biggest source of odd-BPM red lines. Two repairs, each run until it finds nothing more:
1. a run of off-tempo gaps (>8% off the local median) whose total is a whole number of beats
   (0.9+1.1, 1.5+0.5, four 1.5-beat gaps = 6 beats…) is re-spaced evenly; may widen by up to 2 normal
   gaps on each side to make it add up (a single gap → 1 beat is skipped: it changes nothing — that no-op
   once ate all the iterations);
2. half-beat slips: a lone ~1.5 or ~0.5 gap and another within 96 beats → the stretch between them is on
   the off-beat and is shifted back half a beat.
Repaired beats re-snap within ±12 ms. Nile: odd one-beat lines 55 → 2.

### 5.5 Main-BPM baseline — `main_bpm`, `baseline_clamp`, `tempo_check`
Asked for by the owner: "find the song's general BPM first and use it as a baseline".
- `main_bpm`: time-weighted mode of local tempo between confirmed beats, refined as the weighted median
  within 4%.
- `baseline_clamp`: a short red line (or run of ≤3, each ≤8 beats) >8% off (6% for a lone 1–2 beat line)
  while the lines right before and after agree with each other → gets their tempo. Gradual changes never
  look like this, so drift / ritardando survive. (A first version pulled short lines to *long lines
  within 60 s* and wrecked drifting sections by up to 147 ms — replaced by this neighbour rule.)
- `tempo_check`: every red line >4% off the main BPM must prove itself against the **drum audio**.
  Neighbouring off-tempo lines (<3 s apart) are tested as one stretch: score = mean drum-onset strength
  at the grid beats (±8 ms) for the existing lines vs. a single main-BPM grid fitted over the stretch
  (tempo ±1.5%, start ±15 ms). Main grid ≥ existing (`keep_ratio=1.0`) → the stretch becomes one line at
  the main tempo. Real tempo changes fit their own tempo better and stay (Nile's slow part 215–232 kept;
  synthetic sudden jump and ritardando kept). Fixed the reported case: Mayhem 4:12–4:20 timed at
  265–270 where the song is 250 → now one line at 250.6.
- Side effect: double-time sections stay at the main tempo's level (every other hit).

### 5.6 BPM fix (x2 / x0.5) is applied to the finished red lines
It used to insert guessed half-way beats *before* snapping; in dense metal each grabbed a nearby kick and
the Nile song came out 152–454 BPM. Now `beat_len /= mult` after everything — it cannot move a beat.

### 5.7 Quiet passages
Problems found with `tests/make_quiet.py` (−24 dB and −34 dB sections): fixed −45 dB silence gate deleted
real beats → now relative to the song's loud parts; quiet drums were treated as "no drums" → blend judges
the drum share of the mix; snap prominence was judged against the loud parts → local ±2 s reference;
tracker drifted 50–80 ms there → tempo-guided second snap pass. Very quiet section: 47 ms mean → ~2 ms.

### 5.8 Saved timings (consistency)
Key = SHA-1 of the audio bytes + hash of the settings that change timing (`TIMING_SETTINGS`) +
`TIMING_VERSION`. Offset, osu! sync, BPM fix, sampleset/volume are applied on top, so changing them never
re-times. Reuse: identical red lines, ~4 s instead of ~40 s. `--retime` / app checkbox forces a new
timing (which replaces the saved one). Still useful although runs are now seeded (`make_deterministic`) and Demucs runs with `--shifts 0`:
GPU inference can still differ in the last bits (`--cpu` gives bit-identical runs). **Rule for developers: bump `TIMING_VERSION` whenever you change anything that
affects timing**, or users silently keep old results. The Beat This! cache file suffix (`CachedTracker.ver`: `_v1` = no pad, `_v2` = 2 s pad) likewise
for the tracker input signal.

### 5.9 `audio.timing.json` fields
`audio, source, duration_s, drift_ms, offset_ms, osu_sync_ms, mode, sections, out_dir, files,
osu_written, timing_points` (final osu! lines), `main_bpm` (after BPM fix), `reused_saved_timing,
saved_timing, raw_beats_s, beats_s, downbeat, snapped, segments` (`start_beat, n, time_ms, beat_len,
meter, on_downbeat, max_err_ms, bpm`). The JSON segments are **after** BPM fix but in the **audio**
timeline (no osu! sync, no offset); `timing_points` has both applied. Saved timings (`.timings\`) store
segments **before** BPM fix.

### 5.10 New beatmaps — `guess_metadata`, `create_beatmap`
Creates a new beatmap folder in the osu! Songs folder (audio + background copied in) or a new difficulty
in the song's existing folder. Metadata from a sibling `.osu`, else ffprobe tags, else the beatmap folder
name ("123456 Artist - Title"). Writes osu file format v14, BeatmapID 0 / SetID −1, empty HitObjects.
Never overwrites (folders and difficulty names get a number). Defaults follow the owner's maps:
mania 4K, HP 8, OD 8.

---

## 6. The app (`AutoTimer.pyw`)

- Runs the engine as a subprocess per song (`CREATE_NO_WINDOW`), reads stdout byte-wise, splits on
  `\r`/`\n` (Demucs/tqdm progress), parses `@@progress` / `@@result`. Settings are read on the UI thread
  before the worker thread starts (reading Tk variables from the worker crashed).
- Sections: Songs (drop box + list), Beatmap (optional `.osu`, "write red lines into it"), Settings
  (tempo mode, drift, offset, meter, BPM fix, octave fix, Demucs, preview), right side: progress +
  Auto-time/Stop, tabs Red lines / Tempo graph / Log, action buttons (Copy, Play preview, Write into
  .osu, **New beatmap…**, Open in ArrowVortex, Open folder), output-folder bar with **Re-time** checkbox.
- `settings.json` keys: `mode, drift, offset, meter, mult, octave, demucs, preview, out_root, last_dir,
  arrowvortex, creator, last_version, map_mode, map_hp, map_od, songs_dir`.
- Errors: under `pythonw` there is no console, so `main()` redirects stderr to `autotimer.log`, installs
  `report_callback_exception` (shows a dialog + logs) and catches startup failures.
- **Gotcha fixed:** double-clicking a file in the file dialog leaked the second click onto the drop box
  underneath and reopened the dialog forever (also blocked drag-and-drop). The box now opens the dialog
  only on press+release on itself, ignores clicks for 0.5 s after a dialog closes, and dialogs go through
  `_ask` (one at a time).
- Drag-and-drop uses `tkinterdnd2`; if it fails to load the app still starts without it.

---

## 7. Tests and benchmarks (`tests/`)

| script | what |
|---|---|
| `make_synthetic.py` | drifting live drums, sudden 140→196 BPM blast under a noise wall, ritardando, drumless pad intro; writes truth JSON |
| `make_steady.py` | 128 BPM click track with half-time breakdown and a silence break |
| `make_quiet.py` | live drummer loud → −24 dB → −34 dB brushes → loud |
| `make_dense.py` | Nile-style dense double bass / blast (the tracker itself is ambiguous here; not used for tuning) |
| `score.py`, `score_sections.py` | red-line grid vs truth (overall / per section). Run the engine with `--osu-sync 0 --retime` for these |
| `bench_scan.py` | list candidate maps in an osu! Songs folder |
| `bench.py run|score <Songs> <out> [ids|long|all]` | 14 maps by other mappers (`long`: 8 more, 7–12 min, live-timed; `all`: 22); metrics: hit5/10/20, same-BPM-level, offset-corrected hit10 (`oc10`), **any-level** (`al10`: per 30 s window our BPM may be p/q of the mapper's — 2/3, 3/4…; only every q-th mapper beat must have one of ours), red-line counts. `AT_ARGS` = extra engine args, `AT_ENGINE` = another engine file, `AT_CACHE` = share another run's drum stems / tracker caches (`--cache-root`) |
| `make_chiptune.py` | drumless square-wave track 150 → 165 BPM with a pause (the Demucs-bypass case) |
| `mine_bench.py <Songs> <out> name=engine.py[::args] ...` | compares engine versions against the owner's 8 hand-timed maps (hard-coded IDs — needs that osu! library) |
| `offset_survey.py`, `offset_mine.py` | measure where mappers / the owner place beats vs. hits (the osu! sync evidence) |
| `onset_calib.py`, `bench_beats.py` | hit-start estimator comparison; per-beat analysis vs mapper beats |
| `gui_smoke.py`, `gui_newmap_test.py` | drive the real app (time a song, screenshot, New beatmap into a temp Songs folder, saved-timing reuse) |

The benchmarks read the osu! Songs folder **read-only**. They need the same maps to reproduce; the
synthetic tests are self-contained.

**Latest numbers** (TIMING_VERSION 2026-12-06a, step merge + Demucs bypass): owner 65.4% hit10 (59 red lines/map, was 77); 14 maps oc10 74.4% / any-level 79.0%; long songs oc10 44.1% / any-level 53.0%; synthetic unchanged (drifting track 8 beats > 10 ms, steady 0.5 ms, quiet ≤ 10 ms). Results: `tests/bench_out/all_final6.txt`, `mine_v6_t08.txt`.

Earlier (TIMING_VERSION 2026-12-05n, + backward fill / guide v4): owner 64.7% hit10, other
mappers 75.2% oc10, synthetic unchanged; every test song's first red line is within 0.8 s of the mapper's
(were 7.3 / 12.8 / 3.6 s late on Nile / Azgaja / Sun Eater). First-20-s accuracy 53.3% / 68.1%. The speed
choice (`--speed auto`) counts lines/min and snaps only after both trackings' first 8-beat run
(`first_run_start`), so the filled-in start can't tip it (it flipped Azgaja 86 → 77%).

Earlier (TIMING_VERSION 2026-12-05l, intro fix + radar):
- Intro accuracy (scratch `intro.py`: mapper beats in the first 20 s, offset-corrected, missing grid = miss):
  owner 43.3 → **55.9%**, other mappers 50.5 → **65.7%**. Whole songs: owner hit10 64.8% (was 65.0;
  Urn 68.1 → 67.1), other mappers oc10 **75.2%** (was 74.7; S.F.A 88.7 → 100, Cattle Disposal 50.5 → 68.1,
  Kardashev 73.0 → 51.1 — that one is the bench's BPM fix ×1 halving the half-speed lines after the
  level fix; at the owner's ×2 nothing is halved). Synthetic unchanged (steady 0.3 ms max 0.5 ms).

Earlier (TIMING_VERSION 2026-12-05h, `--speed auto`):
- Owner's 8 maps (`mine_bench.py ... --tempo-mult 2`): **65.0%** hit10 (normal-only 62.0%, always-half
  63.8%, best-of-both oracle 65.1%). Ephemeral stays ~5% (constant offset, 85% within 20 ms).
- Other mappers' 14 maps: offset-corrected hit10 **74.7%** (normal 72.3%, always-half 71.1%, oracle 76.3%).
  Same-level absolute hit10 dropped 40.6 → 37.8% (Kardashev/Cattle now at a different level/offset).
- Synthetic: identical to normal (auto picks normal on all three).

Earlier (TIMING_VERSION 2026-12-05f):
- Synthetic: every drum section ~2–3 ms mean, worst ≤10 ms; steady track 2–3 red lines, 0 ms off;
  drumless synthetic pad intro still wrong.
- Owner's 8 hand-timed maps: **53.5%** of beats within 10 ms (same BPM level), 67% within 20 ms
  (was 3.9% before the osu! sync + steady + robust work).
- Other mappers' 13 maps: absolute hit10 11% → ~40%; offset-corrected 64% → ~75%.
- Owner's songs: Mayhem – Watcher 236–258 BPM, main 249.9 (was 5–288); Nile – Cast down the Heretic
  215–276, main 255.6, slow part 215–232 kept (was 152–454).

---

## 8. Tried and dropped (don't redo blindly)

| idea | why dropped |
|---|---|
| Log-slope attack detector | locked onto Demucs pre-echo, ~8 ms early → −12 dB level threshold instead |
| Fixed −45 dB silence gate / global snap thresholds | deleted / skipped quiet-passage beats → relative thresholds |
| "Trend" drift criterion (5-beat median, single beats up to 2.5× drift) in the greedy builder | grid points 10–17 ms off on clean tracks → strict per-beat max kept for greedy |
| Smoothing tracker beats + offset-curve gating, 12-beat RANSAC "line snap", "choose steadier series" | each helped one dense song but cost clean tracks up to 25–30 ms; reverted. Backup of that state: none in repo (was a scratch file) |
| 2× "loose" pass in robust segmentation | 11–18 ms grid errors on clean tracks for −0.8% on the owner's maps |
| Doubling beats before snapping (old BPM fix) | wrecked dense songs (152–454 BPM) |
| `baseline_clamp` to long lines within 60 s | destroyed drift / ritardando sections → neighbour rule |
| Letting fits accept half-beat positions; re-snapping every grid beat in a narrow window | no gain (from the overnight robust-segmentation session) |
| Always half-speed tracking | owner maps +1.8 but other maps −1.2 and synthetic drifting track 8 → 36 beats >10 ms off (a 22.75 BPM line) → per-song `--speed auto` |
| Picking normal vs half by `grid_fit` (onset strength at grid beats) | wrong on 4 of 8 owner maps |
| `--metal-filter` (HPSS + 40–350 Hz + 2–4 kHz, cymbals stripped) as default | only Lorna Hellfire improved (49 → 62%); mean 62.0 → 60.4% → kept as opt-in flag |
| Filling every gap > 2 s of one tracking from the other | Lorna Shore 55 → 42% (messy breakdown lines), flipped speed picks → start only |
| Intro carry-back from the first solid line alone | that line is 40–70 s in on live metal; live drift breaks the extrapolation → `intro_steady` first |
| Guide v5 per-window selection (`--select window`) as default | long songs 43.5 → 49.4% oc10, but 14 maps 75.2 → 68.1% (Nile 100 → 68% from the DSP fallback, Archspire 89 → 77, Forget Not 50 → 30); variants (no DSP, reference bonus 0.1 / 0.25) on 8 songs: oc10 59.8–60.7 vs 60.6 default, any-level 63.6–67.7 vs 68.9 → opt-in |
| Step merge with `check_tol` = drift (1.0) | merged the drifting synthetic section (8 → 13 beats > 10 ms) and cost Native Construct 62 → 51% → 0.8 |
| Step merge inside `build_segments` (before the speed choice) | changed lines/min → flipped the half/normal pick: Kardashev 51 → 31% → runs after the choice |
| Guide v4's 2 s silence before Beat This! (`--track-pad 2`) as default | Native Construct 62 → 82% but Painkiller 69 → 60%, Lorna Shore 55 → 44%, Archspire 89 → 85%; owner mean 63.3 vs 63.7 without → off by default (cache `_v1` = no pad, `_v2` = 2 s) |
| Guide v4's −30 dB absolute drum threshold for the blend | not applied: the relative drum share was the fix for quiet passages (history 3) |
| `intro_steady` looser (80% within 30 ms) | huge intro wins (Lorna 49 → 99%, Long Faces 69 → 88% whole song) but Painkiller (live drift) and Cattle Disposal lost up to 17 points → 90% within 20 ms |

---

## 9. Known limits / open work

- **Fast live metal** (Dream Theater 39%, Ne Obliviscaris Forget Not 50%, Cattle Disposal 50% offset-corrected
  within 10 ms; Kardashev fixed by half-speed tracking 42 → 73%): the tracker counts at half / a third of the
  mapper's BPM and hops between on- and off-beat. `--speed auto` picks wrong on Native Construct (80 → 62%);
  the rule was tuned on these 25 songs, so it may overfit. Phase
  (on- vs off-beat) for a *lone* half-beat slip with no partner within 96 beats is not resolved.
- **Drumless sections** (ambient intros, rubato solo instruments): no transient to confirm beats. Same-tempo intros
  are now handled by the intro fix; intros at a different tempo with no hits (synthetic pad intro), rubato
  intros (Kardashev, Ne Obliviscaris Forget Not) and Sun Eater / Moonrise intros (about 12% / 35% in the first 20 s) are not.
- **Filled-in song starts** (backward fill, guide v4) are a guess where there is no hit to snap to: the start is
  no longer empty, but e.g. Azgaja's first 20 s are only ~24% right. First-20-s accuracy on the owner maps
  went 55.9% (05l) -> 53.3% (05n); the per-song breakdown of that drop was not kept, so the cause is unknown.
- **Long songs** (`bench.py ... long`): 44% oc10 / 53% any-level vs ~75% on the 14 shorter maps. Per 30 s
  window only 44% of mapper beats sit in windows where we count at the mapper's level; 11% are 2:3 and 7% 3:4
  (Tapestry: mapper 231 vs our 154; Craving: 148 vs 111) — a dotted / triplet pulse, not fixable with BPM fix
  ×2 / ×0.5. Some mapper grids are themselves off the drums locally (Savage Seraphim 180–300 s: the mapper's
  162 BPM line needs +75 ms to land on the drum onsets, ours 0–12 ms), so these maps under-rate us.
- **Meter** is a majority vote of detected downbeats; often wrong on odd meters (cosmetic: barlines).
- Mapper-specific global offsets (±10–40 ms) can't be predicted → Offset setting.
- Double-time sections are kept at the main tempo's level by design (§5.5).
- Ideas not done: osu!mania scroll-speed normalisation (the owner adds green lines that keep SV×BPM ≈ 300
  in their maps — could be generated automatically); resolving lone half-beat slips using downbeat /
  onset-strength phase evidence; a per-song "known BPM" input from the user.

---

## 10. Working on it — practical notes

- Run the engine directly while developing; always pass `--retime` (otherwise saved timings are reused)
  and `--no-preview` for speed. Use `--out` to a scratch folder for tests so you don't touch the real
  output folder.
- Before keeping a change: run the three synthetic tracks (`--osu-sync 0 --retime`) with
  `score_sections.py`, and if you have the maps, `mine_bench.py` / `bench.py`. Several "obvious"
  improvements made one song better and others worse (§8).
- Bump `TIMING_VERSION` after any timing change.
- The engine is one file on purpose (the app imports it for `write_into_osu`, `guess_metadata`,
  `create_beatmap`); keep those function signatures stable or update `AutoTimer.pyw`.
- Windows specifics: paths with `!` and spaces (osu! Songs) are common; use `pathlib` everywhere; under
  `pythonw` `print` goes nowhere (use the log).

---

## 11. History (what was asked → what was done)

1. Build an auto BPM timer for complex songs (from a guide .md + ArrowVortex link) → engine + `.sm` export.
2. "Make it a software" (second guide: adaptive blend, silence gate, steady detection, octave fix, `.osu`
   injection) → desktop app, desktop shortcut, ArrowVortex hand-off.
3. Quiet parts inaccurate → relative gates / blend / snap thresholds, tempo-guided snap pass.
4. Keep song folders clean → output folder, `tidy_song_folder`, backups in output folder, MP3 kept.
5. Couldn't open/drag files → dialog click-leak fix, error log.
6. Dense double bass (Nile, 506 red lines) → long experiment, **reverted on request** to the
   pre-experiment version.
7. "As accurate as possible, generally, not per song" → real-map benchmark, osu! sync −20 ms,
   index-free steady fit, red-line merging.
8. (Overnight session) robust segmentation, Beat This cache, benchmark tooling.
9. "20× more inaccurate" → cause was BPM fix Double doubling beats before snapping; fixed; fallback-bridge
   fix; loose 2× pass removed.
10. Save timings + create `.osu`/folder in the app + abnormal BPM spikes → saved timings, New beatmap
    dialog, `repair_beats`.
11. "Use the general BPM as a baseline" → `main_bpm` + `baseline_clamp`.
12. "A 250 part timed at 265–270 for 6 s" → `tempo_check` (drum-verified, stretches tested as a whole).
13. "Still insanely inaccurate" + timer guide (half-speed tracking, cymbal filter, uncertainty radar) →
    `--speed auto` (default), `--metal-filter` (opt-in), `check_spots` radar. Backups of the previous
    state in `backups_before_halfspeed/`.
14. "Doesn't time songs with a little unclear beginning" (+ guide v3) → start-only gap fill between
    trackings, island cut at long gaps, `intro_steady` + `intro_fix`, confidence radar (guide's
    Audio2Frames idea, threshold re-tuned). Backup before: `backups_before_halfspeed/auto_osu_bpm_autospeed.py`.
15. "The first 7 seconds of some songs are empty" + guide v4 → `backfill_intro`, off-beat-tolerant
    `intro_fix`, speed choice ignores the filled start, determinism (`make_deterministic`, Demucs
    `--shifts 0`), `--cpu`, `--track-pad` (default 0). Backup before: `backups_before_halfspeed/auto_osu_bpm_intro.py`.
16. "Still inaccurate, master the timings including long songs" + guide v5 → long-song benchmark set and
    any-level metric, Demucs bypass, 2× pass + per-window selection + DSP fallback + `--blend abs` (opt-in:
    worse on average), tempo-jump radar flag, step merge (default), `--cache-root`, one-click installer
    earlier the same day. Backup before: git commit 46c9da8. TIMING_VERSION 2026-12-06a.
17. "Train it on Google Colab Pro, prepare the data" → `training/`: osu! library exporter (labels from red lines
    +20 ms, test maps excluded), Colab notebook (Demucs blend like the app, label check, fine-tune from final0),
    `--checkpoint <file>.ckpt` + Beat model picker. Dry-run tested locally on 4 songs.
    First Colab fine-tune (`autotimer_finetuned.ckpt`, 1,418 maps, best epoch) on the 22-map bench, offset-corrected
    hit10: short 74.4 → 80.1%, long 44.0 → 48.8%, all 63.4 → 68.7% (simple 1-line songs slightly worse: Nile −11).
    Used locally only (`models/`, git-ignored, app setting); public builds stay on final0 (trained on copyrighted songs).
