# AutoTimer

Automatic timing (red lines) for osu! and StepMania / ArrowVortex, for any song: live drummers,
blast beats, sudden tempo jumps, half-time breakdowns, silence breaks, drumless intros, and
click-tracked electronic music (which gets a single clean red line).

## Install (Windows)
No Python, FFmpeg or other software needed, and no admin rights. You need Windows 10 or 11, an internet
connection and about 1 GB of free disk space. A graphics card (NVIDIA, AMD or Intel, with DirectX 12) is
optional; it makes timing much faster. Without one, AutoTimer runs on the CPU.

1. Download **[AutoTimer-Setup.exe](https://github.com/AthenaCollab/auto-osu-bpm/releases/latest/download/AutoTimer-Setup.exe)**
   and run it. If Windows shows "Windows protected your PC", click *More info → Run anyway* (the installer
   isn't code-signed). If your browser asks, choose *Keep*.
2. Wait 3–10 minutes. It installs AutoTimer into `%LOCALAPPDATA%\Programs\AutoTimer` and downloads a private
   copy of Python, ONNX Runtime, the AI models and FFmpeg into that folder (about 500 MB). Then it creates an **AutoTimer**
   shortcut on your desktop.
3. Open **AutoTimer** from the desktop shortcut.

To update, run `AutoTimer-Setup.exe` again: settings and saved timings are kept. If the install stops (for
example, the internet drops), run it again; it continues. To uninstall, delete the
`%LOCALAPPDATA%\Programs\AutoTimer` folder and the desktop shortcut.

Without the installer: download `AutoTimer.zip` from the [latest release](https://github.com/AthenaCollab/auto-osu-bpm/releases/latest),
extract it to any folder and double-click `Install AutoTimer.bat` in it.

## Start
Open **AutoTimer** from the desktop shortcut (or double-click `AutoTime.bat`).

1. Drop songs onto the window (or click the drop box). Dropping a `.osu` picks the beatmap and its song.
2. Optional: choose the `.osu` and tick *Write red lines into it*. A backup goes to the output folder first and green lines are kept.
3. Press **Auto-time**. The first run on each song takes a few minutes (drum separation); reruns use the cache.
4. Press **Play click preview** and listen. Then **Copy [TimingPoints]**, **Write into .osu**, **New beatmap…**, or **Open in ArrowVortex**.

**Saved timings.** Every timed song is saved (by the audio file's contents + the settings that change timing).
Timing the same song again with the same settings reuses it in a few seconds and gives exactly the same red
lines. Offset, osu! sync and BPM fix are applied on top, so changing them never re-times. Tick
**Re-time (ignore saved timings)** at the bottom to time a song again (the new result replaces the saved one).
Saved timings live in `<output folder>\.timings\`; deleting that folder just means songs get timed again.

**New beatmap…** creates, with the current timing already in it, either a new beatmap folder in your osu!
Songs folder (audio and background copied in) or a new difficulty in the song's own beatmap folder. Artist,
title, creator, background, mode and HP/OD are filled in from the song's existing beatmap (or its tags /
folder name), and the dialog remembers your creator name, mode and HP/OD. Nothing is ever overwritten. In
osu!, press F5 in song select (or restart) to see it.

The *Red lines* tab lists every red line (yellow = a beat in it is further off than the drift limit).
The *Tempo graph* tab shows BPM over time. Yellow dashed marks on it are **spots to check**: short
off-tempo red lines, red lines with a beat past the drift limit, runs of 4+ beats with no drum hit
to confirm them (guessed), runs of 6+ beats where the beat-tracking AI itself was unsure (its confidence
under 0.65 — clear parts sit at 0.9–1.0), and an unclear start that was timed from the first clear
section's tempo. They are also listed, in osu! editor time, in the result and the *Log* tab.

## Settings
| setting | what it does |
|---|---|
| Tempo | Auto detect (one red line per section if the song is click-tracked, else drift splitting) / force live / force one BPM |
| Drift limit | max ms any beat may be off its red line. Lower = tighter sync, more red lines (6 ms is a good default) |
| Offset | shift everything if it's uniformly early/late |
| Meter | Auto: 4/4 unless the detected downbeats clearly show another meter; or force one |
| BPM fix | double / halve if the whole song came out at half or double speed; x1.5 / x0.75 if it counted a dotted or triplet pulse (2 of its beats = 3 real ones, or 4 = 3) |
| Octave-jump protection | folds short half-time / double-time sections back to the main tempo |
| Drum separation | Demucs drum stem — slower but much better on dense mixes |
| Half-speed beat tracking | (on by default) also tracks the beats on the song slowed to 0.5×, and keeps that result when it times the song with clearly fewer red lines. Helps fast metal; costs one extra tracking pass |
| Beat model | Built-in (Beat This! `final0`) or an `.onnx` you fine-tuned on your own osu! maps (see [training/README.md](training/README.md)) |

## How it works
FFmpeg decode (the song file is never changed) → Demucs drum stem →
adaptive blend (80% drums + 20% mix where drums make up a real share of the sound, 100% mix elsewhere;
judged relative to the mix, so soft drums in quiet parts still count) → Beat This! neural
beats + downbeats → silence gate (50 dB under the song's loud parts) → missed/extra-beat repair →
octave-jump protection → snap every beat to the attack of the nearest hit (~1 ms, drum stem first, then
full mix; the "is this a hit" test is relative to the surrounding ±2 s, so quiet parts snap like loud ones) →
tempo-guided second pass: where the AI drifted too far, predict the beat from the snapped beats around it
and snap there → repair once more → **beat-gap repair** (a run of off-tempo gaps that adds up to a whole
number of beats is re-spaced evenly; half-beat slips — a lone 1.5- or 0.5-beat gap and another one later —
have the stretch between them moved back half a beat; repaired beats re-snap within ±12 ms; without this,
each wrong gap becomes a one-beat red line at an absurd BPM) → split at silences (a stray beat or two
before/after a long silence is dropped) → per section: one rounded red line if one
steady tempo explains the section (beats are numbered by where they fall on the grid, so missed /
off-beat beats don't break it; the tempo must hold in every 32-beat stretch), otherwise **robust
segmentation**: each red line is the longest stretch one constant tempo explains for at least 70% of the
confirmed beats (the rest are treated as wrong hits and ignored; always within the drift limit), trimmed
to where the beats agree tightly so tempo changes aren't smeared. Only where no tempo holds for 16 beats
(rubato, accelerando) does it fall back to greedy drift segmentation (red lines of ≥4 beats, shorter where
4 would bridge a beat slip). **BPM fix (x2 / x0.5 / x1.5 / x0.75)** is applied to the finished red lines, never to the beats.

**Main BPM baseline:** the song's general BPM is measured first (the tempo the song spends most of its
time at; shown in the summary as "main … BPM"). Spikes are then removed: a short red line (or a run of up
to 3, each ≤ 8 beats) that is more than 8% off (6% for a lone 1–2 beat line) while the red lines right
before and after it agree with each other gets their tempo. Gradual changes (drift, ritardando) and long
sections (a real slow part) are never touched; at the song's edges the one neighbour must match the main BPM.
Then every red line more than 4% off the main BPM has to prove its tempo against the drum audio:
neighbouring off-tempo red lines (within 3 s) are tested together as one stretch, and a single grid at the
main BPM (tempo ±1.5%, start ±15 ms) is fitted over it. If that grid fits the drum hits at least as well,
the stretch becomes one red line at the main tempo. A real tempo change fits its own tempo better and stays.
Double-time sections therefore stay at the main tempo's level (beats still land on every other hit). Lines end on downbeats when close (`effects=8` when a red line isn't on a
barline); neighbouring red lines that one steady tempo explains are joined.

*Why robust (metal):* in blast beats, double-kick 16ths and flams, 15–40% of detected beats land on a
hit next to the beat. The old builder had to pass every beat within the drift limit, so it re-anchored on
those wrong hits again and again: hundreds of red lines, some at absurd BPMs (85 or 353 inside a constant
252 BPM song). `--strict-lines` brings that behaviour back.

**osu! sync (−20 ms):** measured on 60 human-timed maps from 8 mappers, osu! has hits about 20 ms earlier
than they sit in the decoded audio (median +19 ms, most maps +4…+28 ms). The osu! red lines are shifted by
−20 ms (`--osu-sync`); the click preview and the ArrowVortex `.sm` are not, since they don't go through osu!.
Mappers' own offsets still differ by ±10–40 ms from map to map — if a result feels uniformly early/late
to you in osu!, adjust **Offset**.

ArrowVortex: AutoTimer writes a `.sm` (`#OFFSET`, `#BPMS`, `#TIMESIGNATURES`, pointing at the song where it is) and
opens it in ArrowVortex (you point it at `ArrowVortex.exe` once; the button offers the download page
https://github.com/uvcat7/ArrowVortex/releases).

## Output folder
Song / beatmap folders keep only their audio, background and `.osu`. Everything AutoTimer makes goes to the
output folder (default `Documents\AutoTimer Output`, change it at the bottom of the window):
```
AutoTimer Output  123456 Artist - Title\        one folder per beatmap folder (or per song)
    audio.timing.txt            [TimingPoints] to paste into the .osu
    audio.sm                    ArrowVortex
    audio.preview.flac          song + clicks
    audio.timing.json           all beats / red lines
    backups\                    .osu copies made before "Write into .osu"
    old files\                  files earlier versions left in the song folder (moved here automatically)
  .cache\                       drum stems (safe to delete; re-made on the next run)
```
MP3s are timed as they are. If osu! plays an MP3 a constant few ms early/late, use the Offset setting
(or `--mp3-to-ogg` on the command line for an OGG copy in the output folder).

## Command line
```powershell
.\.venv\Scripts\python.exe auto_osu_bpm.py "song.mp3" --osu "map.osu" --drift 6 --out-root "D:\AutoTimer"
.\.venv\Scripts\python.exe auto_osu_bpm.py --help
```
Beat This! results are cached next to the drum stem, so a rerun of the same song skips both models.

## Known limits
- Sections with no clear hits (ambient intros, rubato solo instruments) can't be confirmed by a transient;
  their beats come straight from the model and may be wrong. The summary shows the % of beats confirmed
  by a hit — under ~70%, check the preview carefully and fix those parts by hand.
- A song start that the beat tracker missed is filled in backwards from the first steady beats. Where
  there is no hit to snap to, those beats are a guess (the radar flags them): check the first seconds.
- Meter detection is a majority vote of detected downbeats; force it in Settings if barlines look wrong.
- On fast songs AutoTimer often picks half the BPM a mapper would (e.g. 128 instead of 256). Beats still
  land on every other mapper beat; use **BPM fix → Double** if you want the faster count (it doubles the
  finished red lines exactly, so it never changes where the beats are).

## Setup on another PC
Run `Install AutoTimer.bat` (see Install). Option for `setup.ps1`: `-NoShortcut` skips the desktop shortcut.
Everything goes into `tools\` (FFmpeg, Python, the AI models in `tools\models`) and `.venv\`.

The AI models (Demucs, Beat This!) run on [ONNX Runtime](https://onnxruntime.ai) with DirectML: any DirectX 12
GPU, else the CPU; `--cpu` forces the CPU. Up to v1.3 they ran on PyTorch (an update install removes it, which
frees 2–4.5 GB). `training/export_onnx.py` makes the model files from the PyTorch originals and checks them
against PyTorch; `tests/test_ai_models.py` checks the code around them (needs torch, demucs and beat_this,
so it skips itself in a normal install).

## Tests
`tests/make_synthetic.py` (drifting live drums, sudden 196 BPM blast, ritardando, drumless intro) and
`tests/make_steady.py` (128 BPM click-tracked track with half-time breakdown and silence break),
`tests/make_quiet.py` (live drummer going loud → quiet −24 dB → very quiet −34 dB brushes → loud);
`tests/score.py` / `tests/score_sections.py` compare output with the true beats; `tests/gui_smoke.py` drives the app.
Current: drum sections ~2–3 ms mean; worst ≤7 ms except 5 beats of 10–18 ms in the drifting quiet track
(the robust builder smooths a little real drift there; `--strict-lines` gives ≤7 ms);
steady track → 2 red lines at exactly 128 BPM, 0 ms off; the synthetic drumless pad intro is still wrong (see limits).

**Half-speed tracking** (`--speed auto`, the default): Beat This! is trained on 55–215 BPM, so fast
metal gets counted at half speed and hops between on- and off-beat. AutoTimer also tracks the song slowed
to 0.5× (same pitch) and keeps that result when it needs < 85% of the red lines per minute and doesn't
lose > 12 points of drum-snapped beats. Your 8 hand-timed maps: 62.0% → **65.0%** of beats within 10 ms
(Lorna Shore Hellfire 49 → 55%, Cattle Kingdom 76 → 80%, Urn 62 → 68%, Azgaja 78 → 86%); the 14
other-mapper maps: 72.3% → **74.7%** offset-corrected (Kardashev 42 → 73%, S.F.A 72 → 89%, Native
Construct 80 → 62% is the one bad pick); synthetic tracks unchanged. `--speed normal|half` forces one.
`--metal-filter` (tracks on a cymbal-stripped drum stem) is an experiment: it helped only Lorna Shore.

**Unclear beginnings** (ambient / clean-guitar / drumless intros, fade-ins): the intro's beats are soft
and jitter by 20–40 ms, so the start used to get many short red lines wobbling a few BPM, or none.
Now (1) a run of red lines from the start that one tempo explains (90% of beats within 20 ms, up to the
first 90 s) becomes one red line, (2) if the start still has no solid line, the first solid section's
tempo is carried back over it when the intro's beats fit it, and (3) with half-speed tracking, the song
start is filled from normal-speed tracking where half-speed found nothing. First 20 s of the songs:
your maps 43% → **56%** of beats within 10 ms, other mappers' maps 51% → **66%**; whole songs unchanged
(65.0 → 64.8%, 74.7 → 75.2%). Intros at a *different* tempo with no hits at all (pad swells) are still
not fixable. `--no-intro-fix` turns (1)+(2) off.

**Empty song starts** (the first red line seconds after the music starts — Nile 7.3 s, Azgaja 12.8 s, Sun
Eater 3.6 s): where the tracker's beats start late, beats are filled in backwards from its first steady run
at that run's tempo, each snapped to a real hit in the full mix if there is one (guide v4's backward intro
extrapolation); intro beats sitting consistently on the off-beat now count as the same tempo. Every test
song now starts within 0.8 s of the mapper's first red line; whole-song accuracy unchanged (64.7% / 75.2%).
The radar flags filled-in beats (the tracker's confidence there is ~0). Also from guide v4: fixed random
seeds + deterministic GPU maths, Demucs without random time-shifts (`--shifts 0`: the same stem every run;
stems already cached are kept), `--cpu` for bit-for-bit identical runs, and `--track-pad` (silence in front
of the song for the tracker; the guide's 2 s is off by default — Native Construct +20 but Painkiller −9 and
Lorna Shore −11 points).

**Guide v5 + long songs (Dec 2026).** New test set: 8 long songs (7–12 min, mapped with live timing by other
mappers). They were much worse than short songs: 43.5% of beats within 10 ms vs 75%. Two causes:
(1) the tracker often counts a different beat than the mapper — 2:3 or 3:4 (a dotted / triplet pulse), which
BPM fix ×2 / ×0.5 can't change; (2) click-tracked songs with tempo steps came out as 100+ red lines following
the snap noise. New: a **step merge** (default) joins neighbouring red lines one steady tempo explains within
the snap noise, rounded to a nice BPM: 27% fewer red lines on your maps (77 → 59), your maps 64.7 → 65.4%,
other mappers' maps 75.2 → 74.4% (offset-corrected) / 78.3 → 79.0% (any BPM level), long songs 43.5 → 44.1%.
From the guide: **Demucs bypass** (default; when the drum stem is less spiky than the mix — chiptune, synth,
no drums — the mix is used: the drumless test track went from double BPM ~10 ms off to 1 ms; never triggers
on the 30 drummed test songs), a **2× speed pass**, **per-4-s window selection** between normal / half /
double-speed tracking by 60% tracker confidence + 40% physical 4-band transient score, the **zero-AI DSP
fallback** (librosa beat tracker where the AI is unsure), the **−30 dB blend** (`--blend abs`) and a radar
flag for tempo jumps > 18% (default). Window selection made the long songs better (43.5 → 49.4%) but the
14 other maps worse (75.2 → 68.1%; Nile 100 → 68% from the DSP fallback); tuned variants stayed at or
below the default → opt-in only: `--select window` (app: *Experimental* checkbox), `--no-dsp-fallback`.

**Real-song benchmark** (`tests/bench.py run|score <osu Songs folder> <out>`, extra engine options via `AT_ARGS`): 14 maps timed by other mappers
(pop, electronic, indie rock, tech-death, live-drummer metal). `tests/offset_survey.py` measures the osu! sync
on many steady maps; `tests/bench_scan.py` lists candidate maps. Results (Dec 2026):

| | first version | strict builder | robust builder (now) |
|---|---|---|---|
| mapper beats hit within 10 ms, same BPM level | 11% | 40% | 40% |
| … with each mapper's own global offset removed | 64% | 70% | **75%** |
| … the 8 metal maps only | | 57% | **61%** |
| steady 1-red-line maps we also time with 1 red line | 1 of 6 | 3 of 6 | 3 of 6 |

Metal maps, offset-corrected hit within 10 ms (strict → robust) and red lines (ours / mapper's):
Lorna Shore 55 → 58% (251 → 77 / 32), Cattle Decapitation 66 → 71% (123 → 44 / 8),
Archspire 85 → 90% (213 → 53 / 8), Painkiller 65 → 66% (511 → 119 / 498), Ne Obliviscaris 41 → 47%
(329 → 124 / 491), Kardashev 33 → 36% (391 → 124 / 93), Native Construct 80 → 83% (284 → 69 / 27),
Dream Theater 30 → 40% (632 → 201 / 18). Long Faces (indie rock) 55 → 76%.

Weakest: Kardashev, Dream Theater, Ne Obliviscaris (36–47%). The tracker counts these at half (or a third
of) the mapper's BPM and keeps switching between the on- and the off-beat; with **BPM fix → Double**,
Lorna Shore / Kardashev / Dream Theater reach ~79% / 46% / 42% at the mapper's level. Tried and dropped
(no gain): letting the fit accept half-beat positions, and re-snapping every grid beat in a narrow window.

## Credits and license
AutoTimer is MIT licensed (see `LICENSE`). It uses these projects, which are downloaded during setup and are not included in this repository:
- [Beat This!](https://github.com/CPJKU/beat_this) by CPJKU: beat and downbeat tracking.
- [Demucs](https://github.com/facebookresearch/demucs) by Meta: drum separation.
- [librosa](https://librosa.org), [ONNX Runtime](https://onnxruntime.ai) and [FFmpeg](https://ffmpeg.org);
  [PyTorch](https://pytorch.org) to export the models.
