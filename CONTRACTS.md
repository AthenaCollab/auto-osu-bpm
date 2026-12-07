# Engine contracts

What `auto_osu_bpm.py` promises to the app (`AutoTimer.pyw`), the benchmarks (`tests/bench.py`) and users.
A rewrite of the engine (e.g. in Rust) must keep all of this. `tests/test_golden.py` checks the timing itself.

## Command line

    python auto_osu_bpm.py <audio> [options]

- Every option is listed by `--help`. Hidden ones are still used: `--cache-root` (benchmarks), `--sel-window`,
  `--sel-w-ai`, `--dsp-conf`, `--sel-bonus`, `--steps-tol`, `--steps-out` (tuning).
- `--keep-mp3` and `--click-track` do nothing but must still be accepted (old scripts pass them).
- `--steps` / `--no-steps` is a paired on/off flag.
- Callers: the app builds the arguments in `AutoTimer._args`; `AutoTime.bat` passes the user's own (`%*`);
  `tests/bench.py` adds `AT_ARGS`.

## Exit code

- `0`: success; the `@@result` line was printed.
- `1`: failure. Known problems print one line on stderr and exit (file not found, FFmpeg missing, model file
  missing, too few beats, no red lines). Anything else is a Python traceback.
- The app only checks "exit code 0 and an `@@result` line"; it shows everything else in its Log tab.

## Standard output (UTF-8; the app sets `PYTHONIOENCODING=utf-8`)

- `@@progress <0-100> <step text>`: progress for the app and the benchmark runner.
- `@@result <absolute path of the .timing.json>`: the last line of a successful run.
- Every other line is free-form log text. The app splits lines on `\r` or `\n`.

## Files (in `--out`, default `Documents\AutoTimer Output\<song or beatmap folder>`)

| File | Format |
|---|---|
| `<song>.timing.txt` | `[TimingPoints]`, then one red line per row: `time_ms,beat_len,meter,sampleset,0,volume,1,effects` (beat_len printed with 12 significant digits; effects `8` = red line not on a downbeat) |
| `<song>.sm` | `#TITLE`, `#MUSIC` (path relative to the .sm, `/` separators), `#OFFSET` (seconds, 6 decimals), `#BPMS`, `#STOPS`, `#TIMESIGNATURES` |
| `<song>.timing.json` | read by the app and the benchmarks; fields below |
| `<song>.preview.flac` | the song plus metronome clicks from the red lines (44.1 kHz) |
| `<map>.autotimed.osu` (`--into`), or the `.osu` itself (`--osu`) | red lines replaced, green lines kept; `--osu` first copies the original to `backups/<name>.<YYYYmmdd-HHMMSS>.bak` |

Text files are written as UTF-8 without BOM, with Windows line endings (CRLF) on Windows. `.osu` files are read
as UTF-8 with an optional BOM.

`.timing.json` fields others read: `audio`, `source`, `duration_s`, `drift_ms`, `offset_ms`, `osu_sync_ms`,
`out_dir`, `files.timing`, `files.sm`, `osu_written`, `timing_points`, `main_bpm`, `sections`,
`reused_saved_timing`, `check_spots[].time_ms` / `.reason`, `beats_s`, `snapped`, and
`segments[]` with `time_ms`, `beat_len`, `bpm`, `n`, `meter`, `on_downbeat`, `max_err_ms`.

## Caches (internal; a rewrite may start them over)

- `<root>/.cache/<stem>_<file key>/`: `mix.wav`, `drums.wav`, `beats_<signal>_<model>_v<n>.npz`
  (NumPy arrays `b`, `d`, and `p` as float16).
- `<root>/.timings/<audio hash>_<settings hash>.json`: saved timings, keyed by a SHA-1 of Python's
  `json.dumps([TIMING_VERSION, settings], sort_keys=True)`. Bump `TIMING_VERSION` when the timing changes.
- `settings.json` next to the app: the app's own preferences (not read by the engine).
