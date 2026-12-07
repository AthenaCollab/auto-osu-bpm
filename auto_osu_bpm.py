#!/usr/bin/env python
"""
auto_osu_bpm - automatic variable-tempo timing (red lines) for osu! and StepMania/ArrowVortex.

Pipeline
  1. Decode audio with FFmpeg (the song file is never changed; --mp3-to-ogg makes an OGG copy).
  2. HT Demucs drum stem (cached).
  3. Beat This! neural beat + downbeat tracking (no DBN, so tempo is free to move) on an
     adaptive drum/mix blend (cached).
  4. Clean-up: silence gate, drop doubled beats, fill missed beats, fold octave jumps.
  5. Snap every beat to the attack of the nearest hit (~1 ms), tempo-guided second pass.
  6. Red lines per section: one steady line if a single tempo fits; otherwise robust
     segmentation (longest stretches one tempo explains for most beats, wrong hits ignored),
     falling back to greedy per-beat drift segmentation where no tempo holds (--strict-lines:
     greedy everywhere).

Outputs (in --out, default: Documents\AutoTimer Output\<song or beatmap folder>)
  <song>.timing.txt     osu! [TimingPoints] block (paste into the .osu)
  <song>.sm             minimal StepMania file (#OFFSET/#BPMS) - opens in ArrowVortex
  <song>.timing.json    every beat + every segment, for debugging
  <song>.preview.flac   song + metronome clicks generated FROM THE RED LINES (listen to verify)
  <map>.autotimed.osu   with --into: copy of your .osu with red lines replaced (green lines kept)
  .cache/               drum stem, decoded audio, Beat This! beats
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
# guide v5 (defaults chosen on the benchmarks, see HANDOFF "Tried and dropped")
DEMUCS_BYPASS_RATIO = 0.75  # drum stem less spiky than this x the mix -> Demucs smeared it, use the mix
SEL_WINDOW_S = 4.0          # --select window: window length
SEL_W_AI = 0.6              # --select window: weight of tracker confidence (rest: physical transient score)
DSP_CONF = 0.45             # --select window: below this tracker confidence the zero-AI fallback may take over
SEL_BONUS = 0.02            # --select window: score bonus of the reference tracking (guide: 0.02)


# --------------------------------------------------------------------------- audio io
# FFmpeg that the installer put next to the app (toolsfmpegin) wins, and goes on PATH for Demucs too.
_LOCAL_FF = Path(__file__).resolve().parent / "tools" / "ffmpeg" / "bin"
if (_LOCAL_FF / "ffmpeg.exe").is_file():
    import os as _os
    _os.environ["PATH"] = str(_LOCAL_FF) + _os.pathsep + _os.environ.get("PATH", "")


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:  # GUI may start before PATH picks up winget's FFmpeg
        import glob, os
        hits = glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe"))
        exe = hits[0] if hits else None
    if not exe:
        sys.exit("FFmpeg not found. Run 'Install AutoTimer.bat' again (it downloads FFmpeg), "
                 "or install it with:  winget install Gyan.FFmpeg")
    return exe


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def default_out_root() -> Path:
    import os
    return Path(os.path.expandvars(r"%USERPROFILE%")) / "Documents" / "AutoTimer Output"


def song_out_name(src: Path) -> str:
    """Beatmap folders ('123456 Artist - Title') keep their name; otherwise the song's name."""
    parent = src.parent
    if any(parent.glob("*.osu")):
        return parent.name
    return src.stem


def tidy_song_folder(src: Path, out_dir: Path) -> int:
    """Move files earlier AutoTimer versions left next to the song into <out>/old files.
    Only AutoTimer's own files are touched; an .ogg any .osu still uses is left in place."""
    folder, stem = src.parent, src.stem
    dest = out_dir / "old files"
    cands = [folder / f"{stem}{ext}" for ext in (".timing.txt", ".timing.json", ".preview.flac")]
    if (folder / f"{stem}.timing.json").exists():  # .sm / .ogg only when they are provably ours
        cands.append(folder / f"{stem}.sm")
        ogg = folder / f"{stem}.ogg"
        if src.suffix.lower() == ".mp3" and ogg.exists():
            used = any(f"AudioFilename: {ogg.name}" in o.read_text(encoding="utf-8-sig", errors="ignore")
                       for o in folder.glob("*.osu"))
            if not used:
                cands.append(ogg)
    cands += list(folder.glob("*.osu.bak")) + list(folder.glob("*.osu.*.bak")) + list(folder.glob("*.autotimed.osu"))
    cands.append(folder / ".auto_osu_cache")
    moved = 0
    for c in cands:
        if c.exists():
            dest.mkdir(parents=True, exist_ok=True)
            target = dest / c.name
            if target.exists():
                target = dest / f"{c.stem}.{file_key(c) if c.is_file() else 'dir'}{c.suffix}"
            shutil.move(str(c), str(target))
            moved += 1
    return moved


def file_key(p: Path) -> str:
    h = hashlib.sha1()
    h.update(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(4 << 20))
    return h.hexdigest()[:12]


def prepare_audio(src: Path, out_dir: Path, work: Path, to_ogg: bool) -> tuple[Path, Path]:
    """Return (audio file the timing refers to, decoded 44.1 kHz stereo wav for analysis).
    The song file itself is never touched; an optional OGG copy is written to the output folder."""
    ff = ffmpeg_exe()
    map_audio = src
    if src.suffix.lower() == ".mp3" and to_ogg:
        map_audio = out_dir / (src.stem + ".ogg")
        if not map_audio.exists():
            print(f"[audio] MP3 -> OGG copy (in the output folder): {map_audio}")
            run([ff, "-y", "-v", "error", "-i", str(src), "-vn", "-map_metadata", "-1",
                 "-c:a", "libvorbis", "-q:a", "7", str(map_audio)])
    wav = work / "mix.wav"
    if not wav.exists():
        run([ff, "-y", "-v", "error", "-i", str(map_audio), "-vn", "-ac", "2", "-ar", str(SR),
             "-c:a", "pcm_s16le", str(wav)])
    return map_audio, wav


def separate_drums(wav: Path, work: Path, device: str) -> Path:
    drums = work / "drums.wav"
    if drums.exists():
        print("[demucs] using cached drum stem")
        return drums
    out = work / "demucs"
    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        print(f"[demucs] separating drums on {dev} (first run is slow) ...")
        cmd = [sys.executable, "-m", "demucs.separate", "-n", "htdemucs", "--two-stems", "drums",
               "--shifts", "0",  # no random time-shift augmentation: the same stem every run
               "-d", dev, "-o", str(out), str(wav)]
        try:
            run(cmd)
            break
        except subprocess.CalledProcessError:
            if dev == "cpu":
                raise
            print("[demucs] GPU run failed (likely out of VRAM) - retrying on CPU")
    shutil.move(str(out / "htdemucs" / wav.stem / "drums.wav"), drums)
    shutil.rmtree(out, ignore_errors=True)
    return drums


def load_mono(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert sr == SR, f"{path} is {sr} Hz, expected {SR}"
    return y.mean(axis=1)


# --------------------------------------------------------------------------- beat tracking
class BeatTracker:
    def __init__(self, device: str, checkpoint: str, pad_s: float = 2.0):
        import os
        self.pad_s = pad_s
        try:  # model download: the Windows/Python default CA store can hold expired roots
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        except ImportError:
            pass
        from beat_this.inference import Audio2Beats
        print(f"[beat_this] loading model '{checkpoint}' on {device}")
        self.a2b = Audio2Beats(checkpoint_path=checkpoint, device=device, dbn=False)

    def __call__(self, y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Beats, downbeats (s) and the beat probability per 20 ms frame (same as Audio2Beats).
        The song gets TRACK_PAD_S of silence in front: a song that slams in at 0:00 otherwise starts
        at the edge of the spectrogram / the network's context, and the tracker can take seconds to
        lock on (the guide's "cold start")."""
        import torch
        from beat_this.inference import Audio2Frames
        pad = int(round(self.pad_s * sr))
        yp = np.concatenate([np.zeros(pad, np.float32), np.asarray(y, np.float32)])
        with torch.no_grad():
            bl, dl = Audio2Frames.__call__(self.a2b, yp, sr)
            beats, downbeats = self.a2b.frames2beats(bl, dl)
            prob = torch.sigmoid(torch.as_tensor(bl).float()).cpu().numpy()
        beats = np.asarray(beats, float) - pad / sr
        downbeats = np.asarray(downbeats, float) - pad / sr
        prob = prob[int(round(pad / sr * 50)):]  # Beat This! runs at 50 frames/s
        return beats[beats >= 0], downbeats[downbeats >= 0], prob.astype(np.float32)


def checkpoint_id(c: str) -> str:
    """The Beat This! model as a short tag for cache names: a built-in name (final0) as it is, a .ckpt file as
    <file name>-<content hash>, so a retrained file under the same name never reuses old results."""
    p = Path(c)
    if p.suffix.lower() == ".ckpt" and p.is_file():
        h = hashlib.sha1()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return f"{p.stem}-{h.hexdigest()[:10]}"
    return c


class CachedTracker:
    """Loads Beat This! only when a result isn't cached in the work folder (reruns skip the model)."""
    VERSION = 2  # unused: the cache file suffix is self.ver (set from pad_s in __init__)

    def __init__(self, device: str, checkpoint: str, work: Path, pad_s: float = 2.0):
        self.device, self.checkpoint, self.work, self.t = device, checkpoint, work, None
        self.tag = checkpoint_id(checkpoint)
        self.pad_s = pad_s
        # v1 = no silence in front (older caches), v2 = 2 s, other paddings get their own file
        self.ver = "1" if pad_s == 0 else ("2" if pad_s == 2.0 else f"2p{pad_s:g}")

    def __call__(self, y: np.ndarray, name: str, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
        p = self.work / f"beats_{name}_{self.tag}_v{self.ver}.npz"
        if p.exists():
            z = np.load(p)
            print(f"[beat_this] using cached {name} beats")
            return z["b"], z["d"]
        if self.t is None:
            self.t = BeatTracker(self.device, self.checkpoint, self.pad_s)
        b, d, prob = self.t(y, sr)
        np.savez(p, b=b, d=d, p=prob.astype(np.float16))
        return b, d

    def confidence(self, y: np.ndarray, name: str, sr: int = SR) -> np.ndarray:
        """The tracker's beat probability per 20 ms frame of this signal (cached with its beats; an
        older cache without it costs one extra model pass, the cached beats are kept as they are)."""
        p = self.work / f"beats_{name}_{self.tag}_v{self.ver}.npz"
        z = dict(np.load(p)) if p.exists() else {}
        if "p" in z:
            return z["p"].astype(np.float32)
        if self.t is None:
            self.t = BeatTracker(self.device, self.checkpoint, self.pad_s)
        b, d, prob = self.t(y, sr)
        np.savez(p, b=z.get("b", b), d=z.get("d", d), p=prob.astype(np.float16))
        return prob


def half_speed(y: np.ndarray) -> tuple[np.ndarray, int]:
    """The song at 0.5x speed, same pitch (22.05 kHz, what Beat This! runs at anyway). Beat This! was
    trained mostly on 60-200 BPM; a 220-270 BPM blast beat slowed down lands at 110-135, so the tracker
    counts the real beat instead of every other one (and stops hopping between on- and off-beat)."""
    import librosa
    y22 = librosa.resample(y, orig_sr=SR, target_sr=SR // 2)
    return librosa.effects.time_stretch(y22, rate=0.5).astype(np.float32), SR // 2


def rough_bpm(b: np.ndarray, d: np.ndarray, mix: np.ndarray) -> float:
    """Main BPM of tracked beats after the same gate / clean-up / octave fold the timing uses (no snap)."""
    m = downbeat_mask(b, d)
    b, m, _ = silence_gate(b, m, mix, -45.0)
    if len(b) < 8:
        return 0.0
    b, m = clean_beats(b, m)
    b, m, _ = octave_fix(b, m)
    return main_bpm(b * 1000.0, np.ones(len(b), bool))


def track_level(bpm_normal: float, bpm_other: float) -> float:
    """How fast one tracking counts relative to normal-speed tracking: 0.5, 1 or 2."""
    if bpm_normal <= 0 or bpm_other <= 0:
        return 1.0
    return min((0.5, 1.0, 2.0), key=lambda x: abs(np.log(bpm_other / bpm_normal / x)))


def double_speed(y: np.ndarray) -> tuple[np.ndarray, int]:
    """The song at 2x speed, same pitch (guide v5's 2.0x pass): a 35-70 BPM doom riff or slow breakdown
    lands at 70-140 BPM, inside the range Beat This! was trained on. Beat times x2 map back."""
    import librosa
    y22 = librosa.resample(y, orig_sr=SR, target_sr=SR // 2)
    return librosa.effects.time_stretch(y22, rate=2.0).astype(np.float32), SR // 2


def transient_sharpness(y: np.ndarray) -> float:
    """Peak / mean onset strength (99th percentile over the mean): how spiky the attacks are."""
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=SR)
    return float(np.percentile(env, 99)) / (float(np.mean(env)) + 1e-6)


def demucs_smeared(mix: np.ndarray, drums: np.ndarray, ratio: float = DEMUCS_BYPASS_RATIO) -> tuple[bool, float, float]:
    """Guide v5's smart Demucs bypass: on chiptune / synth-only / drumless songs Demucs can smear or erase
    the attacks; then the drum stem is less spiky than the mix itself and is not used."""
    sd, sm = transient_sharpness(drums), transient_sharpness(mix)
    return sd < ratio * sm, sd, sm


def abs_blend(mix: np.ndarray, drums: np.ndarray, floor_db: float = -30.0):
    """Guide v5's blend: 80% drums + 20% mix where the drum stem is louder than floor_db (absolute dBFS,
    0.5 s frames), fading to 100% mix over 10 dB. Opt-in (--blend abs): an absolute floor drops quiet
    drummed passages of a quiet master back to the mix; the default blend uses the drums' share."""
    n = min(len(mix), len(drums))
    mix, drums = mix[:n], drums[:n]
    hop, frame = SR // 4, SR // 2
    nfr = n // hop + 1
    w = np.clip((frame_db(drums, hop, frame, nfr) - floor_db) / 10.0, 0.0, 1.0)
    wt = np.interp(np.arange(n) / hop, np.arange(nfr), w).astype(np.float32)
    return (0.8 * wt * drums + (1 - 0.8 * wt) * mix).astype(np.float32), wt


def multiband_env(y: np.ndarray, hop: int = 256):
    """Guide v5's pure-math 4-band onset envelope (sub / low-mid / high-mid / high), each band scaled
    by its own 95th percentile, so a kick, a snare crack and a chiptune lead all count. No AI."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    tot = None
    bands = [(30, 150), (150, 600), (600, 2500), (2500, 8000)]
    for lo, hi in bands:
        sos = butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
        e = librosa.onset.onset_strength(y=sosfiltfilt(sos, y).astype(np.float32), sr=SR, hop_length=hop)
        p95 = float(np.percentile(e, 95))
        if p95 > 1e-6:
            e = np.clip(e / p95, 0.0, 2.0)
        tot = e if tot is None else tot + e
    tot = tot / len(bands)
    return tot.astype(np.float32), np.arange(len(tot)) * hop / SR


def phys_score(bw: np.ndarray, env: np.ndarray, et: np.ndarray, t0: float, t1: float, tol: float = 0.025) -> float:
    """Guide v5's physical transient score: how strongly beats land on real onsets in [t0, t1)
    (0 = beats in empty space, 1 = on the window's strongest attacks)."""
    if len(bw) < 2:
        return 0.0
    i0, i1 = np.searchsorted(et, [t0, t1])
    if i1 <= i0:
        return 0.0
    ref = float(np.percentile(env[i0:i1], 95))
    if ref < 1e-6:
        return 0.0
    lo = np.searchsorted(et, bw - tol)
    hi = np.searchsorted(et, bw + tol, side="right")
    hits = [float(env[a:b].max()) if b > a else 0.0 for a, b in zip(lo, hi)]
    return float(np.clip(np.mean(hits) / ref, 0.0, 1.0))


def to_level(sb, sm, ratio: float):
    """Beats sb (downbeat mask sm) of a tracking that counts 1/ratio as fast as the reference, brought to
    the reference's count: ratio 2 -> plus the midpoints, 0.5 -> every other beat (the downbeat parity).
    Also returns which beats are the tracking's own (not inserted midpoints)."""
    sb, sm = np.asarray(sb, float), np.asarray(sm, bool)
    if len(sb) < 2:
        return sb, sm, np.ones(len(sb), bool)
    if ratio > 1.5:
        ok = np.diff(sb) < 1.5
        mids = ((sb[:-1] + sb[1:]) / 2)[ok]
        b = np.concatenate([sb, mids]); m = np.concatenate([sm, np.zeros(len(mids), bool)])
        own = np.concatenate([np.ones(len(sb), bool), np.zeros(len(mids), bool)])
        o = np.argsort(b)
        return b[o], m[o], own[o]
    if ratio < 0.75:
        par = 0 if sm[0::2].sum() >= sm[1::2].sum() else 1
        return sb[par::2], sm[par::2], np.ones(len(sb[par::2]), bool)
    return sb, sm, np.ones(len(sb), bool)


def window_select(cands, env, et, dur: float, win: float = SEL_WINDOW_S, w_ai: float = SEL_W_AI,
                  base_bonus: float = 0.02, dsp_thresh: float = DSP_CONF, dsp: bool = True, log=print):
    """Guide v5's universal hybrid tracker: per `win`-second window keep the tracking whose beats score
    best on w_ai x tracker confidence + (1 - w_ai) x physical transient alignment (so a confidently wrong
    pass can't win), the first candidate (the reference) getting a small bonus. All candidates are first
    brought to the reference's count (to_level), so switching passes never changes the BPM level.
    Where even the best tracking is unsure (< dsp_thresh) and there is sound, a zero-AI
    librosa.beat.beat_track on the 4-band onset envelope takes over if it lands better on real attacks.
    cands: list of (name, beats, downbeat mask, beat probability per frame or None, frame dt, ratio).
    Returns (beats, mask, {name: windows won})."""
    import librosa
    prepared = []
    for name, b, m, conf, dt, ratio in cands:
        cb = beat_confidence(b, conf, dt) if conf is not None else np.ones(len(b))
        lb, lm, own = to_level(b, m, ratio)
        # the confidence of a tracking's own beats; inserted midpoints carry none of their own
        lc = np.interp(lb, b, cb) if len(b) else np.zeros(len(lb))
        prepared.append((name, lb, lm, lc, own))
    ref_b = prepared[0][1]
    ibi = float(np.median(np.diff(ref_b))) if len(ref_b) > 2 else 0.5
    env_mean = float(env.mean()) + 1e-9
    wins = {p[0]: 0 for p in prepared}
    wins["dsp"] = 0
    out_b, out_m, out_c = [], [], []
    t = 0.0
    while t < dur:
        t1 = t + win
        best, best_ai, best_score = None, 0.0, -1.0
        for k, (name, lb, lm, lc, own) in enumerate(prepared):
            sel = (lb >= t) & (lb < t1)
            if sel.sum() < 2:
                continue
            o = sel & own
            ai = float(lc[o].mean()) if o.any() else 0.0
            ph = phys_score(lb[sel], env, et, t, t1)
            score = w_ai * ai + (1 - w_ai) * ph + (base_bonus if k == 0 else 0.0)
            if score > best_score:
                best, best_ai, best_score = (name, lb[sel], lm[sel], lc[sel]), ai, score
        if dsp and best_ai < dsp_thresh:
            i0, i1 = np.searchsorted(et, [max(0.0, t - 2.0), min(dur, t1 + 2.0)])
            w0, w1 = np.searchsorted(et, [t, t1])
            if i1 - i0 > 16 and w1 > w0 and float(env[w0:w1].mean()) > 0.25 * env_mean:
                _, fr = librosa.beat.beat_track(onset_envelope=env[i0:i1], sr=SR, hop_length=int(round((et[1] - et[0]) * SR)),
                                                units="frames", trim=False)
                db_ = et[i0] + np.asarray(fr, int) * (et[1] - et[0])
                if len(db_) > 2:  # bring librosa's own tempo to the reference's count
                    r = float(np.median(np.diff(db_))) / ibi
                    lvl = min((0.5, 1.0, 2.0), key=lambda x: abs(np.log(max(r, 1e-6) / x)))
                    db_, dm_, _ = to_level(db_, np.zeros(len(db_), bool), lvl)
                    dw = db_[(db_ >= t) & (db_ < t1)]
                    if len(dw) >= 2:
                        ph = phys_score(dw, env, et, t, t1)
                        if ph > best_score:
                            best, best_score = ("dsp", dw, np.zeros(len(dw), bool), np.full(len(dw), ph)), ph
        if best is not None:
            wins[best[0]] += 1
            out_b.append(best[1]); out_m.append(best[2]); out_c.append(best[3])
        t = t1
    if not out_b:
        return prepared[0][1], prepared[0][2], wins
    b = np.concatenate(out_b); m = np.concatenate(out_m); c = np.concatenate(out_c)
    o = np.argsort(b, kind="stable")
    b, m, c = b[o], m[o], c[o]
    # window edges: two passes can each keep a beat a few ms apart -> keep the more confident one
    gap = min(0.12, 0.45 * ibi)
    keep_b, keep_m, keep_c = [b[0]], [m[0]], [c[0]]
    for x, y_, z in zip(b[1:], m[1:], c[1:]):
        if x - keep_b[-1] < gap:
            if z > keep_c[-1]:
                keep_b[-1], keep_m[-1], keep_c[-1] = x, y_, z
        else:
            keep_b.append(x); keep_m.append(y_); keep_c.append(z)
    return np.array(keep_b), np.array(keep_m, bool), wins


def strip_cymbals(drums: np.ndarray) -> np.ndarray:
    """Kick (40-350 Hz) + snare crack (2-4 kHz) of the drum stem's percussive part: ride / china /
    crash wash removed, so a tremolo cymbal can't pass for the beat."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    _, perc = librosa.effects.hpss(drums, margin=(1.0, 3.0))
    low = sosfiltfilt(butter(4, [40, 350], "bandpass", fs=SR, output="sos"), perc)
    crack = sosfiltfilt(butter(4, [2000, 4000], "bandpass", fs=SR, output="sos"), perc)
    y = low + 0.6 * crack
    pk = float(np.max(np.abs(y)))
    return (y / pk * np.max(np.abs(drums))).astype(np.float32) if pk > 1e-6 else y.astype(np.float32)


def downbeat_mask(beats: np.ndarray, downbeats: np.ndarray, tol: float = 0.03) -> np.ndarray:
    if len(downbeats) == 0 or len(beats) == 0:
        return np.zeros(len(beats), bool)
    idx = np.clip(np.searchsorted(downbeats, beats), 1, len(downbeats) - 1)
    d = np.minimum(np.abs(beats - downbeats[idx - 1]), np.abs(beats - downbeats[idx]))
    if len(downbeats) == 1:
        d = np.abs(beats - downbeats[0])
    return d <= tol


def fuse_gaps(pb, pm, sb, sm, gap: float = 2.0, duration: float = 0.0):
    """Fill gaps > `gap` s in primary beats (pb, mask pm) with secondary beats (sb, sm)."""
    if len(sb) == 0:
        return pb, pm
    if len(pb) == 0:
        return sb, sm
    edges = np.concatenate([[-np.inf], pb, [max(duration, pb[-1]) + 1e9]])
    keep_b, keep_m = [pb], [pm]
    med = float(np.median(np.diff(pb))) if len(pb) > 2 else 0.5
    margin = 0.6 * med
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a > gap:
            sel = (sb > a + margin) & (sb < b - margin)
            if sel.any():
                keep_b.append(sb[sel])
                keep_m.append(sm[sel])
    b = np.concatenate(keep_b)
    m = np.concatenate(keep_m)
    o = np.argsort(b)
    return b[o], m[o]


def clean_beats(b: np.ndarray, m: np.ndarray, win: int = 9, sn: np.ndarray | None = None):
    """Remove spurious extra beats and fill single/double missed beats.
    Uses a running median of inter-beat intervals, so sustained tempo changes survive.
    `sn` (optional, e.g. the snapped flags) is carried along; inserted beats get False."""
    from scipy.ndimage import median_filter
    carry = sn is not None
    if not carry:
        sn = np.zeros(len(b), bool)
    for _ in range(3):
        if len(b) < 4:
            break
        ibi = np.diff(b)
        med = median_filter(ibi, size=win, mode="nearest")
        # extras: an interval much shorter than local tempo
        short = np.where(ibi < 0.55 * med)[0]
        drop = set()
        for i in short:
            # interval i is between beat i and i+1; drop whichever leaves a more regular grid
            cand = []
            for j in (i, i + 1):
                if j in drop or j == 0 or j == len(b) - 1:
                    continue
                # prefer dropping a beat no transient confirmed
                cand.append((bool(sn[j]), abs((b[j + 1] - b[j - 1]) - med[i]), j))
            if cand:
                drop.add(min(cand)[2])
        if drop:
            keep = np.ones(len(b), bool)
            keep[list(drop)] = False
            b, m, sn = b[keep], m[keep], sn[keep]
            continue
        # gaps: an interval ~k times the local tempo
        r = ibi / med
        k = np.rint(r).astype(int)
        gaps = np.where((k >= 2) & (k <= 4) & (np.abs(r - k) < 0.12 * k))[0]
        if not len(gaps):
            break
        nb, nm, ns = [b], [m], [sn]
        for i in gaps:
            fill = b[i] + (b[i + 1] - b[i]) * np.arange(1, k[i]) / k[i]
            nb.append(fill)
            nm.append(np.zeros(len(fill), bool))
            ns.append(np.zeros(len(fill), bool))
        b = np.concatenate(nb)
        m = np.concatenate(nm)
        sn = np.concatenate(ns)
        o = np.argsort(b)
        b, m, sn = b[o], m[o], sn[o]
    return (b, m, sn) if carry else (b, m)


def apply_tempo_mult(b, m, mult: float):
    if mult == 1:
        return b, m
    if mult == 2:
        mid = (b[:-1] + b[1:]) / 2
        nb = np.concatenate([b, mid])
        nm = np.concatenate([m, np.zeros(len(mid), bool)])
        o = np.argsort(nb)
        return nb[o], nm[o]
    if mult == 0.5:
        first_db = int(np.argmax(m)) if m.any() else 0
        start = first_db % 2
        return b[start::2], m[start::2]
    raise ValueError("--tempo-mult must be 0.5, 1 or 2")


def adaptive_blend(mix: np.ndarray, drums: np.ndarray):
    """Per 0.25 s: where the drum stem is active use 80% drums + 20% mix, elsewhere 100% mix.
    Returns (blend, drum weight per sample)."""
    n = min(len(mix), len(drums))
    mix, drums = mix[:n], drums[:n]
    hop, frame = SR // 4, SR // 2
    nfr = n // hop + 1
    db_d = frame_db(drums, hop, frame, nfr)
    db_m = frame_db(mix, hop, frame, nfr)
    # Drums count as "active" by their share of the mix, not by absolute loudness, so a quiet
    # passage with soft drums still uses the drum stem. A floor 60 dB under the song's loud parts
    # ignores separation residue in true silence.
    share = np.clip((db_d - db_m + 20.0) / 8.0, 0.0, 1.0)
    w = np.where(db_d > np.percentile(db_m, 95) - 60.0, share, 0.0)
    wt = np.interp(np.arange(n) / hop, np.arange(nfr), w).astype(np.float32)
    return (0.8 * wt * drums + (1 - 0.8 * wt) * mix).astype(np.float32), wt


def frame_db(y, hop, frame, nfr):
    pad = np.pad(y, (frame // 2, frame // 2))
    return 20 * np.log10(np.sqrt(np.array([np.mean(pad[i * hop:i * hop + frame] ** 2) for i in range(nfr)]) + 1e-12))


def silence_gate(b, m, y, thresh_db: float):
    """Drop beats in silent passages (model hallucinations). The threshold follows the song's
    own loudness (50 dB under its loud parts, or thresh_db if that is lower) so quiet-but-playing
    passages of a loud master are kept."""
    hop = int(0.1 * SR)
    ref = np.percentile(frame_db(y, hop, hop, len(y) // hop + 1), 95)
    thresh_db = min(thresh_db, ref - 50.0)
    half = int(0.05 * SR)
    keep = np.ones(len(b), bool)
    for i, t in enumerate(b):
        c = int(t * SR)
        seg = y[max(0, c - half):c + half]
        if len(seg) == 0 or 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) < thresh_db:
            keep[i] = False
    return b[keep], m[keep], int((~keep).sum())


def octave_fix(b, m):
    """Runs of beats at ~2x or ~0.5x the song's main tempo are folded back to it."""
    from scipy.ndimage import median_filter
    if len(b) < 16:
        return b, m, 0
    ibi = np.diff(b)
    o = np.argsort(ibi)
    cw = np.cumsum(ibi[o])
    ref = ibi[o][np.searchsorted(cw, cw[-1] / 2)]  # time-weighted median = main tempo
    ratio = median_filter(ibi, size=9, mode="nearest") / ref
    dense_r = lambda r: 0.42 < r < 0.58
    sparse_r = lambda r: 1.75 < r < 2.3
    nb, nm, changed, i = [], [], 0, 0
    while i < len(ibi):
        r = ratio[i]
        if dense_r(r) or sparse_r(r):
            test = dense_r if dense_r(r) else sparse_r
            j = i
            while j + 1 < len(ibi) and test(ratio[j + 1]):
                j += 1
            run_b, run_m = b[i:j + 2], m[i:j + 2]
            if test is dense_r:  # keep the parity holding the downbeats
                par = int(np.argmax(run_m)) % 2 if run_m.any() else 0
                kb, km = run_b[par::2], run_m[par::2]
                if kb[-1] != run_b[-1]:
                    kb, km = np.append(kb, run_b[-1]), np.append(km, run_m[-1])
                changed += len(run_b) - len(kb)
            else:
                mid = (run_b[:-1] + run_b[1:]) / 2
                kb = np.sort(np.concatenate([run_b, mid]))
                km = np.isin(kb, run_b[run_m])
                changed += len(mid)
            nb.append(kb[:-1]); nm.append(km[:-1])
            i = j + 1
        else:
            nb.append(b[i:i + 1]); nm.append(m[i:i + 1])
            i += 1
    nb.append(b[-1:]); nm.append(m[-1:])
    return np.concatenate(nb), np.concatenate(nm), changed


def fill_from(pb, pm, sb, sm, ratio: float, duration: float):
    """Fill the song's beginning, where beats pb (downbeat mask pm) have not started yet (nothing, or
    a few stray beats), with the beats of another tracking sb that counts 1/ratio as fast as pb:
    ratio 2 -> sb plus the midpoints, 0.5 -> every other sb beat. Only the beginning: filling
    mid-song gaps this way gave messy red lines in breakdowns."""
    if len(sb) < 2 or len(pb) < 8:
        return pb, pm
    run = np.convolve((np.diff(pb) < 2.0).astype(int), np.ones(7, int), "valid")  # 8 beats in a row
    starts = np.nonzero(run == 7)[0]
    if not len(starts):
        return pb, pm
    t_run = float(pb[starts[0]])
    sel = sb < t_run - 0.15
    if sel.sum() < 4:
        return pb, pm
    sb, sm = sb[sel], sm[sel]
    if ratio > 1.5:
        mids = (sb[:-1] + sb[1:]) / 2
        mids = mids[np.diff(sb) < 1.5]
        sb2 = np.concatenate([sb, mids]); sm2 = np.concatenate([sm, np.zeros(len(mids), bool)])
        o = np.argsort(sb2); sb2, sm2 = sb2[o], sm2[o]
    elif ratio < 0.75:
        par = 0 if sm[0::2].sum() >= sm[1::2].sum() else 1  # keep the parity holding the downbeats
        sb2, sm2 = sb[par::2], sm[par::2]
    else:
        sb2, sm2 = sb, sm
    keep = pb >= t_run
    b = np.concatenate([sb2, pb[keep]]); m = np.concatenate([sm2, pm[keep]])
    o = np.argsort(b)
    return b[o], m[o]


def first_run_start(b, n: int = 8, gap: float = 2.0) -> float:
    """Time of the first run of n beats in a row with gaps < `gap` s (where the tracker locked on)."""
    if len(b) < n:
        return float(b[0]) if len(b) else 0.0
    run = np.convolve((np.diff(b) < gap).astype(int), np.ones(n - 1, int), "valid")
    st = np.nonzero(run == n - 1)[0]
    return float(b[st[0]]) if len(st) else float(b[0])


def backfill_intro(b, m, env, et, start_s: float, win: float = 0.030, ratio: float = 0.25):
    """The guide's backward intro extrapolation: where the music plays before the tracker's beats
    start (it can take seconds to lock on, or finds nothing in a soft intro), walk back from the
    first steady run of beats (8 in a row) at its tempo to where the audio starts, snapping each beat
    to the strongest full-mix onset within +-30 ms (if there is a real one) and continuing from it.
    Stray beats before that run are replaced. Returns (beats, mask, number added)."""
    if len(b) < 8:
        return b, m, 0
    run = np.convolve((np.diff(b) < 2.0).astype(int), np.ones(7, int), "valid")
    st = np.nonzero(run == 7)[0]
    if not len(st):
        return b, m, 0
    i0 = int(st[0])
    first = float(b[i0])
    ibi = float(np.median(np.diff(b[i0:i0 + 9])))
    if ibi <= 0 or first - start_s < 1.2 * ibi:
        return b, m, 0
    on = env[env > 0]
    thr = ratio * (float(on.mean()) if len(on) else 1.0)
    out, t = [], first - ibi
    while t >= max(0.0, start_s - 0.05):
        idx = np.nonzero((et >= t - win) & (et <= t + win))[0]
        if len(idx) and env[idx].max() >= thr:
            t = float(et[idx[np.argmax(env[idx])]])
        out.append(t)
        t -= ibi
    if not out:
        return b, m, 0
    out = np.array(out[::-1])
    return (np.concatenate([out, b[i0:]]), np.concatenate([np.zeros(len(out), bool), m[i0:]]),
            len(out))


def audio_start_ms(y: np.ndarray) -> float:
    """Where the music starts: first 50 ms frame within 40 dB of the song's loud parts."""
    hop = int(0.05 * SR)
    db = frame_db(y, hop, hop, len(y) // hop + 1)
    on = np.nonzero(db > np.percentile(db, 95) - 40.0)[0]
    return float(on[0] * hop / SR * 1000.0) if len(on) else 0.0


def intro_steady(segs, t_ms, snapped, drift: float, max_ms: float = 90000.0, near: float = 20.0, frac: float = 0.9) -> int:
    """Unclear song beginnings, part 1: soft intro beats jitter by 20-40 ms (no drum to snap to), so
    the intro gets many short red lines wobbling a few BPM around one real tempo, where a mapper uses
    one line. Find the longest run of red lines from the first one (ending at a red line, within the
    first 90 s) that a single tempo explains (index-free steady fit, jitter-tolerant drift checks,
    90% of beats within 20 ms - looser joined live-drummer drift on Painkiller)
    and replace it by one line. Returns the number of red lines replaced (0 = left alone)."""
    from math import isfinite
    if len(segs) < 3:
        return 0
    T0s = segs[0].time_ms
    for j in range(len(segs) - 1, 1, -1):  # end before segs[j]; longest first
        Te = segs[j].time_ms
        if Te - T0s > max_ms:
            continue
        w = (t_ms >= T0s - 1) & (t_ms < Te - 1)
        if w.sum() < 16:
            break
        t, sn = t_ms[w], snapped[w]
        use = sn if sn.sum() >= 12 else np.ones(len(t), bool)
        fit = steady_fit(t, use, max(2 * drift, 12.0), max_out=0.3, check_tol=25.0)
        if fit is None:
            continue
        L, c, k, inl = fit
        if not isfinite(L) or L <= 0 or np.mean(np.abs(t - (c + k * L)) <= near) < frac:
            continue
        start = c + np.round((t[0] - c) / L) * L
        n = int(round((Te - start) / L))
        if n < 16 or abs((Te - start) / n - L) * n > max(2 * drift, 12.0):  # must join the next line
            continue
        T0 = int(round(start))
        Lj = (Te - T0) / n
        x = t[sn]
        err = float(np.max(np.abs(x - (T0 + np.round((x - T0) / Lj) * Lj)))) if len(x) else 0.0
        g0 = segs[0]
        segs[:j] = [Segment(g0.start_beat, n, T0, Lj, g0.meter, g0.on_downbeat, round(err, 2))]
        return j
    return 0


def intro_fix(segs, t_ms, snapped, start_ms: float, drift: float, min_n: int = 16, min_snap: float = 0.7,
              need: float = 0.8) -> int:
    """Unclear song beginnings (ambient / clean-guitar / drumless intros, fade-ins): the tracker's beats
    there are sparse or jittery, so the intro gets short wobbly red lines or none. Mappers time such an
    intro by carrying the first solid section's tempo back to the start. Do that when the intro's beats
    fit it (>= 80% within 12-15 ms if a hit confirmed them, 30 ms if not) or there are too few to say:
    the red lines before the first solid one are replaced by one line at its tempo. Returns the number
    of red lines replaced (0 = left alone)."""
    ai = next((i for i, g in enumerate(segs) if g.n >= min_n
               and snapped[g.start_beat:g.start_beat + g.n + 1].mean() >= min_snap), None)
    if ai is None:
        return 0
    A = segs[ai]
    L, T = A.beat_len, float(A.time_ms)
    pre = np.nonzero(t_ms < T - 0.5 * L)[0]
    first = float(t_ms[pre[0]]) if len(pre) else max(0.0, start_ms)
    first = min(first, max(0.0, start_ms)) if start_ms < T - L else first
    if T - first < 1.5 * L:
        return 0
    step = L  # grid the intro beats are judged against (L / 2 when they sit on the off-beat)
    if len(pre) >= 4:
        x, sn = t_ms[pre], snapped[pre]
        tol = np.where(sn, max(2 * drift, 12.0), 30.0)
        k = np.round((T - x) / L)
        on = np.mean(np.abs(x - (T - k * L)) <= tol)
        # beats on the line's beats OR half-way between them = the same tempo; the tracker often
        # counts the off-beat for a while before it locks on (Nile: 5 s on the off-beat at 0:00)
        h = L / 2
        half = np.mean(np.abs(x - (T - np.round((T - x) / h) * h)) <= tol)
        if on < need and half < need - 0.1:
            return 0
        if on < need:
            step = h
    k = int(np.ceil((T - first) / L - 0.25))
    km = int(np.ceil(k / A.meter) * A.meter)  # prefer whole bars so the barlines continue
    if km - k < A.meter and T - km * L >= 0:
        k = km
    k = min(k, int(T // L))
    if k < 1:
        return 0
    T0 = int(round(T - k * L))
    err = 0.0
    if len(pre):
        x = t_ms[pre][snapped[pre]]
        if len(x):
            err = float(np.max(np.abs(x - (T0 + np.round((x - T0) / step) * step))))
    sb = int(pre[0]) if len(pre) else A.start_beat
    if k % A.meter == 0:
        # whole bars: one red line - the solid one moved back, its beat length kept exactly (only
        # the start rounds to whole ms, < 0.5 ms)
        seg = Segment(sb, A.n + k, T0, L, A.meter, A.on_downbeat, max(A.max_err_ms, round(err, 2)))
        segs[:ai + 1] = [seg]
    else:
        seg = Segment(sb, k, T0, (T - T0) / k, A.meter, A.on_downbeat if k % A.meter == 0 else False, round(err, 2))
        segs[:ai] = [seg]
    return max(1, ai)


def split_islands(t):
    """Index ranges [a, b) of continuous beats; a long gap (silence / stop) starts a new island."""
    from scipy.ndimage import median_filter
    if len(t) < 3:
        return [(0, len(t))]
    ibi = np.diff(t)
    med = median_filter(ibi, size=9, mode="nearest")
    # a gap > 2 s (and > 4 typical beats) always cuts, even where several big gaps in a row (stray
    # beats before the music starts) fool the local median
    cuts = np.where((ibi > 1.75 * med) | (ibi > max(2000.0, 4 * float(np.median(ibi)))))[0] + 1
    edges = [0, *cuts.tolist(), len(t)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]


def steady_fit(t, use, tol, force=False, max_out=0.5, strict=False, check_tol=None):
    """Fit one constant tempo to beat times t (ms). Beats are numbered by where they fall on the
    grid, not by their position in the list, so a missed or doubled beat doesn't break the fit.
    Returns (L, c, k) with t ~ c + k*L, or None if the beats drift away from any single tempo
    (judged on the 9-beat running median of the errors, so detector jitter doesn't count).
    check_tol: limit for the drift checks when `tol` (which beats count as agreeing) is widened."""
    from scipy.ndimage import median_filter
    if use.sum() < 8:
        return None
    tu = t[use]
    L0 = float(np.median(np.diff(tu)))
    if L0 <= 0:
        return None

    def grow(seed):
        """Fit 16 beats around tu[seed], then keep doubling the window (refining the tempo before
        far-away beats are numbered - a tiny tempo error adds up over a song)."""
        L, c = L0, float(tu[seed])
        span = 8
        while True:
            lo_t, hi_t = tu[max(0, seed - span)], tu[min(len(tu) - 1, seed + span)]
            win = use & (t >= lo_t) & (t <= hi_t)
            for _ in range(3):
                k = np.round((t - c) / L)
                inl = win & (np.abs(t - (c + k * L)) <= 2.5 * tol)
                if len(np.unique(k[inl])) < 8:
                    return None
                L, c = np.polyfit(k[inl], t[inl], 1)
            if seed - span <= 0 and seed + span >= len(tu) - 1:
                k = np.round((t - c) / L)
                inl = use & (np.abs(t - (c + k * L)) <= 2.5 * tol)
                return float(L), float(c), inl
            span *= 2

    best = None
    for q in (0.1, 0.3, 0.5, 0.7, 0.9):  # several starting points; keep what most beats agree with
        g = grow(int(q * (len(tu) - 1)))
        if g and (best is None or g[2].sum() > best[2].sum()):
            best = g
    if best is None:
        return None
    L, c, inl = best
    k = np.round((t - c) / L)
    res = t - (c + k * L)
    ct = tol if check_tol is None else check_tol
    if not force:
        # 1) the tempo itself must hold everywhere: in every 32-beat stretch, the beat spacing
        #    (from pairs of beats, ignoring off-beat / wrong-hit beats) must match the line closely
        #    enough that it drifts < 2x the limit over the stretch. A real tempo change fails this;
        #    the tracker sitting on the off-beat for a while does not.
        tu = t[use]
        for st in range(0, len(tu), 32):
            seg = tu[st:st + 32]
            if len(seg) < 12:
                continue
            sl = []
            for i in range(len(seg)):
                for j in range(i + 4, len(seg), 3):
                    n = (seg[j] - seg[i]) / L
                    r = round(n)
                    if r > 0 and abs(n - r) < 0.2:
                        sl.append((seg[j] - seg[i]) / r)
            if len(sl) >= 10 and abs(float(np.median(sl)) - L) * len(seg) > 2 * ct:
                return None
        # 2) most beats agree, and the agreeing ones don't wander (1.5x the limit: on real mixes the
        #    snap lands on kick here and snare there, a few ms apart even on a click track)
        base = res[use] if strict else res[inl]  # strict: every confirmed beat must follow the line
        trend = median_filter(base, size=min(9, len(base) | 1), mode="nearest")
        if (inl.sum() < (1 - max_out) * use.sum() or np.abs(trend).max() > (1.0 if strict else 1.5) * ct
                or np.percentile(np.abs(res[inl]), 90) > 2.5 * tol):
            return None
    return float(L), float(c), k, inl


def steady_segment(t, snapped, is_db, tol, force, skip_lead, meter_default, meter_fixed):
    """Click-tracked / electronic: one rounded red line for the whole island, if it fits."""
    use = snapped if snapped.sum() >= 8 else np.ones(len(t), bool)
    fit = steady_fit(t, use, tol, force)
    if fit is None:
        return None
    L, c, k, use = fit
    Lr, cr = L, c
    for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):  # prefer a round BPM when it fits as well
        Lc = 60000.0 / (round(60000.0 / L / step) * step)
        cc = float(np.median(t[use] - k[use] * Lc))
        if np.percentile(np.abs(t[use] - (cc + k[use] * Lc)), 90) <= max(tol / 2, np.percentile(
                np.abs(t[use] - (c + k[use] * L)), 90) + 0.5):
            Lr, cr = Lc, cc
            break
    db_idx = np.where(is_db)[0]
    first = int(np.argmax(use))  # first trusted beat
    later = db_idx[db_idx >= first]
    s0 = int(later[0]) if skip_lead and len(later) and later[0] < first + 8 else (first if skip_lead else 0)
    T0 = int(round(cr + k[s0] * Lr))
    err = float(np.percentile(np.abs(t[use] - (cr + k[use] * Lr)), 95))
    g = Segment(s0, len(t) - 1 - s0, T0, Lr, 0, bool(is_db[s0]) or not len(db_idx), round(err, 2))
    assign_meters([g], db_idx, meter_default, meter_fixed)
    return [g]


def merge_steady(segs, t_ms, snapped, tol, strict=True, max_out=0.05, nice=False, check_tol=None):
    """Live segmentation splits whenever a beat strays past the limit, which on real recordings is
    often just detection jitter. Join neighbouring red lines whenever one steady tempo explains
    all their beats (same test as the steady check), and refit the joined line.
    strict=False (the step-tempo pass): a click-tracked song with tempo steps, timed with a live
    drift limit, comes out as dozens of lines following the snap noise (kick here, snare there) and
    slowly drifts off the click. Joined when one tempo explains 70% of the beats and their 9-beat
    running error stays within 1.5x the limit (a live drummer's drift doesn't), then rounded to a
    nice BPM when that fits as well (studio tempo maps use 162 / 153.45, not 161.96)."""
    i = 0
    while i < len(segs) - 1:
        a, b = segs[i], segs[i + 1]
        if a.start_beat + a.n != b.start_beat:
            i += 1
            continue
        lo, hi = a.start_beat, b.start_beat + b.n
        if True:
            t, sn = t_ms[lo:hi + 1], snapped[lo:hi + 1]
            fit = steady_fit(t, sn, tol, max_out=max_out, strict=strict, check_tol=check_tol) if sn.sum() >= 8 else None
            if fit is None:
                i += 1
                continue
            L, c, k, inl = fit
            if nice:
                base90 = np.percentile(np.abs(t[inl] - (c + k[inl] * L)), 90)
                for step in (1.0, 0.5, 0.25, 0.05, 0.01):
                    Lc = 60000.0 / (round(60000.0 / L / step) * step)
                    cc = float(np.median(t[inl] - k[inl] * Lc))
                    if np.percentile(np.abs(t[inl] - (cc + k[inl] * Lc)), 90) <= base90 + 0.5:
                        L, c = Lc, cc
                        break
            T0 = int(round(c + k[0] * L))
            err = float(np.percentile(np.abs(t[inl] - (c + k[inl] * L)), 95))
            segs[i] = Segment(lo, hi - lo, T0, L, a.meter, a.on_downbeat, round(err, 2))
            del segs[i + 1]
    return segs


def robust_segments(t, is_db, snapped, tv, tol, meter_fixed, min_beats, nice=True, skip_lead=True,
                    max_out=0.3, min_len=16, loose=(1.0,), fb_min=4, check_loose=1.5, trim_run=2):
    """Dense / fast music (metal, blast beats): the tracker and snapper put a good share of beats on
    the wrong hit (off-beats, flams, double-kick 16ths), so a red line that must pass through EVERY
    beat gets re-anchored on bad beats again and again. Instead each red line is the longest stretch
    one constant tempo explains for most confirmed beats (outliers ignored, the tempo checked to hold
    in every 32-beat stretch); its grid is the fit through the agreeing beats. Where no tempo holds for
    `min_len` beats (rubato, accelerando), the strict per-beat segmentation takes over for that piece."""
    N = len(t)
    db_idx = np.where(is_db)[0]
    s = int(db_idx[0]) if skip_lead and len(db_idx) and db_idx[0] < 8 else 0
    segs: list[Segment] = []

    def fit(a, n, ftol):
        if n < min_len or a + n > N - 1:
            return None
        return steady_fit(t[a:a + n + 1], snapped[a:a + n + 1], ftol, max_out=max_out,
                          check_tol=tol * min(ftol / tol, check_loose))

    def longest(a, ftol):
        """Longest stretch from beat a one tempo explains: grow x1.5 while it fits, bisect the edge."""
        n, best = min_len, None
        while a + n <= N - 1:
            f = fit(a, n, ftol)
            if f is None:
                break
            best = (n, f)
            if a + n == N - 1:
                return best
            n = min(N - 1 - a, int(n * 1.5) + 1)
        if best is not None:
            lo, hi = best[0], n
            while hi - lo > 1:
                mid = (lo + hi) // 2
                f = fit(a, mid, ftol)
                if f is not None:
                    lo, best = mid, (mid, f)
                else:
                    hi = mid
        return best

    while s < N - 1:
        best = None
        for x in loose:  # the drift limit first; looser only where nothing fits it
            best = longest(s, tol * x)
            if best is not None:
                break
        if best is None:  # no steady stretch here: strict red lines until a steady stretch can start
            win = min(N, s + min_len + 1)
            g = segment_beats(t[s:win], is_db[s:win], tv[s:win], 4, meter_fixed, max(min_beats, fb_min),
                              nice=nice, skip_lead=False)[0]
            if g.max_err_ms > 2.5 * tol:  # forcing fb_min beats would bridge a beat slip: don't
                g = segment_beats(t[s:win], is_db[s:win], tv[s:win], 4, meter_fixed, min_beats,
                                  nice=nice, skip_lead=False)[0]
            g.start_beat += s
            if segs:
                g.time_ms = max(g.time_ms, segs[-1].time_ms + 1)
            segs.append(g)
            s += g.n
            continue
        n, (L, c, k, inl) = best
        # a tempo change is usually let in by a few beats (outliers are tolerated): the line runs from
        # its first to its last `trim_run` confirmed beats in a row that agree within the drift limit;
        # beats before / after that belong to the tempo before / after the change
        good = np.abs(t[s:s + n + 1] - (c + k[:n + 1] * L)) <= 2.5 * tol
        conf = np.nonzero(snapped[s:s + n + 1])[0]
        gc = good[conf]
        runs = [j for j in range(len(conf) - trim_run + 1) if gc[j:j + trim_run].all()]
        start = int(conf[runs[0]]) if runs else 0
        end = int(conf[runs[-1] + trim_run - 1]) if runs else n
        if end - start < min_len // 2:
            start, end = 0, n
        if end < n:
            n = end
        if start > 0:  # strict red lines for the lead-in, then this line from its first agreeing beat
            for g in segment_beats(t[s:s + start + 1], is_db[s:s + start + 1], tv[s:s + start + 1], 4,
                                   meter_fixed, min_beats, nice=nice, skip_lead=False):
                g.start_beat += s
                if segs:
                    g.time_ms = max(g.time_ms, segs[-1].time_ms + 1)
                segs.append(g)
            s, n, k, inl = s + start, n - start, k[start:], inl[start:]
        if s + n < N - 1:
            for cand in range(n, max(min_len // 2 - 1, n - 4), -1):
                if is_db[s + cand]:
                    n = cand
                    break
        tt, kk, ii = t[s:s + n + 1], k[:n + 1], inl[:n + 1]
        if nice:  # a round BPM when it fits as well (click-tracked songs)
            base = np.percentile(np.abs(tt[ii] - (c + kk[ii] * L)), 90)
            for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
                Lc = 60000.0 / (round(60000.0 / L / step) * step)
                cc = float(np.median(tt[ii] - kk[ii] * Lc))
                if np.percentile(np.abs(tt[ii] - (cc + kk[ii] * Lc)), 90) <= max(tol / 2, base + 0.5):
                    L, c = Lc, cc
                    break
        T0 = int(round(c + kk[0] * L))
        if segs:
            T0 = max(T0, segs[-1].time_ms + 1)
        err = float(np.percentile(np.abs(tt[ii] - (c + kk[ii] * L)), 95))
        segs.append(Segment(s, n, T0, L, 0, bool(is_db[s]), round(err, 2)))
        s += n
    assign_meters(segs, db_idx, 4, meter_fixed)
    return segs


def build_segments(t_ms, mask, snapped, tolv, drift, mode, meter_fixed, min_beats, nice, robust=True, steps=False):
    """Islands first; per island a single steady red line (if it fits or is forced),
    otherwise greedy drift segmentation."""
    segs, kinds = [], []
    for n_isl, (a, b) in enumerate(split_islands(t_ms)):
        # unconfirmed beats at an island's edges (model guesses before the music starts / after
        # it stops) would only add stray red lines: start and end on beats a hit confirmed
        if snapped[a:b].sum() >= 4:
            conf = np.nonzero(snapped[a:b])[0]
            a, b = a + int(conf[0]), a + int(conf[-1]) + 1
        if b - a < 4:  # a stray beat or two before / after a long silence is not a section
            continue
        t, m, sn, tv = t_ms[a:b], mask[a:b], snapped[a:b], tolv[a:b]
        lead = n_isl == 0
        got = None
        if mode in ("auto", "steady") and b - a >= 8:
            got = steady_segment(t, sn, m, drift, mode == "steady", lead, 4, meter_fixed)
        kind = "steady"
        if got is None:
            if robust and mode == "auto" and b - a >= 16:
                got = robust_segments(t, m, sn, tv, drift, meter_fixed, min_beats, nice=nice, skip_lead=lead)
            else:
                got = segment_beats(t, m, tv, 4, meter_fixed, min_beats, nice=nice, skip_lead=lead)
            if mode != "live":
                got = merge_steady(got, t, sn, drift)
            kind = "live"
        for g in got:
            g.start_beat += a
        segs += got
        kinds.append(kind)
    return segs, kinds


# --------------------------------------------------------------------------- transient snapping
def onset_env(y: np.ndarray, hop: int):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop, n_fft=1024, n_mels=64,
                                       fmax=16000, center=True)
    t = np.arange(len(env)) * hop / SR
    return env, t


def attack_envelope(y: np.ndarray):
    """~0.5 ms log energy envelope of the high-passed signal, for sample-accurate attack times."""
    from scipy.signal import butter, sosfiltfilt
    hp = sosfiltfilt(butter(2, 60, "highpass", fs=SR, output="sos"), y)
    k = int(0.0005 * SR)
    return np.convolve(hp * hp, np.ones(k) / k, mode="same").astype(np.float32)


def refine_attack(E: np.ndarray, t: float, before: float = 0.012, after: float = 0.010) -> float:
    """Attack time = where energy first reaches -12 dB of the hit's peak. A level threshold
    ignores the faint pre-echo source separation leaves before each hit (a log-slope detector
    locks onto it and comes out several ms early)."""
    a = max(0, int((t - before) * SR))
    b = min(len(E), int((t + after) * SR))
    if b - a < 8:
        return t
    seg = E[a:b]
    pk = int(np.argmax(seg))
    above = np.nonzero(seg[:pk + 1] >= 0.063 * seg[pk])[0]
    return (a + int(above[0])) / SR


class Snapper:
    """Finds the attack of a hit near a given time in one signal (drum stem or full mix)."""

    def __init__(self, y: np.ndarray, hop: int = 64):
        from scipy.ndimage import maximum_filter1d
        self.env, self.et = onset_env(y, hop)
        self.dt = self.et[1] - self.et[0]
        self.ctx = int(0.3 / self.dt)
        self.gfloor = np.percentile(self.env, 90) * 0.02     # tiny global floor
        self.lmax = maximum_filter1d(self.env, size=int(4.0 / self.dt) | 1)  # loudest onset within +/-2 s
        self.E = attack_envelope(y)

    def snap(self, bt: float, win: float, sigma: float = 0.010):
        env, et = self.env, self.et
        lo = np.searchsorted(et, bt - win)
        hi = np.searchsorted(et, bt + win, "right")
        if hi - lo < 3:
            return None
        seg = env[lo:hi]
        w = seg * np.exp(-0.5 * ((et[lo:hi] - bt) / max(sigma, 0.6 * win)) ** 2)
        j = int(np.argmax(w))
        local = env[max(0, lo - self.ctx):hi + self.ctx]
        # prominence is judged against the *local* level, so quiet passages snap as well as loud ones
        if seg[j] < max(2.0 * np.median(local), 0.12 * self.lmax[lo + j], self.gfloor):
            return None
        k = lo + j
        off = 0.0
        if 0 < k < len(env) - 1:  # parabolic sub-frame refinement
            a, b_, c = env[k - 1], env[k], env[k + 1]
            den = a - 2 * b_ + c
            if den < 0:
                off = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return refine_attack(self.E, (k + off) * self.dt)


def snap_beats(beats, snappers, window: float, latency: float):
    """Pass 1: snap each beat near the model's estimate (first snapper that finds a hit wins).
    Pass 2: where the model drifted too far for that, predict the beat from the two snapped
    beats before / after it (local tempo) and snap there; sweeps both ways so it chains through
    quiet passages. Beats that still have no hit are placed at the tempo prediction."""
    b = beats.copy()
    ok = np.zeros(len(b), bool)
    ibi = np.gradient(b) if len(b) > 1 else np.full(len(b), 0.5)

    def try_at(i, t, step):
        win = min(window, 0.22 * step)  # never reach a neighbouring 8th/16th
        for sn in snappers:
            r = sn.snap(t, win)
            if r is not None:
                b[i] = r + latency
                ok[i] = True
                return True
        return False

    for i in range(len(b)):
        try_at(i, b[i], ibi[i])

    def predict(i):
        p = []
        if i >= 2 and ok[i - 1] and ok[i - 2]:
            p.append((2 * b[i - 1] - b[i - 2], b[i - 1] - b[i - 2]))
        if i + 2 < len(b) and ok[i + 1] and ok[i + 2]:
            p.append((2 * b[i + 1] - b[i + 2], b[i + 2] - b[i + 1]))
        if not p:
            return None
        return float(np.mean([x for x, _ in p])), float(np.mean([s for _, s in p]))

    for _ in range(4):
        changed = False
        for order in (range(len(b)), range(len(b) - 1, -1, -1)):
            for i in order:
                if ok[i]:
                    continue
                pr = predict(i)
                if pr and try_at(i, pr[0], pr[1]):
                    changed = True
        if not changed:
            break
    for i in range(len(b)):  # no hit anywhere: trust the local tempo over the model
        if not ok[i]:
            pr = predict(i)
            if pr and abs(b[i] - pr[0]) > 0.008:
                b[i] = pr[0]
    return b, ok


def repair_beats(b, m, sn, snappers, latency, win: int = 9):
    """Fix the wrong single gaps a beat tracker leaves in dense music (each would otherwise become a
    one-beat red line at an absurd BPM):
      1) a run of off-tempo gaps whose total is a whole number of beats (0.9+1.1, 1.5+0.5, four
         1.5-beat gaps = 6 beats, ...) is re-spaced evenly - widened by up to 2 normal-looking gaps
         on either side when that is what makes it add up;
      2) half-beat slips (a lone ~1.5 or ~0.5 gap, and another one later) - the stretch between
         them sits on the off-beat and is moved back half a beat.
    Each repair runs until it finds nothing more, then the other; repaired beats are then snapped
    again, tightly (+/-12 ms), to the hit at their new place."""
    from scipy.ndimage import median_filter
    b, m, sn = b.copy(), m.copy(), sn.copy()
    total = 0

    def gaps():
        ibi = np.diff(b)
        med = median_filter(ibi, size=win, mode="nearest")
        r = ibi / med
        return med, r, np.abs(r - 1) <= 0.08  # a 10% tempo jump for one beat is a wrong beat

    def respace_runs():
        nonlocal b, m, sn, total
        med, r, good = gaps()
        fixes, i = [], 0
        while i < len(r):
            if good[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(r) and not good[j + 1] and j - i < 16:
                j += 1
            L = float(np.median(med[max(0, i - 4):j + 5]))
            best = None
            for lo in range(i, max(-1, i - 3), -1):          # widen left by 0..2 gaps
                for hi in range(j, min(len(r), j + 3)):       # widen right by 0..2 gaps
                    if any(not good[x] for x in range(lo, i)) or any(not good[x] for x in range(j + 1, hi + 1)):
                        continue
                    T = b[hi + 1] - b[lo]
                    n = int(round(T / L))
                    if n < 1 or (hi == lo and n == 1):  # one gap -> one beat changes nothing
                        continue
                    dev = abs(T / n / L - 1)
                    widen = (i - lo) + (hi - j)
                    if dev <= (0.10 if widen == 0 else 0.06) and (best is None or (widen, dev) < best[:2]):
                        best = (widen, dev, lo, hi, n)
            if best:
                fixes.append(best[2:])
            i = j + 1
        if not fixes:
            return False
        keep = np.ones(len(b), bool)
        add_b = []
        for lo, hi, n in fixes:
            keep[lo + 1:hi + 1] = False
            add_b.append(b[lo] + (b[hi + 1] - b[lo]) * np.arange(1, n) / n)
            total += hi - lo
        z = [np.zeros(len(x), bool) for x in add_b]
        b = np.concatenate([b[keep]] + add_b)
        m = np.concatenate([m[keep]] + z)
        sn = np.concatenate([sn[keep]] + z)
        o = np.argsort(b)
        b, m, sn = b[o], m[o], sn[o]
        return True

    def fix_slips():
        nonlocal b, sn, total
        med, r, good = gaps()
        slips = [i for i in range(len(r)) if not good[i] and (abs(r[i] - 1.5) < 0.15 or abs(r[i] - 0.5) < 0.15)]
        shifted, q = False, 0
        while q + 1 < len(slips):
            i, j = slips[q], slips[q + 1]
            if j - i <= 96:
                b[i + 1:j + 1] -= (r[i] - 1.0) * med[i]  # 1.5 -> half a beat earlier, 0.5 -> later
                sn[i + 1:j + 1] = False
                total += j - i
                shifted = True
                q += 2
            else:
                q += 1
        return shifted

    for _ in range(4):
        if len(b) < 10:
            break
        changed = False
        for _ in range(10):
            if not respace_runs():
                break
            changed = True
        if fix_slips():
            changed = True
            o = np.argsort(b)
            b, m, sn = b[o], m[o], sn[o]
        if not changed:
            break
    if total and snappers:  # repaired beats: snap tightly to a hit at their new place
        for k in np.nonzero(~sn)[0]:
            for s in snappers:
                t = s.snap(b[k], 0.012)
                if t is not None:
                    b[k], sn[k] = t + latency, True
                    break
        o = np.argsort(b)
        b, m, sn = b[o], m[o], sn[o]
    return b, m, sn, total


def main_bpm(beats_ms: np.ndarray, snapped: np.ndarray) -> float:
    """The song's general BPM: the tempo the song spends most of its TIME at (time-weighted mode of the
    local tempo between confirmed beats), refined as the weighted median of tempos within 4% of it."""
    from scipy.ndimage import median_filter, gaussian_filter1d
    ibi = np.diff(beats_ms)
    if len(ibi) < 8:
        return 60000.0 / float(np.median(ibi)) if len(ibi) else 0.0
    use = snapped[1:] & snapped[:-1]
    if use.sum() < 8:
        use = np.ones(len(ibi), bool)
    loc = median_filter(ibi, size=9, mode="nearest")
    x, w = 60000.0 / loc[use], ibi[use]
    bins = np.arange(30.0, 600.0, 0.5)
    h, _ = np.histogram(x, bins, weights=w)
    mode = float(bins[int(np.argmax(gaussian_filter1d(h, 3)))] + 0.25)
    sel = np.abs(x / mode - 1) < 0.04
    if sel.sum() >= 4:
        o = np.argsort(x[sel])
        cw = np.cumsum(w[sel][o])
        mode = float(x[sel][o][np.searchsorted(cw, cw[-1] / 2)])
    return mode


def baseline_clamp(segs, base_bpm: float, tol: float = 0.08, short: int = 8):
    """Spikes: a short red line (or a run of up to 3, each <= `short` beats) whose BPM is more than `tol`
    off, while the red lines right before and after it agree with each other. That is a wrong beat (an
    off-beat hop, a beat that landed early), not music: it gets the tempo of its neighbours. Gradual
    changes (drift, ritardando) never look like this - their neighbours differ step by step - and long
    red lines are never touched, so real tempo changes survive. At the song's edges, where one neighbour
    is missing, the other must agree with the song's main BPM (`base_bpm`)."""
    fixed, changed = 0, True
    while changed:
        changed = False
        for L in (1, 2, 3):
            for i in range(len(segs) - L + 1):
                run = segs[i:i + L]
                if any(g.n > short for g in run):
                    continue
                prev = segs[i - 1] if i > 0 else None
                nxt = segs[i + L] if i + L < len(segs) else None
                refs = [x.bpm for x in (prev, nxt) if x is not None]
                if not refs:
                    continue
                if len(refs) == 2 and abs(refs[0] / refs[1] - 1) > tol:
                    continue  # tempo is changing here
                if len(refs) == 1 and base_bpm > 0 and abs(refs[0] / base_bpm - 1) > 0.15:
                    continue
                ref = float(np.mean(refs))
                lim = tol * 0.75 if L == 1 and run[0].n <= 2 else tol  # a lone 1-2 beat line: 6%
                if all(abs(g.bpm / ref - 1) > lim for g in run):
                    for g in run:
                        g.beat_len = 60000.0 / ref
                    fixed += L
                    changed = True
    return fixed


def tempo_check(segs, env, et, main: float, dur_ms: float, dev: float = 0.04, keep_ratio: float = 1.0,
                join_ms: float = 3000.0):
    """Red lines whose BPM is more than `dev` off the song's main BPM must prove it against the drum audio.
    Neighbouring off-tempo red lines (less than `join_ms` apart, together with any red lines between them)
    are tested as ONE stretch: the grid they make is scored (average drum-onset strength at its beats,
    +/-8 ms) against a single grid at the main BPM fitted over the same stretch (tempo +/-1.5%, start
    +/-15 ms). If the main-BPM grid fits the drums at least `keep_ratio` as well, the whole stretch becomes
    one red line at that tempo - the odd tempos came from wrong beats. A real tempo change (a slow part)
    fits its own tempo far better and is kept."""
    from scipy.ndimage import maximum_filter1d
    if main <= 0 or len(segs) == 0:
        return 0
    dt = et[1] - et[0]
    emax = maximum_filter1d(env, size=int(0.016 / dt) | 1)

    def pts(T0, L, T1):
        return np.arange(T0, T1 - 0.5 * L, L) / 1000.0

    def score(t):
        if len(t) < 3:
            return None
        k = np.clip(np.round(t / dt).astype(int), 0, len(emax) - 1)
        return float(emax[k].mean())

    def end_of(i):
        return segs[i + 1].time_ms if i + 1 < len(segs) else min(dur_ms, segs[i].time_ms + segs[i].beat_len * max(segs[i].n, 1))

    off = [i for i, g in enumerate(segs) if abs(g.bpm / main - 1) > dev]
    clusters, cur = [], []
    for i in off:
        if cur and segs[i].time_ms - end_of(cur[-1]) > join_ms:
            clusters.append(cur)
            cur = []
        cur.append(i)
    if cur:
        clusters.append(cur)

    fixed = 0
    for cl in reversed(clusters):  # from the end, so indices before stay valid when lines are joined
        a, b = cl[0], cl[-1]
        T0, T1 = segs[a].time_ms, end_of(b)
        own = score(np.concatenate([pts(segs[i].time_ms, segs[i].beat_len, end_of(i)) for i in range(a, b + 1)]))
        if own is None or own <= 0:
            continue
        best = None
        for f in np.linspace(0.985, 1.015, 31):
            L = 60000.0 / (main * f)
            for sh in range(-15, 16):
                sc = score(pts(T0 + sh, L, T1))
                if sc is not None and (best is None or sc > best[0]):
                    best = (sc, L, sh)
        if best and best[0] >= keep_ratio * own:
            g = segs[a]
            T = T0 + best[2]
            if a > 0:
                T = max(T, segs[a - 1].time_ms + 1)
            n = sum(segs[i].n for i in range(a, b + 1))
            segs[a:b + 1] = [Segment(g.start_beat, n, int(round(T)), best[1], g.meter, g.on_downbeat, g.max_err_ms)]
            fixed += b - a + 1
    return fixed


# --------------------------------------------------------------------------- segmentation
@dataclass
class Segment:
    start_beat: int     # index into the beat array
    n: int              # beats covered until next red line
    time_ms: int        # red line time (integer ms)
    beat_len: float     # ms per beat
    meter: int
    on_downbeat: bool
    max_err_ms: float

    @property
    def bpm(self) -> float:
        return 60000.0 / self.beat_len


def _fit(t, s, n, T0, tv):
    k = np.arange(1, n + 1, dtype=float)
    w = 1.0 / tv[s + 1:s + n + 1] ** 2          # confident (snapped) beats weigh more
    y = t[s + 1:s + n + 1] - T0
    L = float((w * k) @ y / ((w * k) @ k))
    return L, _err(t, s, n, T0, L, tv)


def _err(t, s, n, T0, L, tv):
    """Worst beat error relative to its tolerance (<= 1 means the red line fits)."""
    k = np.arange(0, n + 1, dtype=float)
    return float(np.max(np.abs(T0 + k * L - t[s:s + n + 1]) / tv[s:s + n + 1]))


def _raw_err(t, s, n, T0, L):
    k = np.arange(0, n + 1, dtype=float)
    return float(np.max(np.abs(T0 + k * L - t[s:s + n + 1])))


def _nice_beat_len(t, s, n, T0, L, tv):
    bpm = 60000.0 / L
    for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
        Lr = 60000.0 / (round(bpm / step) * step)
        if _err(t, s, n, T0, Lr, tv) <= 1:
            return Lr
    return None


def segment_beats(t_ms, is_db, tolv, meter_default, meter_fixed, min_beats, lookahead=6, nice=True, skip_lead=True):
    """tolv: per-beat tolerance in ms (unsnapped beats get a looser one)."""
    N = len(t_ms)
    t = t_ms.astype(float)
    tv = np.asarray(tolv, float)
    db_idx = np.where(is_db)[0]
    # start on the first downbeat if it is close to the start
    s = int(db_idx[0]) if skip_lead and len(db_idx) and db_idx[0] < 8 else 0
    T0 = int(round(t[s]))
    segs: list[Segment] = []
    while s < N - 1:
        best_n, fails, n = 1, 0, 1
        while s + n < N:
            _, e = _fit(t, s, n, T0, tv)
            if e <= 1:
                best_n, fails = n, 0
            else:
                fails += 1
                if fails > lookahead:
                    break
            n += 1
        n = max(best_n, min(min_beats, N - 1 - s))
        if s + n < N - 1:  # prefer ending on a downbeat (keeps barlines aligned)
            for cand in range(n, max(0, n - 8), -1):
                if is_db[s + cand] and _fit(t, s, cand, T0, tv)[1] <= 1:
                    n = cand
                    break
        L, e = _fit(t, s, n, T0, tv)
        Ln = _nice_beat_len(t, s, n, T0, L, tv) if nice else None
        if Ln is not None:
            L = Ln
            T1 = int(round(T0 + n * L))
        else:
            T1 = int(round(T0 + n * L))
            L = (T1 - T0) / n  # gapless endpoint math
        segs.append(Segment(s, n, T0, L, 0, bool(is_db[s]), round(_raw_err(t, s, n, T0, L), 2)))
        s, T0 = s + n, T1
    # last segment covers the tail; extend n to 0 already handled
    # meters from downbeat spacing
    assign_meters(segs, db_idx, meter_default, meter_fixed)
    return segs


def assign_meters(segs, db_idx, meter_default, meter_fixed):
    """Meter per red line = majority vote of beats between downbeats inside it."""
    prev = meter_default
    for g in segs:
        if meter_fixed:
            g.meter = meter_fixed
            continue
        d = db_idx[(db_idx >= g.start_beat) & (db_idx <= g.start_beat + g.n)]
        bars = np.diff(d)
        bars = bars[(bars >= 2) & (bars <= 9)]
        g.meter = int(np.bincount(bars).argmax()) if len(bars) else prev
        prev = g.meter


def grid_times(segs: list[Segment], end_ms: float):
    """All metronome beat times implied by the red lines (+ barline flags)."""
    out = []
    for i, g in enumerate(segs):
        stop = segs[i + 1].time_ms if i + 1 < len(segs) else end_ms
        k = 0
        while True:
            tm = g.time_ms + k * g.beat_len
            if tm >= stop - 0.5:
                break
            out.append((tm, k % g.meter == 0))
            k += 1
    return out


# --------------------------------------------------------------------------- outputs
def osu_lines(segs, offset, sampleset, volume, sync=0.0):
    lines = []
    for g in segs:
        eff = 0 if g.on_downbeat else 8
        lines.append(f"{int(round(g.time_ms + offset + sync))},{g.beat_len:.12g},{g.meter},{sampleset},0,{volume},1,{eff}")
    return lines


def write_into_osu(osu: Path, red: list[str], inplace: bool = True, backup_dir: Path | None = None) -> Path:
    """Replace red lines, keep green lines. In-place writes back up the original first."""
    text = osu.read_text(encoding="utf-8-sig").splitlines()
    out, in_tp, kept = [], False, []
    for line in text:
        st = line.strip()
        if st.startswith("[") and st.endswith("]"):
            if in_tp:
                out.extend(_merge_tp(red, kept))
                out.append("")
            in_tp = st == "[TimingPoints]"
            out.append(line)
            continue
        if in_tp:
            parts = st.split(",")
            if len(parts) >= 7 and parts[6].strip() == "0":
                kept.append(st)
            continue
        out.append(line)
    if in_tp:
        out.extend(_merge_tp(red, kept))
    if inplace:
        import time
        bdir = backup_dir or osu.parent
        bdir.mkdir(parents=True, exist_ok=True)
        bak = bdir / f"{osu.name}.{time.strftime('%Y%m%d-%H%M%S')}.bak"
        shutil.copy2(osu, bak)
        print(f"[osu] backup: {bak}")
        dst = osu
    else:
        dst = (backup_dir.parent if backup_dir else osu.parent) / (osu.stem + ".autotimed.osu")
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dst


def _merge_tp(red, green):
    allp = [(float(l.split(",")[0]), 0, l) for l in red] + [(float(l.split(",")[0]), 1, l) for l in green]
    return [l for _, _, l in sorted(allp)]


def write_sm(path: Path, segs, music: Path, offset_ms: int):
    import os
    try:
        music_name = os.path.relpath(music, path.parent)
    except ValueError:  # different drive
        music_name = str(music)
    t0 = (segs[0].time_ms + offset_ms) / 1000.0
    bpms, sigs, beat = [], [], 0.0
    for i, g in enumerate(segs):
        bpms.append(f"{beat:.6f}={g.bpm:.6f}")
        sigs.append(f"{beat:.6f}={g.meter}=4")
        if i + 1 < len(segs):  # islands leave fractional gaps, so count beats by time
            beat += (segs[i + 1].time_ms - g.time_ms) / g.beat_len
    path.write_text(
        "#TITLE:{0};\n#MUSIC:{1};\n#OFFSET:{2:.6f};\n#BPMS:{3};\n#STOPS:;\n#TIMESIGNATURES:{4};\n".format(
            Path(music).stem, music_name.replace("\\", "/"), -t0, ",\n".join(bpms), ",\n".join(sigs)),
        encoding="utf-8")


def write_preview(path: Path, mix: np.ndarray, grid, offset_ms: int):
    y = 0.5 * mix.copy()
    n = int(0.03 * SR)
    tt = np.arange(n) / SR
    env = np.exp(-tt * 150)
    hi = 0.6 * np.sin(2 * np.pi * 1760 * tt) * env
    lo = 0.45 * np.sin(2 * np.pi * 1100 * tt) * env
    for tm, bar in grid:
        i = int(round((tm + offset_ms) / 1000 * SR))
        if 0 <= i < len(y):
            c = hi if bar else lo
            j = min(len(y), i + n)
            y[i:j] += c[: j - i]
    sf.write(str(path), np.clip(y, -1, 1), SR, format="FLAC")


# --------------------------------------------------------------------------- saved timings
# Bump when the timing algorithm changes, so old saved timings aren't reused with new code.
TIMING_VERSION = "2026-12-06a"
# --speed auto: use half-speed tracking when it needs < 85% of the red lines per minute and its share
# of beats snapped to a drum hit drops by < 0.12 (tuned on 8 owner maps + 14 bench maps + 3 synthetic tracks)
HALF_LPM_RATIO, HALF_SNAP_DROP = 0.85, 0.12
TRACK_PAD_S = 0.0  # silence put in front of the song for the beat tracker (2 s: guide's cold-start fix;
                   # benchmarked: Native Construct +20 but Painkiller -9, Lorna Shore -11 -> off by default)
CONF_LOW = 0.65  # radar: runs of 6+ beats under this tracker confidence are flagged
BPM_JUMP = 0.18  # radar: tempo change between two longer red lines worth a look (guide v5)
# settings that change the timing itself; offset / osu! sync / BPM fix / sampleset are applied on top
TIMING_SETTINGS = ("drift", "mode", "meter", "no_octave_fix", "no_intro_fix", "silence_db", "min_seg_beats", "no_demucs",
                   "track_on", "no_snap", "snap_window", "snap_latency", "no_clean", "exact_bpm", "checkpoint",
                   "strict_lines", "mp3_to_ogg", "speed", "metal_filter", "track_pad", "select", "no_double_speed",
                   "no_dsp_fallback", "no_demucs_bypass", "blend", "sel_window", "sel_w_ai", "dsp_conf", "steps", "sel_bonus", "steps_tol", "steps_out")
STEPS_DEFAULT = True
STEPS_TOL = 0.8  # step merge: running error limit = 1.5 x this x drift (1.0 merged a drifting synthetic section)
SELECT_DEFAULT = "song"


def audio_hash(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_file(src: Path, a, root: Path) -> tuple[Path, dict]:
    """Where this song's timing for these settings is saved: <output root>/.timings/<audio>_<settings>.json"""
    settings = {k: getattr(a, k) for k in TIMING_SETTINGS}
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in settings.items()}
    settings["checkpoint"] = checkpoint_id(a.checkpoint)
    sig = hashlib.sha1(json.dumps([TIMING_VERSION, settings], sort_keys=True).encode()).hexdigest()[:10]
    return root / ".timings" / f"{audio_hash(src)[:16]}_{sig}.json", settings


def load_saved_timing(path: Path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        segs = [Segment(**{k: v for k, v in g.items() if k != "bpm"}) for g in d["segments"]]
        arr = lambda k, t=float: np.array(d[k], dtype=t)
        return d, segs, d["sections"], arr("raw_beats_s"), arr("beats_s"), arr("downbeat", bool), arr("snapped", bool)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_timing(path: Path, src: Path, settings: dict, segs, kinds, raw, beats, mask, snapped, level=1.0,
                conf=None, conf_dt=0.02):
    import time
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "song": src.name, "folder": src.parent.name, "created": time.strftime("%Y-%m-%d %H:%M"),
        "timing_version": TIMING_VERSION, "settings": settings, "sections": kinds, "level": level,
        "segments": [asdict(g) for g in segs],
        "raw_beats_s": raw.round(5).tolist(), "beats_s": beats.round(5).tolist(),
        "downbeat": mask.tolist(), "snapped": snapped.tolist(),
        "conf": None if conf is None else np.round(conf, 2).tolist(), "conf_dt": conf_dt,
    }), encoding="utf-8")


# --------------------------------------------------------------------------- new beatmaps
def default_songs_dir() -> Path | None:
    import os
    p = Path(os.path.expandvars(r"%LOCALAPPDATA%")) / "osu!" / "Songs"
    return p if p.is_dir() else None


def safe_name(s: str) -> str:
    s = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in s).strip().rstrip(".")
    return s[:150] or "untitled"


def read_osu_metadata(osu: Path) -> dict:
    meta, sec = {}, None
    for line in osu.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            sec = s
            continue
        if sec in ("[General]", "[Metadata]", "[Difficulty]") and ":" in s:
            k, v = s.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def guess_metadata(audio: Path) -> dict:
    """Artist / Title / Creator / Source / Tags for a song: from a beatmap next to it, else from the
    file's tags, else from its file name. Also reports the beatmap folder and background, if any."""
    out = {"Artist": "", "Title": "", "Creator": "", "Source": "", "Tags": "", "folder": None, "bg": None,
           "Mode": None, "CircleSize": None, "HPDrainRate": None, "OverallDifficulty": None}
    osus = sorted(audio.parent.glob("*.osu"))
    if osus:
        out["folder"] = str(audio.parent)
        mine = [o for o in osus if read_osu_metadata(o).get("AudioFilename", "") == audio.name] or osus
        m = read_osu_metadata(mine[0])
        for k in ("Artist", "Title", "Creator", "Source", "Tags", "Mode", "CircleSize", "HPDrainRate",
                  "OverallDifficulty"):
            out[k] = m.get(k) or out[k]
        for line in mine[0].read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            if line.startswith("0,0,\""):
                bg = audio.parent / line.split('"')[1]
                if bg.is_file():
                    out["bg"] = str(bg)
                break
    if not out["bg"]:
        imgs = [p for p in audio.parent.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if imgs:
            out["bg"] = str(max(imgs, key=lambda p: p.stat().st_size))
    if not out["Title"]:
        try:
            probe = Path(ffmpeg_exe()).with_name("ffprobe.exe")
            r = subprocess.run([str(probe), "-v", "error", "-show_entries", "format_tags=artist,title",
                                "-of", "json", str(audio)], capture_output=True, text=True, encoding="utf-8")
            tags = {k.lower(): v for k, v in json.loads(r.stdout or "{}").get("format", {}).get("tags", {}).items()}
            out["Artist"], out["Title"] = tags.get("artist", ""), tags.get("title", "")
        except Exception:
            pass
    if not out["Title"] or out["Title"].lower() in ("audio", "song", "music"):
        stem = audio.stem
        if out["folder"] and stem.lower().startswith(("audio", "song", "music")):
            import re  # beatmap folders are named "123456 Artist - Title"
            stem = re.sub(r"^(beatmap-\d+-|\d+\s+)", "", audio.parent.name)
        if " - " in stem:
            out["Artist"], out["Title"] = stem.split(" - ", 1)
        else:
            out["Title"] = stem
    return out


def create_beatmap(audio: Path, timing_points: list[str], meta: dict, songs_dir: Path | None = None,
                   folder: Path | None = None, bg: Path | None = None, mode: int = 3, keys: int = 4,
                   hp: float = 8, od: float = 8, sampleset: str = "Soft") -> Path:
    """Write a new .osu with the given red lines. folder=None: make a new beatmap folder in songs_dir
    (audio and background are copied in); otherwise add the difficulty to that folder.
    Never overwrites: existing folder / file names get a number added."""
    artist, title = meta.get("Artist", "").strip(), meta.get("Title", "").strip() or audio.stem
    creator, version = meta.get("Creator", "").strip(), meta.get("Version", "").strip() or "Timing"
    if folder is None:
        if songs_dir is None or not Path(songs_dir).is_dir():
            raise ValueError("osu! Songs folder not found - choose it first")
        base = safe_name(f"{artist} - {title}" if artist else title)
        folder, i = Path(songs_dir) / base, 2
        while folder.exists():
            folder, i = Path(songs_dir) / f"{base} ({i})", i + 1
        folder.mkdir(parents=True)
    folder = Path(folder)
    if audio.parent.resolve() == folder.resolve():
        audio_name = audio.name
    else:  # copy the song in (never replace a different file of the same name)
        audio_name = "audio" + audio.suffix.lower()
        j = 2
        while (folder / audio_name).exists() and audio_hash(folder / audio_name) != audio_hash(audio):
            audio_name, j = f"audio{j}{audio.suffix.lower()}", j + 1
        if not (folder / audio_name).exists():
            shutil.copy2(audio, folder / audio_name)
    bg_name = ""
    if bg and Path(bg).is_file():
        bg = Path(bg)
        if bg.parent.resolve() == folder.resolve():
            bg_name = bg.name
        else:
            bg_name = "bg" + bg.suffix.lower()
            j = 2
            while (folder / bg_name).exists() and audio_hash(folder / bg_name) != audio_hash(bg):
                bg_name, j = f"bg{j}{bg.suffix.lower()}", j + 1
            if not (folder / bg_name).exists():
                shutil.copy2(bg, folder / bg_name)
    v, j = version, 2
    while (folder / safe_name(f"{artist} - {title} ({creator}) [{v}].osu")).exists():
        v, j = f"{version} {j}", j + 1
    osu = folder / safe_name(f"{artist} - {title} ({creator}) [{v}].osu")
    cs = keys if mode == 3 else 4
    text = f"""osu file format v14

[General]
AudioFilename: {audio_name}
AudioLeadIn: 0
PreviewTime: -1
Countdown: 0
SampleSet: {sampleset}
StackLeniency: 0.7
Mode: {mode}
LetterboxInBreaks: 0
SpecialStyle: 0
WidescreenStoryboard: 0

[Editor]
DistanceSpacing: 1
BeatDivisor: 4
GridSize: 32
TimelineZoom: 2

[Metadata]
Title:{title}
TitleUnicode:{title}
Artist:{artist}
ArtistUnicode:{artist}
Creator:{creator}
Version:{v}
Source:{meta.get("Source", "")}
Tags:{meta.get("Tags", "")}
BeatmapID:0
BeatmapSetID:-1

[Difficulty]
HPDrainRate:{hp:g}
CircleSize:{cs:g}
OverallDifficulty:{od:g}
ApproachRate:5
SliderMultiplier:1.4
SliderTickRate:1

[Events]
//Background and Video events
{f'0,0,"{bg_name}",0,0' if bg_name else ''}
//Break Periods
//Storyboard Layer 0 (Background)
//Storyboard Layer 1 (Fail)
//Storyboard Layer 2 (Pass)
//Storyboard Layer 3 (Foreground)
//Storyboard Layer 4 (Overlay)
//Storyboard Sound Samples

[TimingPoints]
{chr(10).join(timing_points)}


[HitObjects]
"""
    osu.write_text(text.replace("\n\n//Break", "\n//Break") if not bg_name else text, encoding="utf-8")
    return osu


# --------------------------------------------------------------------------- main
def grid_points(segs, dur_ms: float, mult: float = 1.0) -> np.ndarray:
    """Every beat (ms) of the red lines' grid, with the BPM multiplied by `mult`."""
    out = []
    for i, g in enumerate(segs):
        stop = segs[i + 1].time_ms if i + 1 < len(segs) else dur_ms
        L = g.beat_len / mult
        out.append(np.arange(g.time_ms, stop - 0.5 * L, L))
    return np.concatenate(out) if out else np.zeros(0)


def grid_fit(pts_ms: np.ndarray, env: np.ndarray, et: np.ndarray, lo: float, hi: float) -> float:
    """How well a grid sits on the drums between lo and hi (ms): mean drum-onset strength at its beats
    (+/-8 ms), relative to the song's typical onset strength."""
    from scipy.ndimage import maximum_filter1d
    dt = et[1] - et[0]
    emax = maximum_filter1d(env, size=int(0.016 / dt) | 1)
    p = pts_ms[(pts_ms >= lo) & (pts_ms <= hi)]
    if len(p) < 8:
        return 0.0
    k = np.clip(np.round(p / 1000 / dt).astype(int), 0, len(emax) - 1)
    return float(emax[k].mean() / (np.mean(env) + 1e-9))


def time_beats(beats, mask, mix, drums, snappers, ref_sn, a, dur, quiet=False):
    """Tracked beats -> red lines: silence gate, clean-up, octave fix, snap, repair, red lines, main-BPM
    baseline and drum check. Returns (segs, kinds, beats, mask, snapped, main BPM)."""
    log = (lambda *x, **k: None) if quiet else print
    progress(72, "Cleaning beats")
    beats, mask, gated = silence_gate(beats, mask, mix, a.silence_db)
    if gated:
        log(f"[gate] dropped {gated} beats in silence (< {a.silence_db:g} dB)")
    if not a.no_clean:
        n0 = len(beats)
        beats, mask = clean_beats(beats, mask)
        if len(beats) != n0:
            log(f"[clean] {n0} -> {len(beats)} beats (missed/extra beats fixed)")
    if not a.no_octave_fix:
        beats, mask, ch = octave_fix(beats, mask)
        if ch:
            log(f"[octave] folded {ch} beats of a half/double-time section back to the main tempo")
    if not a.no_intro_fix:
        n0 = len(beats)
        beats, mask, nbf = backfill_intro(beats, mask, snappers[-1].env, snappers[-1].et,
                                          audio_start_ms(mix) / 1000.0)
        if nbf:
            log(f"[intro] the beats started late: {nbf} beats filled in back to {beats[0]:.2f} s "
                f"at the first beats' tempo ({len(beats) - n0:+d} overall)")
    # BPM fix (x2 / x0.5) is applied to the finished red lines, not to the beats: inserting guessed
    # half-way beats before snapping lets each one grab a neighbouring hit and wrecks the timing

    snapped = np.zeros(len(beats), bool)
    if not a.no_snap:
        progress(80, "Snapping to transients")
        # drum stem first (clean even when quiet), full mix where the stem has no hit
        beats, snapped = snap_beats(beats, snappers, a.snap_window / 1000, a.snap_latency / 1000)
        o = np.argsort(beats)
        beats, mask, snapped = beats[o], mask[o], snapped[o]
        if not a.no_clean:  # snapping can expose doubled beats; repair once more
            n0 = len(beats)
            beats, mask, snapped = clean_beats(beats, mask, sn=snapped)
            if len(beats) != n0:
                log(f"[clean] after snapping: {n0} -> {len(beats)} beats")
        if not a.no_clean:
            beats, mask, snapped, nrep = repair_beats(beats, mask, snapped, snappers, a.snap_latency / 1000)
            if nrep:
                log(f"[repair] fixed {nrep} wrong beat gaps (would have been odd-BPM red lines)")
        log(f"[snap] {snapped.sum()}/{len(beats)} beats snapped to transients")

    progress(88, "Building red lines")
    t_ms = beats * 1000.0
    tolv = np.where(snapped | a.no_snap, a.drift, max(3 * a.drift, 15.0))
    segs, kinds = build_segments(t_ms, mask, snapped, tolv, a.drift, a.mode, a.meter,
                                 a.min_seg_beats, nice=not a.exact_bpm, robust=not a.strict_lines)
    log(f"[tempo] {len(kinds)} section(s): " + ", ".join(kinds))
    song_bpm = main_bpm(t_ms, snapped)
    nfix = baseline_clamp(segs, song_bpm)
    if nfix:
        log(f"[tempo] {nfix} short red line(s) were off the song's tempo there - set to it")
    nchk = tempo_check(segs, ref_sn.env, ref_sn.et, song_bpm, dur * 1000)
    if nchk:
        log(f"[tempo] {nchk} red line(s) off the main BPM didn't match the drums - joined at the main BPM")
    if not a.no_intro_fix and len(segs):
        t0 = segs[0].time_ms
        nst = intro_steady(segs, t_ms, snapped, a.drift)
        if nst:
            log(f"[intro] {nst} short red lines at the start follow one tempo - joined into one "
                f"({segs[0].bpm:.2f} BPM until {segs[1].time_ms / 1000:.1f} s)")
        nin = intro_fix(segs, t_ms, snapped, audio_start_ms(mix), a.drift)
        if nin:
            log(f"[intro] unclear beginning: {nin} red line(s) replaced by the first solid section's tempo "
                f"({segs[0].bpm:.2f} BPM) carried back to {segs[0].time_ms / 1000:.2f} s (was {t0 / 1000:.2f} s)")
    return segs, kinds, beats, mask, snapped, song_bpm


def beat_confidence(beats_s, conf, conf_dt: float) -> np.ndarray:
    """The tracker's confidence at each beat: highest frame probability within +-2 frames."""
    if conf is None or not len(conf) or not len(beats_s):
        return np.ones(len(beats_s))
    fr = np.round(np.asarray(beats_s) / conf_dt).astype(int)
    return np.array([float(conf[max(0, f - 2):f + 3].max()) if 0 <= f < len(conf) else 0.0 for f in fr])


def check_spots(segs, beats_s, snapped, main: float, drift: float, shift_ms: float, limit: int = 40,
                conf=None, conf_dt: float = 0.02):
    """Uncertainty radar: places worth checking by ear in the editor (osu! times, merged within 2 s)."""
    spots = []
    if len(segs) and len(beats_s) and beats_s[0] * 1000 > segs[0].time_ms + 4 * segs[0].beat_len:
        spots.append((segs[0].time_ms, f"unclear start: timed with the first clear section's tempo "
                                       f"(no clear beat until {beats_s[0]:.1f} s)"))
    if conf is not None:
        # Beat This! only reports a beat above 0.5; clear sections sit at 0.9-1.0, hard ones at 0.55-0.65
        cb = beat_confidence(beats_s, conf, conf_dt)
        run = 0
        for i, low in enumerate(list(cb < CONF_LOW) + [False]):
            if low:
                run += 1
                continue
            if run >= 6:
                spots.append((beats_s[i - run] * 1000, f"beat tracker unsure for {run} beats "
                                                       f"(confidence {np.median(cb[i - run:i]):.2f})"))
            run = 0
    for i, g in enumerate(segs):
        # guide v5: an abrupt tempo jump (> 18%) between two longer red lines - real or a wrong count
        if i and g.n > 8 and segs[i - 1].n > 8 and abs(g.bpm / segs[i - 1].bpm - 1) > BPM_JUMP:
            spots.append((g.time_ms, f"tempo jumps {segs[i - 1].bpm:.1f} -> {g.bpm:.1f} BPM"))
        if main > 0 and g.n <= 8 and abs(g.bpm / main - 1) > 0.04:
            spots.append((g.time_ms, f"short red line at {g.bpm:.1f} BPM (song is ~{main:.1f})"))
        elif g.max_err_ms > drift + 0.5:
            spots.append((g.time_ms, f"beats up to {g.max_err_ms:.0f} ms off this red line"))
    run = 0
    for i, ok in enumerate(list(snapped) + [True]):
        if not ok:
            run += 1
            continue
        if run >= 4:
            spots.append((beats_s[i - run] * 1000, f"{run} beats in a row with no drum hit (guessed)"))
        run = 0
    spots.sort()
    out = []
    for t, why in spots:
        if out and t - out[-1][0] < 2000:
            if why not in out[-1][1]:
                out[-1] = (out[-1][0], out[-1][1] + "; " + why)
            continue
        out.append((t, why))
    return [{"time_ms": int(round(t + shift_ms)), "reason": why} for t, why in out[:limit]]


def progress(pct: float, msg: str) -> None:
    """Machine-readable progress line for the GUI."""
    print(f"@@progress {pct:.0f} {msg}", flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description="Automatic variable-tempo osu!/StepMania timing.")
    ap.add_argument("audio", type=Path)
    ap.add_argument("--drift", type=float, default=6.0, help="max beat error per red line in ms (default 6)")
    ap.add_argument("--offset", type=int, default=0, help="shift all red lines by N ms")
    ap.add_argument("--osu-sync", type=float, default=-20.0,
                    help="osu! plays hits ~20 ms earlier than they sit in the decoded audio (measured on 60 "
                         "human-timed maps); applied to the osu! red lines only (default -20)")
    ap.add_argument("--out", type=Path, help="exact output folder for this song")
    ap.add_argument("--out-root", type=Path, help="output root; each song gets a subfolder "
                    "(default: Documents\\AutoTimer Output)")
    ap.add_argument("--next-to-song", action="store_true", help="old behaviour: write outputs next to the song")
    ap.add_argument("--osu", type=Path, help="write the red lines into this .osu (backs it up to .bak, keeps green lines)")
    ap.add_argument("--into", type=Path, help="like --osu but writes <name>.autotimed.osu instead of editing in place")
    ap.add_argument("--mode", choices=["auto", "live", "steady"], default="auto",
                    help="auto = one red line if the song is click-tracked, else drift splitting")
    ap.add_argument("--force-live", action="store_true", help="same as --mode live")
    ap.add_argument("--meter", type=int, default=0, help="force a meter (default: auto from downbeats)")
    ap.add_argument("--tempo-mult", type=float, default=1, choices=[0.5, 0.75, 1, 1.5, 2],
                    help="fix the beat level globally: 2 / 0.5 = double / half time, 1.5 / 0.75 = 3 beats per 2 / per 4 "
                         "(the tracker counted a dotted / triplet pulse)")
    ap.add_argument("--no-octave-fix", action="store_true", help="allow sections at 2x / 0.5x the main tempo")
    ap.add_argument("--no-intro-fix", action="store_true",
                    help="don't carry the first solid section's tempo back over an unclear intro")
    ap.add_argument("--silence-db", type=float, default=-45.0, help="drop beats quieter than this (default -45 dB)")
    ap.add_argument("--min-seg-beats", type=int, default=1, help="never make a red line shorter than this many beats")
    ap.add_argument("--no-demucs", action="store_true", help="skip drum separation (faster, less robust)")
    ap.add_argument("--track-on", choices=["auto", "drums", "mix"], default="auto",
                    help="auto = adaptive drum/mix blend; drums = drum stem with mix filling gaps")
    ap.add_argument("--speed", choices=["auto", "half", "normal"], default="auto",
                    help="auto (default): track beats at normal speed and on the song slowed to 0.5x, and keep "
                         "the half-speed result when it times the song with clearly fewer red lines; "
                         "half / normal: force one")
    ap.add_argument("--select", choices=["song", "window"], default=SELECT_DEFAULT,
                    help="song: one tracking for the whole song (--speed); window: guide v5 - per 4 s window keep the "
                         "tracking (normal / half / double speed) that scores best on confidence + real drum hits")
    ap.add_argument("--no-double-speed", action="store_true",
                    help="don't also track the song at 2x speed (guide v5's pass for slow 35-70 BPM parts)")
    ap.add_argument("--no-dsp-fallback", action="store_true",
                    help="--select window: never let the zero-AI librosa beat tracker take over unsure windows")
    ap.add_argument("--no-demucs-bypass", action="store_true",
                    help="always use the drum stem, even when it is less spiky than the mix (smeared by Demucs)")
    ap.add_argument("--cache-root", type=Path, help=argparse.SUPPRESS)  # benchmarks: share drum stems / beat caches
    ap.add_argument("--sel-window", type=float, default=SEL_WINDOW_S, help=argparse.SUPPRESS)  # tuning
    ap.add_argument("--sel-w-ai", type=float, default=SEL_W_AI, help=argparse.SUPPRESS)
    ap.add_argument("--dsp-conf", type=float, default=DSP_CONF, help=argparse.SUPPRESS)
    ap.add_argument("--sel-bonus", type=float, default=SEL_BONUS, help=argparse.SUPPRESS)
    ap.add_argument("--steps-tol", type=float, default=STEPS_TOL, help=argparse.SUPPRESS)
    ap.add_argument("--steps-out", type=float, default=0.3, help=argparse.SUPPRESS)
    ap.add_argument("--steps", action=argparse.BooleanOptionalAction, default=STEPS_DEFAULT,
                    help="join red lines that one steady tempo explains within the snap noise (click-tracked "
                         "songs with tempo steps)")
    ap.add_argument("--blend", choices=["share", "abs"], default="share",
                    help="share (default): drums count by their share of the mix; abs: guide v5's absolute -30 dB floor")
    ap.add_argument("--metal-filter", action="store_true",
                    help="track beats on kick + snare only (cymbal wash removed from the drum stem)")
    ap.add_argument("--no-snap", action="store_true", help="skip transient snapping")
    ap.add_argument("--snap-window", type=float, default=45.0, help="max snap search +/- ms (also capped at 22%% of a beat)")
    ap.add_argument("--snap-latency", type=float, default=0.0, help="ms added to snapped beats (calibration)")
    ap.add_argument("--no-clean", action="store_true", help="don't fix missed/extra beats")
    ap.add_argument("--strict-lines", action="store_true",
                    help="old red-line builder: every beat within --drift (no outlier-tolerant fit)")
    ap.add_argument("--exact-bpm", action="store_true", help="don't round BPMs to nice values when they fit")
    ap.add_argument("--mp3-to-ogg", action="store_true", help="also write an OGG copy of an MP3 (into the output folder) and time that")
    ap.add_argument("--keep-mp3", action="store_true", help=argparse.SUPPRESS)  # now the default
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--track-pad", type=float, default=TRACK_PAD_S,
                    help="seconds of silence put in front of the song for the beat tracker (default 0; "
                         "2 = the guide's cold-start fix, better on some songs, worse on others)")
    ap.add_argument("--cpu", action="store_true",
                    help="run the AI models on the CPU only (slower; bit-for-bit identical results every run)")
    ap.add_argument("--checkpoint", default="final0",
                    help="Beat This! model: final0 (default), small0, ... or a .ckpt file, e.g. one fine-tuned on "
                         "osu! maps with training/AutoTimer_finetune.ipynb")
    ap.add_argument("--sampleset", type=int, default=1)
    ap.add_argument("--volume", type=int, default=70)
    ap.add_argument("--no-preview", action="store_true", help="skip the click-track preview")
    ap.add_argument("--retime", action="store_true",
                    help="ignore this song's saved timing and time it again (the new result is saved)")
    ap.add_argument("--click-track", action="store_true", help="(default on) kept for compatibility")
    return ap


def make_deterministic(seed: int = 42) -> None:
    """Same input -> same output: fixed seeds, deterministic cuDNN / cuBLAS (from the guide)."""
    import os, random
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def main(argv=None):
    a = build_parser().parse_args(argv)
    make_deterministic()
    if a.cpu:
        a.device = "cpu"
    if a.force_live:
        a.mode = "live"
    if a.checkpoint.lower().endswith(".ckpt"):
        if not Path(a.checkpoint).is_file():
            sys.exit(f"Beat model file not found: {a.checkpoint}")
        a.checkpoint = str(Path(a.checkpoint).resolve())

    src = a.audio.resolve()
    if not src.exists():
        sys.exit(f"not found: {src}")
    if a.out:
        out_dir = a.out
    elif a.next_to_song:
        out_dir = src.parent
    else:
        out_dir = (a.out_root or default_out_root()) / song_out_name(src)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir if a.next_to_song or a.out else out_dir.parent
    work = (a.cache_root or (root / ".cache")) / f"{src.stem}_{file_key(src)}"
    work.mkdir(parents=True, exist_ok=True)
    print(f"[out] {out_dir}")
    if out_dir != src.parent:
        moved = tidy_song_folder(src, out_dir)
        if moved:
            print(f"[out] moved {moved} old AutoTimer file(s) out of the song folder into {out_dir / 'old files'}")

    progress(1, "Loading audio")
    if a.device is None:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"

    map_audio, mix_wav = prepare_audio(src, out_dir, work, a.mp3_to_ogg)
    mix = load_mono(mix_wav)
    dur = len(mix) / SR
    print(f"[audio] {map_audio.name}: {dur:.1f} s  (device: {a.device})")

    lib_path, lib_settings = library_file(src, a, root)
    saved = None if a.retime else (load_saved_timing(lib_path) if lib_path.exists() else None)
    level = 1.0  # how fast the timed beats count relative to normal-speed tracking (BPM fix is relative to that)
    half_cand = None
    conf, conf_dt, conf_src = None, 0.02, {}
    if saved:
        info, segs, kinds, raw, beats, mask, snapped = saved
        level = float(info.get("level", 1.0))
        if info.get("conf") is not None:
            conf, conf_dt = np.array(info["conf"], np.float32), float(info.get("conf_dt", 0.02))
        print(f"[saved] reusing the saved timing for this song from {info.get('created', '?')} "
              f"(same audio, same settings) - tick Re-time / use --retime to redo it")
        progress(88, "Using saved timing")
    else:
        use_demucs = not a.no_demucs
        drums = wt = None
        if use_demucs:
            progress(5, "Separating drums (Demucs)")
            drums = load_mono(separate_drums(mix_wav, work, a.device))
            n = min(len(mix), len(drums))
            mix, drums = mix[:n], drums[:n]
            smeared, sd_, sm_ = (False, 0, 0) if a.no_demucs_bypass else demucs_smeared(mix, drums)
            if smeared:
                print(f"[demucs] the drum stem is less spiky than the mix ({sd_:.1f} vs {sm_:.1f}): Demucs smeared "
                      f"the attacks (no real drums?) -> using the full mix only")
                drums, use_demucs = None, False
            else:
                blend, wt = (abs_blend if a.blend == "abs" else adaptive_blend)(mix, drums)
                print(f"[blend] drums active in {100 * float((wt > 0.5).mean()):.0f}% of the song")

        progress(55, "Tracking beats (Beat This!)")
        tracker = CachedTracker(a.device, a.checkpoint, work, a.track_pad)
        mode = a.track_on if use_demucs else "mix"
        dbl = None
        if mode == "auto":
            sig, name = blend, ("blendabs" if a.blend == "abs" else "blend")
            if a.metal_filter:
                sig, name = (0.8 * wt * strip_cymbals(drums) + (1 - 0.8 * wt) * mix).astype(np.float32), "metal"
            b, d = tracker(sig, name)
            conf_src["normal"] = (sig, name, SR, 1.0)
            beats, mask = b, downbeat_mask(b, d)
            print(f"[beat_this] {name}: {len(b)} beats, {len(d)} downbeats")
            raw_n, raw_nm = beats.copy(), mask.copy()
            if a.speed != "normal":
                # normal speed is always tracked too: the BPM fix setting means "relative to the normal count"
                progress(65, "Tracking beats at half speed")
                y_h, sr_h = half_speed(sig)
                bh, dh = tracker(y_h, name + "_half", sr_h)
                conf_src["half"] = (y_h, name + "_half", sr_h, 0.5)
                bh, dh = bh * 0.5, dh * 0.5
                lv = track_level(rough_bpm(b, d, mix), rough_bpm(bh, dh, mix))
                half_cand = (bh, downbeat_mask(bh, dh), lv)
                print(f"[beat_this] {name} at half speed: {len(bh)} beats, {len(dh)} downbeats"
                      f" (counts x{lv:g} the normal-speed beat)")
            if a.select == "window" and not a.no_double_speed:
                progress(68, "Tracking beats at double speed")
                y_d, sr_d = double_speed(sig)
                bd, dd = tracker(y_d, name + "_double", sr_d)
                conf_src["double"] = (y_d, name + "_double", sr_d, 2.0)
                bd, dd = bd * 2.0, dd * 2.0
                lv2 = track_level(rough_bpm(b, d, mix), rough_bpm(bd, dd, mix))
                dbl = (bd, downbeat_mask(bd, dd), lv2)
                print(f"[beat_this] {name} at double speed: {len(bd)} beats (counts x{lv2:g} the normal-speed beat)")
            if a.select == "window":
                progress(70, "Choosing the best tracking per window")
                env_mb, et_mb = multiband_env(mix)
                passes = {"normal": (raw_n, raw_nm, 1.0)}
                if half_cand is not None:
                    passes["half"] = half_cand
                if dbl is not None:
                    passes["double"] = dbl
                probs = {}
                for k in passes:
                    try:
                        probs[k] = (tracker.confidence(*conf_src[k][:3]), 0.02 * conf_src[k][3])
                    except Exception:
                        probs[k] = (None, 0.02)

                def merged(ref):
                    rl = passes[ref][2]
                    order = [ref] + [k for k in passes if k != ref]
                    cands = [(k, passes[k][0], passes[k][1], probs[k][0], probs[k][1], rl / passes[k][2]) for k in order]
                    mb, mm, won = window_select(cands, env_mb, et_mb, dur, win=a.sel_window, w_ai=a.sel_w_ai,
                                                dsp_thresh=a.dsp_conf, dsp=not a.no_dsp_fallback, base_bonus=a.sel_bonus)
                    print(f"[select] {ref}-count timing: windows won " + ", ".join(f"{k} {v}" for k, v in won.items() if v))
                    return mb, mm
                beats, mask = merged("normal")
                raw_n, raw_nm = beats.copy(), mask.copy()
                if half_cand is not None:
                    hb_, hm_ = merged("half")
                    half_cand = (hb_, hm_, half_cand[2])
        elif mode == "drums":
            b, d = tracker(drums, "drums")
            conf_src["normal"] = (drums, "drums", SR, 1.0)
            beats, mask = b, downbeat_mask(b, d)
            b2, d2 = tracker(mix, "mix")
            n0 = len(beats)
            beats, mask = fuse_gaps(beats, mask, b2, downbeat_mask(b2, d2), duration=dur)
            print(f"[beat_this] drums: {n0} beats (+{len(beats) - n0} from mix in drumless gaps)")
        else:
            b, d = tracker(mix, "mix")
            conf_src["normal"] = (mix, "mix", SR, 1.0)
            beats, mask = b, downbeat_mask(b, d)
            print(f"[beat_this] mix: {len(b)} beats, {len(d)} downbeats")
        if len(beats) < 4:
            sys.exit("too few beats detected - is the file silent or very short?")

        snappers = [Snapper(y) for y in (drums, mix) if y is not None]
        ref_sn = Snapper(drums if drums is not None else mix)
        if half_cand is not None:
            # half-speed tracking often finds nothing in quiet / drumless intros and breaks, normal
            # speed sometimes misses a stretch the other gets: each fills the other's gaps
            hb, hm, lv = half_cand
            n0, h0 = len(beats), len(hb)
            beats, mask = fill_from(beats, mask, hb, hm, 1.0 / lv, dur)
            hb, hm = fill_from(hb, hm, raw_n, raw_nm, lv, dur)
            half_cand = (hb, hm, lv)
            if len(beats) != n0 or len(hb) != h0:
                print(f"[beat_this] song start filled from the other tracking: {len(beats) - n0:+d} normal, {len(hb) - h0:+d} half-speed beats")
        used_half = half_cand is not None and a.speed == "half"
        if used_half:
            beats, mask, level = half_cand
        raw = beats.copy()
        segs, kinds, beats, mask, snapped, song_bpm = time_beats(beats, mask, mix, drums, snappers, ref_sn, a, dur)
        if half_cand is not None and a.speed == "auto" and len(half_cand[0]) >= 4:
            hb, hm, lv = half_cand
            h = time_beats(hb, hm, mix, drums, snappers, ref_sn, a, dur, quiet=True)
            # judged after both trackings have locked on: the filled-in song start is a guess in both
            # and would otherwise tip the choice (Azgaja)
            cut = max(first_run_start(raw), first_run_start(hb))
            span = max(1.0, dur - cut) / 60
            lpm_n = sum(g.time_ms >= cut * 1000 for g in segs) / span
            lpm_h = sum(g.time_ms >= cut * 1000 for g in h[0]) / span
            sn_n = float(np.mean(snapped[beats >= cut])) if (beats >= cut).any() else float(np.mean(snapped))
            sn_h = float(np.mean(h[4][h[2] >= cut])) if (h[2] >= cut).any() else float(np.mean(h[4]))
            # half-speed wins when it needs clearly fewer red lines without losing drum-hit snaps
            use_half = lpm_h < HALF_LPM_RATIO * lpm_n and sn_h - sn_n > -HALF_SNAP_DROP
            print(f"[speed] normal: {lpm_n:.1f} lines/min, {sn_n:.0%} snapped | half: {lpm_h:.1f} lines/min, "
                  f"{sn_h:.0%} snapped -> using {'half' if use_half else 'normal'}-speed tracking")
            if use_half:
                # how fast the half-speed result counts vs the normal one, from the finished timings
                lv = track_level(song_bpm, h[5])
                raw, level, used_half = hb.copy(), lv, True
                segs, kinds, beats, mask, snapped, song_bpm = h
        if a.steps and a.mode != "live":
            # after the speed choice (it counts red lines per minute; joining first flipped it on Kardashev)
            n0 = len(segs)
            segs = merge_steady(segs, beats * 1000.0, snapped, a.drift, strict=False, max_out=a.steps_out,
                                nice=not a.exact_bpm, check_tol=a.drift * a.steps_tol)
            if len(segs) != n0:
                print(f"[steps] {n0} -> {len(segs)} red lines: neighbours one steady tempo explains within the snap noise joined")
        src_c = conf_src.get("half" if used_half else "normal")
        if src_c is not None:
            try:
                conf, conf_dt = tracker.confidence(*src_c[:3]), 0.02 * src_c[3]
            except Exception as e:  # the radar is a hint; never fail the timing over it
                print(f"[radar] tracker confidence unavailable: {e}")
        save_timing(lib_path, src, lib_settings, segs, kinds, raw, beats, mask, snapped, level, conf, conf_dt)
        print(f"[saved] timing saved for next time: {lib_path.name}")
    mult = a.tempo_mult / level  # BPM fix is relative to the normal-speed count
    base_bpm = main_bpm(beats * 1000.0, snapped) * mult
    print(f"[tempo] song's main BPM: {base_bpm:.2f}")
    if mult != 1:
        for g in segs:
            g.beat_len /= mult
            g.n = max(1, int(round(g.n * mult)))
            if a.tempo_mult in (1.5, 0.75) and not a.meter and (g.meter * a.tempo_mult).is_integer():
                g.meter = int(g.meter * a.tempo_mult)  # keep barlines on the old ones: a 4-beat bar is now 6 (x1.5) / 3 (x0.75)
        print(f"[tempo] BPM x{mult:g} applied to the red lines"
              + (f" (BPM fix x{a.tempo_mult:g}; half-speed tracking already counted x{level:g})" if level != 1 else ""))

    progress(94, "Writing files")
    red = osu_lines(segs, a.offset, a.sampleset, a.volume, a.osu_sync)
    stem = src.stem
    files = {"timing": out_dir / f"{stem}.timing.txt", "sm": out_dir / f"{stem}.sm",
             "json": out_dir / f"{stem}.timing.json"}
    files["timing"].write_text("[TimingPoints]\n" + "\n".join(red) + "\n", encoding="utf-8")
    write_sm(files["sm"], segs, map_audio, a.offset)
    grid = grid_times(segs, dur * 1000)
    if not a.no_preview:
        files["preview"] = out_dir / f"{stem}.preview.flac"
        write_preview(files["preview"], mix, grid, a.offset)
    osu_written = None
    if a.osu:
        osu_written = write_into_osu(a.osu.resolve(), red, inplace=True, backup_dir=out_dir / "backups")
        print(f"[osu] updated {osu_written}")
    if a.into:
        osu_written = write_into_osu(a.into.resolve(), red, inplace=False, backup_dir=out_dir / "backups")
        print(f"[osu] wrote {osu_written}")

    bpms = np.array([g.bpm for g in segs])
    errs = np.array([g.max_err_ms for g in segs])
    spots = check_spots(segs, beats, snapped, base_bpm, a.drift, a.offset + a.osu_sync, conf=conf, conf_dt=conf_dt)
    if spots:
        print("\n--- spots to check in the osu! editor (osu! times) ---")
        for sp in spots:
            ms = sp["time_ms"]
            print(f"  [!] {ms // 60000:02d}:{ms / 1000 % 60:06.3f}  {sp['reason']}")
    files["json"].write_text(json.dumps({
        "audio": str(map_audio), "source": str(src), "duration_s": dur,
        "drift_ms": a.drift, "offset_ms": a.offset, "osu_sync_ms": a.osu_sync, "mode": a.mode, "sections": kinds,
        "out_dir": str(out_dir), "files": {k: str(v) for k, v in files.items()}, "osu_written": str(osu_written) if osu_written else None,
        "timing_points": red, "main_bpm": round(base_bpm, 3), "check_spots": spots, "track_level": level, "reused_saved_timing": bool(saved), "saved_timing": str(lib_path),
        "raw_beats_s": raw.round(5).tolist(),
        "beats_s": beats.round(5).tolist(), "downbeat": mask.tolist(), "snapped": snapped.tolist(),
        "segments": [dict(asdict(g), bpm=g.bpm) for g in segs],
    }, indent=1), encoding="utf-8")

    print(f"\n{len(segs)} red lines | BPM {bpms.min():.2f}-{bpms.max():.2f} (median {np.median(bpms):.2f}) "
          f"| worst beat error {errs.max():.2f} ms")
    show = red if len(red) <= 40 else red[:20] + [f"... ({len(red) - 40} more) ..."] + red[-20:]
    print("[TimingPoints]\n" + "\n".join(show))
    print(f"\nfiles in {out_dir}")
    if map_audio != src:
        print(f"NOTE: timing was measured on {map_audio.name} (OGG copy in the output folder).")
    progress(100, "Done")
    print(f"@@result {files['json']}", flush=True)


if __name__ == "__main__":
    main()
