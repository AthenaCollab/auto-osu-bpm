"""Turn an osu! Songs folder into a Beat This! fine-tuning dataset (beats + downbeats from the red lines).

  python training/export_osu_dataset.py "<osu! folder>" "<out folder>" [--limit N] [--val 0.1] [--zip]

Read-only on the osu! folder. Writes:
  <out>/audio/<stem>.ogg                       mapped span of the song, 44.1 kHz stereo (decoded like AutoTimer does;
                                               Colab separates the drums from it with Demucs, as the app does)
  <out>/annotations/osu/annotations/beats/<stem>.beats   "time<TAB>beat number" (1 = downbeat), seconds from file start
  <out>/annotations/osu/info.json, single.split           Beat This! dataset files (train / val by song)
  <out>/manifest.csv                           one row per song: source map, mapper, BPM range, red lines, crop
  <out>/skipped.csv                            maps left out and why
  <out>.zip (with --zip)                       the folder above in one file, to upload to Google Drive

Labels: every beat of the mapper's red-line grid between the first red line and the last hit object, shifted by
+20 ms (osu! plays hits ~20 ms before they sit in the decoded audio, see HANDOFF.md 5.1). The audio is cut to that
span, so frames outside it are never trained as "no beat". The Colab notebook later refines the offset per song.

Left out: the 22 benchmark maps and the owner's 8 test maps (also by song title, so other mapsets of the same
songs don't leak into training, and packs / marathons whose difficulty names, audio files or tags name a test
song; this also drops some unrelated maps that share a word like "Ritual"), speed-changed copies, duplicate
songs, gimmick timing (BPM < 30 or > 600), maps under 30 s of timing. Taiko / catch / mania maps are kept
(their timing is just as good).
The dataset holds copyrighted audio: keep it private (your own Google Drive), never commit or share it.
"""
import argparse, csv, hashlib, json, os, re, subprocess, sys, unicodedata, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests")); sys.path.insert(0, str(APP / "training"))
from auto_osu_bpm import ffmpeg_exe  # noqa: E402
from bench import BENCH, LONG  # noqa: E402
from mine_bench import MAPS  # noqa: E402
from osudb import read_osu_db  # noqa: E402

SR = 44100                  # AutoTimer analyses 44.1 kHz stereo (Demucs needs it)
OSU_SYNC_S = 0.020          # audio time = osu! time + 20 ms
MIN_SPAN_S = 30.0
BPM_MIN, BPM_MAX = 30.0, 600.0
RATE_RE = re.compile(r"^(.*?)[ _-]?(\d\.\d+x?|\d+(?:\.\d+)?x|\d{2,3})$")
TEST_PREFIXES =list(BENCH) + list(LONG) + [p for p, _ in MAPS]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)|\[.*?\]|tv size|full ver(sion)?|cut ver(sion)?|extended|remaster(ed)?", " ", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def words(s: str) -> str:
    """ ascii lowercase words, space-padded (for whole-word search) """
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " " + re.sub(r"[^a-z0-9]+", " ", s).strip() + " "


def slug(s: str, n=60) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:n] or "song"


def parse_osu(p: Path) -> dict:
    sec, d = None, {"red": [], "objs": [], "meta": {}}
    for line in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith("[") and s.endswith("]"):
            sec = s
            continue
        if sec in ("[General]", "[Metadata]") and ":" in s:
            k, v = s.split(":", 1)
            d["meta"][k.strip()] = v.strip()
        elif sec == "[TimingPoints]":
            f = s.split(",")
            try:
                t, bl = float(f[0]), float(f[1])
                meter = int(f[2]) if len(f) > 2 and f[2].strip() else 4
                red = len(f) < 7 or f[6].strip() == "1"
            except ValueError:
                continue
            if red and bl > 0:
                d["red"].append((t, bl, max(1, meter)))
        elif sec == "[HitObjects]":
            f = s.split(",")
            try:
                t, typ = float(f[2]), int(f[3])
                end = t
                if typ & 8 and len(f) > 5:          # spinner
                    end = float(f[5])
                elif typ & 128 and len(f) > 5:      # mania hold
                    end = float(f[5].split(":")[0])
                d["objs"].append(end)
            except (ValueError, IndexError):
                continue
    d["red"].sort()
    return d


def beat_grid(red, end_ms):
    """[(osu time ms, beat number 1..meter)] for the red-line grid up to end_ms (a beat closer than 40 % of a
    beat to the next red line is dropped: that red line restarts the grid there)."""
    out = []
    for i, (t0, bl, meter) in enumerate(red):
        stop = red[i + 1][0] if i + 1 < len(red) else end_ms
        k = 0
        while True:
            t = t0 + k * bl
            if t >= stop - 0.4 * bl or t > end_ms:
                break
            out.append((t, k % meter + 1))
            k += 1
    return out


def decode(src: Path) -> np.ndarray:
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", str(SR),
                        "-f", "s16le", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-300:])
    return np.frombuffer(r.stdout, np.int16).reshape(-1, 2).astype(np.float32) / 32768.0


def write_ogg(path: Path, y: np.ndarray):
    """OGG Vorbis in blocks: libsndfile's Vorbis encoder overflows the stack on one big write."""
    with sf.SoundFile(path, "w", SR, 2, format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(y), 16384):
            f.write(y[i:i + 16384])


def export_one(d: Path, o: Path, m: dict, title: str, out: Path, val: float, status: str):
    """One song: ("ok", manifest row) or ("skip", (folder, osu, reason))."""
    meta, red = m["meta"], m["red"]
    setid = meta.get("BeatmapSetID", "") if meta.get("BeatmapSetID", "-1") not in ("", "-1", "0") else d.name.split()[0]
    stem = f"{slug(setid, 30)}_{slug(meta.get('Artist', '') + '-' + meta.get('Title', ''))}"
    done = out / "rows" / f"{stem}.json"
    if done.is_file():
        return "ok", json.loads(done.read_text(encoding="utf-8"))
    src = d / meta["AudioFilename"]
    if not src.is_file():
        hit = [p for p in d.iterdir() if p.name.lower() == meta["AudioFilename"].lower()]
        if not hit:
            return "skip", (d.name, o.name, "audio file missing")
        src = hit[0]
    try:
        y = decode(src)
    except Exception as e:
        return "skip", (d.name, o.name, f"decode failed: {str(e)[:80]}")
    dur = len(y) / SR
    end_ms = min(max(m["objs"]) + 1000.0, (dur - OSU_SYNC_S) * 1000.0 - 50.0)
    grid = [(t / 1000.0 + OSU_SYNC_S, b) for t, b in beat_grid(red, end_ms) if t / 1000.0 + OSU_SYNC_S >= 0.05]
    if len(grid) < 32:
        return "skip", (d.name, o.name, "too few beats inside the audio")
    bl0 = red[0][1] / 1000.0
    c0 = max(0.0, grid[0][0] - 0.5 * bl0)
    c1 = min(dur, grid[-1][0] + 0.5 * bl0)
    if c1 - c0 < MIN_SPAN_S:
        return "skip", (d.name, o.name, "under 30 s of timing")
    write_ogg(out / "audio" / f"{stem}.ogg", y[int(c0 * SR):int(c1 * SR)])
    with open(out / "annotations" / "osu" / "annotations" / "beats" / f"{stem}.beats", "w", newline="\n") as f:
        for t, b in grid:
            f.write(f"{t - c0:.5f}\t{b}\n")
    part = "val" if int(hashlib.md5(title.encode()).hexdigest(), 16) % 1000 < val * 1000 else "train"
    bpms = [60000.0 / bl for _, bl, _ in red]
    row = {"stem": stem, "part": part, "folder": d.name, "osu": o.name, "artist": meta.get("Artist", ""),
           "title": meta.get("Title", ""), "mapper": meta.get("Creator", ""), "mode": meta.get("Mode", "0"),
           "status": status, "red_lines": len(red), "bpm_min": round(min(bpms), 2), "bpm_max": round(max(bpms), 2),
           "beats": len(grid), "crop_start_s": round(c0, 4), "seconds": round(c1 - c0, 1)}
    done.write_text(json.dumps(row), encoding="utf-8")
    return "ok", row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("osu_dir", type=Path, help="osu! folder (holds Songs\\ and osu!.db)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="stop after N songs (for a quick test)")
    ap.add_argument("--val", type=float, default=0.1, help="share of songs held out for validation (default 0.1)")
    ap.add_argument("--zip", action="store_true", help="also pack <out>.zip for upload")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="songs decoded at once")
    a = ap.parse_args()

    songs = a.osu_dir / "Songs"
    try:
        db = read_osu_db(a.osu_dir / "osu!.db")
    except Exception as e:  # the database only adds the online status; everything works without it
        print("osu!.db not read:", e)
        db = {}
    ann = a.out / "annotations" / "osu"
    (ann / "annotations" / "beats").mkdir(parents=True, exist_ok=True)
    (a.out / "audio").mkdir(parents=True, exist_ok=True)

    # 1. read every map, keep one difficulty per (folder, audio): the one with the most hit objects
    cands, skipped, test_titles, test_pairs, test_words = [], [], set(), set(), set()
    folders = sorted(d for d in songs.iterdir() if d.is_dir())
    for d in folders:
        test = any(d.name.startswith(p) for p in TEST_PREFIXES)
        by_audio = {}
        for o in sorted(d.glob("*.osu")):
            try:
                m = parse_osu(o)
            except OSError:
                continue
            aud = m["meta"].get("AudioFilename", "")
            if aud:
                by_audio.setdefault(aud.lower(), []).append((o, m))
        stems = {Path(k).stem for k in by_audio}
        for aud, lst in by_audio.items():
            o, m = max(lst, key=lambda x: (len(x[1]["objs"]), len(x[1]["red"])))
            rate = RATE_RE.match(Path(aud).stem)
            if rate and rate.group(1) in stems and not test:  # "audio_1.2.mp3" next to "audio.mp3": a rate edit
                skipped.append((d.name, o.name, "speed-changed copy"))
                continue
            title = norm(m["meta"].get("Artist", "") + m["meta"].get("Title", ""))
            if test:
                test_titles.add(title)
                test_pairs.add((norm(m["meta"].get("Artist", "")), norm(m["meta"].get("Title", ""))))
                key = words(re.sub(r"\(.*?\)|\[.*?\]", " ", m["meta"].get("Title", "")))
                if len(key.strip()) >= 6:  # short titles ("Envy") would match unrelated songs
                    test_words.add(key)
                continue
            cands.append((d, o, m, title))
    print(f"{len(folders)} folders, {len(cands)} candidate songs, {len(test_titles)} test songs excluded")

    # 2. filters + duplicates (keep the map with more red lines = more careful timing, then more objects)
    seen, keep = {}, []
    for d, o, m, title in cands:
        meta, red, objs = m["meta"], m["red"], m["objs"]
        why = None
        art, tit = norm(meta.get("Artist", "")), norm(meta.get("Title", ""))
        if title in test_titles or any(art == ta and tit and tt and (tit.startswith(tt) or tt.startswith(tit))
                                       for ta, tt in test_pairs):  # also "Song (Part I)" of a test "Song"
            why = "same song as a test map"
        elif any(k in words(" | ".join((meta.get("Title", ""), meta.get("Version", ""), meta.get("AudioFilename", ""),
                                         meta.get("Tags", "")))) for k in test_words):
            why = "may contain a test song (pack / marathon / tags)"
        elif not red or not objs:
            why = "no red lines / no hit objects"
        else:
            bpms = [60000.0 / bl for _, bl, _ in red]
            if min(bpms) < BPM_MIN or max(bpms) > BPM_MAX:
                why = f"gimmick BPM ({min(bpms):.0f}-{max(bpms):.0f})"
            elif (max(objs) - red[0][0]) / 1000.0 < MIN_SPAN_S:
                why = "under 30 s of timing"
        if why:
            skipped.append((d.name, o.name, why))
            continue
        prev = seen.get(title)
        score = (len(red), len(objs))
        if prev is not None:
            if score <= prev[0]:
                skipped.append((d.name, o.name, "duplicate song"))
                continue
            skipped.append((prev[1][0].name, prev[1][1].name, "duplicate song"))
            keep.remove(prev[1])
        item = (d, o, m, title)
        seen[title] = (score, item)
        keep.append(item)
    print(f"{len(keep)} songs after filters ({len(skipped)} skipped)")

    # 3. decode, cut to the timed span, write audio + labels (in parallel; a rerun skips finished songs)
    (a.out / "rows").mkdir(exist_ok=True)
    todo = keep[:a.limit] if a.limit else keep
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(export_one, d, o, m, title, a.out, a.val,
                          db.get((d.name.lower(), o.name.lower()), {}).get("status", "")) for d, o, m, title in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            kind, val = fu.result()
            if kind == "skip":
                skipped.append(val)
                print(f"[{k:4d}/{len(todo)}] skipped {val[0]}: {val[2]}")
            else:
                rows.append(val)
                print(f"[{k:4d}/{len(todo)}] {val['stem']}  {val['red_lines']} red, {val['bpm_min']:.0f}-"
                      f"{val['bpm_max']:.0f} BPM, {val['seconds']:.0f} s, {val['part']}")
    rows.sort(key=lambda r: r["stem"])
    stems = {r["stem"] for r in rows}  # files of songs a stricter filter dropped since an earlier run
    for f in [*(a.out / "audio").glob("*.ogg"), *(ann / "annotations" / "beats").glob("*.beats"), *(a.out / "rows").glob("*.json")]:
        if f.stem not in stems:
            f.unlink()
    split = [(r["stem"], r["part"]) for r in rows]

    (ann / "info.json").write_text(json.dumps({"has_downbeats": True}), newline="\n")
    (ann / "single.split").write_text("".join(f"{s}\t{p}\n" for s, p in split), newline="\n")
    with open(a.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "skipped.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("folder", "osu", "reason"), *skipped])
    hours = sum(r["seconds"] for r in rows) / 3600
    print(f"\n{len(rows)} songs ({sum(r['part'] == 'val' for r in rows)} val), {hours:.1f} h of audio -> {a.out}")

    if a.zip:
        z = a.out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:  # OGG is already compressed
            for p in sorted(a.out.rglob("*")):
                if p.is_file() and p.parent.name != "rows":
                    zf.write(p, Path("osu_beats") / p.relative_to(a.out))
        print(f"packed {z} ({z.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
