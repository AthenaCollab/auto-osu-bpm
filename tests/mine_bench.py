"""Compare engine versions against ONE mapper's hand-timed maps (default: the user's own).
  python tests/mine_bench.py <songs_dir> <out_dir> name=engine.py[::extra args] ...
Each map is timed by every version (same output folder, so the drum stem is separated once) and
scored against the mapper's red lines."""
import json, subprocess, sys
from pathlib import Path
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "tests"))
from bench import red_lines, score_one

MAPS = [  # (folder prefix, difficulty name fragment) - the user's own maps, made before AutoTimer
    ("1528188", "Swallowed"), ("1649256", "Servants"), ("1781392", "Restless"), ("1795747", "Faithless"),
    ("1386359", "Lifeless"), ("1849824", "[Sacrifice]"), ("978734", "Barren Hills"), ("1808872", "Extinction"),
]


def main():
    songs, out = Path(sys.argv[1]), Path(sys.argv[2])
    versions = [v.split("=", 1) for v in sys.argv[3:]]
    py = str((APP / ".venv" / "Scripts" / "python.exe").resolve())
    totals = {n: [] for n, _ in versions}
    for pid, frag in MAPS:
        d = next((x for x in songs.iterdir() if x.is_dir() and x.name.startswith(pid)), None)
        osu = next((o for o in sorted(d.glob("*.osu")) if frag in o.name), None) if d else None
        if not osu:
            print("missing", pid, frag); continue
        audio, red = red_lines(osu)
        o = out / pid
        o.mkdir(parents=True, exist_ok=True)
        row = []
        for name, spec in versions:
            eng, *extra = spec.split("::")
            r = subprocess.run([py, eng, str(d / audio), "--out", str(o), "--no-preview", *" ".join(extra).split()],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode:
                row.append(f"{name}: FAILED"); continue
            res = json.loads(next(o.glob("*.timing.json")).read_text(encoding="utf-8"))
            s = score_one(osu, res)
            totals[name].append(s)
            row.append(f"{name}: lines {s['lines']:4d} lvl {s['level']:.2f} hit10 {s['hit10']:5.1%} "
                       f"same-lvl hit10 {s['lv10']:5.1%} hit20 {s['lv20']:5.1%}")
        print(f"{d.name[8:40]:32s} (mapper {len(red):3d} lines) | " + " | ".join(row), flush=True)
    for name, rows in totals.items():
        if rows:
            m = lambda k: sum(r[k] for r in rows) / len(rows)
            print(f"MEAN {name:10s} same-level hit10 {m('lv10'):5.1%} hit20 {m('lv20'):5.1%} "
                  f"raw hit10 {m('hit10'):5.1%} lines {m('lines'):6.1f}")


if __name__ == "__main__":
    main()
