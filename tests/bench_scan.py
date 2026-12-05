"""Scan an osu! Songs folder and list candidate benchmark maps (read-only).
Prints: folder | artist - title | audio | red lines | BPM range | first red line ms | tags (short)."""
import sys
from pathlib import Path


def parse_osu(p: Path):
    sec, meta, red = None, {}, []
    for line in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            sec = s[1:-1]
            continue
        if sec in ("General", "Metadata") and ":" in s:
            k, v = s.split(":", 1)
            meta[k.strip()] = v.strip()
        elif sec == "TimingPoints" and s:
            f = s.split(",")
            if len(f) >= 2:
                unin = f[6].strip() if len(f) > 6 else "1"
                try:
                    if unin == "1" and float(f[1]) > 0:
                        red.append((float(f[0]), float(f[1]), int(f[2]) if len(f) > 2 and f[2].strip() else 4))
                except ValueError:
                    pass
    return meta, red


def main(root: Path):
    rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        osus = list(d.glob("*.osu"))
        if not osus:
            continue
        meta, red = parse_osu(osus[0])
        audio = d / meta.get("AudioFilename", "")
        if not red or not audio.is_file() or meta.get("Mode", "0") not in ("0", "1", "3"):
            continue
        bpms = [60000 / r[1] for r in red]
        rows.append((d.name, f"{meta.get('Artist', '?')} - {meta.get('Title', '?')}", audio.suffix, len(red),
                     f"{min(bpms):.1f}-{max(bpms):.1f}", meta.get("Creator", "?"), meta.get("Tags", "")[:60]))
    for r in rows:
        print(" | ".join(map(str, r)))
    print(len(rows), "maps", file=sys.stderr)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
