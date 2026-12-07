"""Minimal reader for osu!stable's osu!.db: ranked status per difficulty (read-only)."""
import struct
from pathlib import Path

STATUS = {0: "unknown", 1: "unsubmitted", 2: "pending", 3: "unused", 4: "ranked", 5: "approved",
          6: "qualified", 7: "loved"}


class _R:
    def __init__(self, b: bytes):
        self.b, self.i = b, 0

    def take(self, n):
        v = self.b[self.i:self.i + n]
        self.i += n
        return v

    def u8(self): return self.take(1)[0]
    def i16(self): return struct.unpack("<h", self.take(2))[0]
    def i32(self): return struct.unpack("<i", self.take(4))[0]
    def i64(self): return struct.unpack("<q", self.take(8))[0]
    def f32(self): return struct.unpack("<f", self.take(4))[0]
    def f64(self): return struct.unpack("<d", self.take(8))[0]

    def s(self):
        k = self.u8()
        if k == 0:
            return ""
        if k != 0x0B:
            raise ValueError(f"bad string marker {k:#x} at {self.i - 1}")
        n = shift = 0
        while True:
            c = self.u8()
            n |= (c & 0x7F) << shift
            shift += 7
            if not c & 0x80:
                break
        return self.take(n).decode("utf-8", "replace")


def read_osu_db(path: Path) -> dict:
    """{(folder name lower, .osu file name lower): {"status": str, "set_id": int, "id": int}}"""
    r = _R(Path(path).read_bytes())
    ver = r.i32()
    if ver < 20191106:
        raise ValueError(f"osu!.db version {ver} is too old for this reader")
    r.i32(); r.u8(); r.i64(); r.s()
    n = r.i32()
    out = {}
    for _ in range(n):
        artist, _au, title, _tu, creator, diff, audio, md5, osu_file = (r.s() for _ in range(9))
        status = r.u8()
        r.i16(); r.i16(); r.i16(); r.i64()
        r.f32(); r.f32(); r.f32(); r.f32(); r.f64()
        for _m in range(4):  # star ratings: Int-Double pairs (Int-Float from 20250107)
            k = r.i32()
            r.take(k * (10 if ver >= 20250107 else 14))
        r.i32(); r.i32(); r.i32()
        r.take(17 * r.i32())  # timing points
        bid, sid = r.i32(), r.i32()
        r.i32(); r.take(4); r.i16(); r.f32(); r.u8(); r.s(); r.s(); r.i16(); r.s(); r.u8(); r.i64(); r.u8()
        folder = r.s()
        r.i64(); r.take(5); r.i32(); r.u8()
        out[(folder.lower(), osu_file.lower())] = {"status": STATUS.get(status, str(status)), "set_id": sid,
                                                   "id": bid, "creator": creator, "artist": artist, "title": title}
    return out


if __name__ == "__main__":
    import collections, sys
    db = read_osu_db(Path(sys.argv[1]))
    print(len(db), "difficulties")
    print(collections.Counter(v["status"] for v in db.values()))
    print(collections.Counter(v["status"] for v in {k[0]: v for k, v in db.items()}.values()), "(per folder)")
