"""Golden tests for the timing logic (tracked beats -> red lines -> .osu / .sm text), without any AI model.

The songs are rebuilt by the seeded tests/make_*.py generators (no audio in the repo). The Beat This! beats on
them are frozen in tests/fixtures/<song>.json together with the expected result, so the tests need no torch.
This is the parity oracle for a port (e.g. to Rust): same beats in -> same red lines out.

  python -m pytest                      run the tests (pip install pytest)
  python tests/test_golden.py           regenerate the fixtures after an intended algorithm change (needs torch;
                                        runs the model on the CPU so the frozen beats are reproducible)
"""
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS)]
import auto_osu_bpm as e  # noqa: E402

FIX = TESTS / "fixtures"
SONGS = {"synth": "make_synthetic", "steady": "make_steady", "dense": "make_dense", "quiet": "make_quiet"}


def song(name: str, out: Path) -> np.ndarray:
    """The synthetic song as the engine's mono mix. Reloaded: the generators seed a module-level rng."""
    importlib.reload(importlib.import_module(SONGS[name])).main(out)
    return e.load_mono(out / f"{name}.wav")


def timing(mix, beats_s, downbeats_s):
    """Beats -> red lines, as main() does it with --no-demucs (default settings)."""
    a = e.build_parser().parse_args(["song.wav", "--no-demucs"])
    b = np.asarray(beats_s, float)
    mask = e.downbeat_mask(b, np.asarray(downbeats_s, float))
    segs, kinds, _, beats, _, snapped, _, _ = e.tracked_to_timing(b, mask, None, mix, None, a, len(mix) / e.SR)
    return segs, kinds, beats, snapped, e.main_bpm(beats * 1000.0, snapped)


def texts(segs, tmp: Path):
    """The osu! red lines and the .sm file for these red lines (default offset / sync / sampleset / volume)."""
    sm = tmp / "song.sm"
    e.write_sm(sm, segs, tmp / "song.ogg", 0)
    return e.osu_lines(segs, 0, 1, 70, -20.0), sm.read_text(encoding="utf-8")


def load(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SONGS)
def test_red_lines_match_golden(name, tmp_path):
    fx = load(name)
    ex = fx["expected"]
    segs, kinds, beats, snapped, bpm = timing(song(name, tmp_path), fx["beats_s"], fx["downbeats_s"])
    assert kinds == ex["kinds"]
    assert [(g.start_beat, g.n, g.meter, g.on_downbeat) for g in segs] == \
           [(s["start_beat"], s["n"], s["meter"], s["on_downbeat"]) for s in ex["segments"]]
    np.testing.assert_allclose([g.time_ms for g in segs], [s["time_ms"] for s in ex["segments"]], atol=1)
    np.testing.assert_allclose([g.bpm for g in segs], [60000.0 / s["beat_len"] for s in ex["segments"]], atol=0.01)
    np.testing.assert_allclose(beats, ex["beats_s"], atol=1e-3)
    assert snapped.tolist() == ex["snapped"]
    assert bpm == pytest.approx(ex["song_bpm"], abs=0.01)


@pytest.mark.parametrize("name", SONGS)
def test_output_text_matches_golden(name, tmp_path):
    ex = load(name)["expected"]
    osu, sm = texts([e.Segment(**s) for s in ex["segments"]], tmp_path)
    assert osu == ex["osu"]
    assert sm == ex["sm"]


@pytest.mark.parametrize("name", SONGS)
def test_rust_red_lines_match_python(name, tmp_path, monkeypatch):
    """The Rust red-line builder (when built: rust/build-release.ps1) gives redlines.py's red lines."""
    rs = pytest.importorskip("redlines_rs")
    import redlines
    calls = []
    run = e.build_segments
    monkeypatch.setattr(e, "build_segments", lambda *a, **k: calls.append((a, k)) or run(*a, **k))
    fx = load(name)
    timing(song(name, tmp_path), fx["beats_s"], fx["downbeats_s"])
    assert calls
    for a, k in calls:
        args = [np.asarray(v).tolist() for v in a[:4]] + [float(a[4]), *a[5:8], k["nice"], k["robust"]]
        (want, wk), (got, gk) = redlines.red_lines(*args), rs.red_lines(*args)
        assert list(gk) == list(wk) and len(got) == len(want)
        for g, w in zip(got, want):
            assert {x: g[x] for x in ("start_beat", "n", "time_ms", "meter", "on_downbeat")} == \
                   {x: w[x] for x in ("start_beat", "n", "time_ms", "meter", "on_downbeat")}
            assert g["beat_len"] == pytest.approx(w["beat_len"], rel=1e-9)
            assert g["max_err_ms"] == pytest.approx(w["max_err_ms"], abs=0.011)


@pytest.mark.parametrize("name", SONGS)
def test_rust_envelopes_match_librosa(name, tmp_path, monkeypatch):
    """The Rust onset strength / attack envelope / time stretch (when built) equal librosa's / scipy's to float32 rounding."""
    pytest.importorskip("onset_rs")
    y = song(name, tmp_path)
    dsp = lambda: (e.onset_env(y, 64)[0], e.attack_envelope(y), e.half_speed(y)[0], e.double_speed(y)[0],
                   e.frame_db(y, e.SR // 4, e.SR // 2, len(y) // (e.SR // 4) + 1))
    rs = dsp()
    monkeypatch.setattr(e, "_onset_rs", None)
    py = dsp()
    for r, p in zip(rs, py):
        assert r.dtype == p.dtype and r.shape == p.shape
        assert np.abs(r - p).max() <= 1e-6 * np.abs(p).max()
    assert np.array_equal(rs[-1], py[-1])  # frame_db: numpy's own summation order, bit for bit


@pytest.mark.parametrize("name", SONGS)
def test_rust_timing_matches_python(name, tmp_path, monkeypatch):
    """The Rust beat clean-up / snapping (when built) gives the Python version's beats and red lines exactly."""
    if e._beats_rs is None:
        pytest.skip("onset_rs not built")
    fx = load(name)
    mix = song(name, tmp_path)
    rs = timing(mix, fx["beats_s"], fx["downbeats_s"])
    monkeypatch.setattr(e, "_beats_rs", None)
    py = timing(mix, fx["beats_s"], fx["downbeats_s"])
    assert [asdict(g) for g in rs[0]] == [asdict(g) for g in py[0]] and rs[1] == py[1]
    assert np.array_equal(rs[2], py[2]) and np.array_equal(rs[3], py[3]) and rs[4] == py[4]


def test_highpass_numbers_match_scipy():
    from scipy.signal import butter, sosfilt_zi
    sos = butter(2, 60, "highpass", fs=e.SR, output="sos")
    assert e.HP_SOS == sos[0].tolist() and e.HP_ZI == sosfilt_zi(sos)[0].tolist()


def regenerate():
    import tempfile
    e.make_deterministic()
    tracker = e.BeatTracker("cpu", "final0", e.TRACK_PAD_S)
    FIX.mkdir(exist_ok=True)
    for name in SONGS:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mix = song(name, tmp)
            b, d, _ = tracker(mix)
            b, d = np.round(b, 5), np.round(d, 5)  # expected comes from exactly the beats that are saved
            segs, kinds, beats, snapped, bpm = timing(mix, b, d)
            osu, sm = texts(segs, tmp)
        (FIX / f"{name}.json").write_text(json.dumps({
            "beats_s": b.tolist(), "downbeats_s": d.tolist(),
            "expected": {"kinds": kinds, "song_bpm": bpm, "segments": [asdict(g) for g in segs],
                         "beats_s": np.round(beats, 5).tolist(), "snapped": snapped.tolist(), "osu": osu, "sm": sm},
        }, indent=1), encoding="utf-8")
        print(f"[golden] {name}: {len(b)} beats -> {len(segs)} red lines, {bpm:.2f} BPM")


if __name__ == "__main__":
    regenerate()
