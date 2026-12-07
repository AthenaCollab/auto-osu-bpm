# Remakes the red_lines inputs that `rust-anything record --inputs` reads (cases.jsonl is too big for git).
#   1. capture: run the benchmark with this file as the engine; every build_segments call is appended to AT_CASES
#        AT_APP=<repo> AT_CASES=real.jsonl AT_ENGINE=rust/redlines-rs/capture_cases.py AT_CACHE=<bench baseline> \
#        .venv/Scripts/python.exe tests/bench.py run "<osu Songs>" <out> all
#   2. variants: python capture_cases.py variants real.jsonl inputs.jsonl   (each case with other modes / options)
#   3. rust-anything record rust/redlines-rs --count 0 --inputs inputs.jsonl --float-tolerance 1e-9
import json
import os
import sys
from pathlib import Path

if sys.argv[1:2] == ["variants"]:
    out = []
    for line in dict.fromkeys(open(sys.argv[2], encoding="utf-8")):
        a = json.loads(line)["args"]
        out.append(a)
        out += [a[:i] + [v] + a[i + 1:] for i, v in [(5, "live"), (5, "steady"), (9, not a[9]), (8, not a[8]),
                                                    (4, a[4] * 0.6), (6, 3), (7, 4)]]
    out.append([["a", 1], [True, False], [True, True], [10.0, 10.0], 10.0, "auto", 0, 1, True, True])  # TypeError
    out.append([[0.0, 500.0, 1000.0], [True, False], [True] * 3, [10.0] * 3, 10.0, "auto", 0, 1, True, True])  # ValueError
    Path(sys.argv[3]).write_text("".join(json.dumps({"fn": "red_lines", "args": a}) + "\n" for a in out), encoding="utf-8")
    print(len(out), "cases")
    sys.exit()

import numpy as np

APP = Path(os.environ["AT_APP"])
sys.path.insert(0, str(APP))
sys.argv[0] = str(APP / "auto_osu_bpm.py")
import auto_osu_bpm as e

orig = e.build_segments


def spy(t_ms, mask, snapped, tolv, drift, mode, meter_fixed, min_beats, nice, robust=True, *rest):
    args = [np.asarray(t_ms, float).tolist(), np.asarray(mask, bool).tolist(), np.asarray(snapped, bool).tolist(),
            np.asarray(tolv, float).tolist(), float(drift), mode, int(meter_fixed), int(min_beats), bool(nice), bool(robust)]
    with open(os.environ["AT_CASES"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"fn": "red_lines", "args": args}) + "\n")
    return orig(t_ms, mask, snapped, tolv, drift, mode, meter_fixed, min_beats, nice, robust, *rest)


e.build_segments = spy
e.main()
