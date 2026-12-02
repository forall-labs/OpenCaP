"""Build the replay job list for replay_render.py from the stores.

    python3 paper/figures/make_replay_jobs.py  -> figures/data/replay_jobs.json

Every program is read from the stores (originals: results/failures*.json;
repairs: results/minimal/<task>.json), never retyped. A before/after pair runs
the original and its verified repair on the SAME seeded scene, and the scene is
one the original actually failed in the grid (cells.json `by_state`), so the
"before" image is a failure that was measured, not staged.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"

CFG = {"S1": "env_configs/{t}/franka_robosuite_{t}_privileged.yaml",
       "S3": "env_configs/{t}/franka_robosuite_{t}_reduced_api.yaml",
       "S4": "env_configs/{t}/franka_robosuite_{t}_reduced_api_exampleless.yaml",
       "oracle": "env_configs/human_oracle_code/robosuite/franka_robosuite_{t}_privileged_oracle.yaml"}

# cameras: [position, target, fovy] or [offset, "<body substring>", fovy, target offset]
WIDE = [[0.88, -0.50, 1.50], [-0.02, 0.02, 0.91], 34]
CUBE = [[0.40, -0.30, 0.26], "cube", 30, [0.0, 0.0, 0.05]]
TABLE = [[0.62, -0.34, 0.80], [0.0, 0.0, 0.82], 40]
TOP = [[0.32, 0.0, 1.85], [0.0, 0.0, 0.82], 42]
CAMS = {"cube_lifting": {"wide": WIDE, "close": CUBE},
        "cube_stack": {"wide": WIDE, "close": CUBE},
        "spill_wipe": {"wide": WIDE, "table": TABLE, "top": TOP},
        "nut_assembly": {"wide": WIDE, "table": TABLE}}

# (name, pid, task, tier, needs_vision)
PAIRS = [
    ("lift_wrong_target", "b722ec980ef2", "cube_lifting", "S1"),   # Figure 3a
    ("wipe_frame", "cc162eaaef02", "spill_wipe", "S4"),            # Figure 3b
    ("wipe_coverage", "66b818dc7474", "spill_wipe", "S1"),         # semantic (a)
    ("stack_retreat", "e7356f7f0021", "cube_stack", "S1"),         # trajectory (b)
    ("stack_approach", "81ee85d0f933", "cube_stack", "S1"),        # trajectory (a)
    ("lift_object_name", "d664c03db81d", "cube_lifting", "S1"),    # interface (a)
    ("lift_never_invoked", "fafa1ac500c5", "cube_lifting", "S4"),  # structure (a)
    ("lift_gripper_order", "003de971e81e", "cube_lifting", "S4"),  # structure (b)
    ("lift_camera_frame", "3e958e6b91ee", "cube_lifting", "S4"),   # frame (a)
    ("lift_xyzw", "e9789142dc06", "cube_lifting", "S4"),           # frame (b)
    ("nut_wrong_target", "8342c9b02e4a", "nut_assembly", "S1"),    # semantic, Nut
    ("nut_frame", "3bd536fcbb88", "nut_assembly", "S1"),           # frame, privileged
]


def main():
    orig = {}
    for fn in ("failures.json", "failures_seeded.json", "failures_s3.json", "failures_s4.json"):
        for r in json.loads((RES / fn).read_text()):
            orig.setdefault(r["pid"], r)
    rep = {}
    for fn in glob.glob(str(RES / "minimal" / "*.json")):
        rep.update(json.loads(Path(fn).read_text()))
    tags = {t["pid"]: t for t in json.loads((HERE / "data" / "tags.json").read_text())}
    grid = json.loads((HERE / "data" / "cells.json").read_text())["grid"]
    states = {(c["model"], c["task"], c["tier"]): c["by_state"] for c in grid}

    jobs = []
    for task in ("cube_lifting", "cube_stack", "spill_wipe", "nut_assembly"):
        jobs.append({"name": f"task_{task}", "config": CFG["oracle"].format(t=task),
                     "trial": 1, "code": None, "cams": CAMS[task], "vision": False})
    for name, pid, task, tier in PAIRS:
        t = tags[pid]
        assert (t["task"], t["tier"]) == (task, tier), (pid, t)
        bs = states[(t["model"], task, tier)]
        failed = sorted((int(s) for s, ok in bs.items() if not ok))
        trial = failed[0]
        common = {"config": CFG[tier].format(t=task), "trial": trial, "cams": CAMS[task],
                  "vision": tier != "S1", "pid": pid, "model": t["model"], "tier": tier,
                  "tags": t["tags"], "families": t["families"], "failed_trials": failed}
        keys = {"every": 25, "cam": "close" if "cube" in task else "table"}
        jobs.append(dict(common, name=f"{name}__orig", code=orig[pid]["code"], keys=keys))
        jobs.append(dict(common, name=f"{name}__fix", code=rep[pid]["code"], keys=keys))
    out = HERE / "data" / "replay_jobs.json"
    out.write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} jobs -> {out}")
    for j in jobs:
        print(f"  {j['name']:28s} trial {j['trial']:>2}  vision={j['vision']}")


if __name__ == "__main__":
    main()
