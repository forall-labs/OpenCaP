"""Collect every number the paper's figures plot into figures/data/*.json.

    python3 paper/figures/collect_data.py

Reads the released traces through opencap.store (public, no token needed) and
the committed tag / repair / held-out files through the same loaders the
published reports use, so a figure can never disagree with
scripts/cross_tier_report.py or scripts/claims_register.py. The plotting
script (make_figures.py) reads only the JSON written here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from opencap import config  # noqa: E402,F401  (loads .env)
from opencap.editclass import FAMILY  # noqa: E402
from opencap.models import BY_KEY  # noqa: E402
from opencap.repair import program_id, program_of  # noqa: E402
from opencap.store import open_store, store_exists  # noqa: E402
import cross_tier_report as ctr  # noqa: E402

OUT = HERE / "data"
CANON = "hf:savoji/capx-ab-on-seeded"
M1 = "hf:savoji/capx-m1-seeded"
HINT = "hf:savoji/capx-framehint-seeded"
SAMPLED = [f"hf:savoji/capx-nut-sampled-cube_stack-s3-k{k}" for k in range(1, 6)]


def band(model: str) -> str:
    p = BY_KEY[model].params_b
    return "<=2B" if p <= 2 else "3-4B" if p <= 4 else "7-9B" if p < 12 else ">=12B"


def cells(spec: str, label: str | None = None) -> list[dict]:
    if not store_exists(spec):
        raise SystemExit(f"store absent or unreachable: {spec}")
    S = open_store(spec)
    out = []
    for c in S.completed():
        eps = list(S.read_cell(c))
        progs = {program_id(program_of(e)) for e in eps if (program_of(e) or "").strip()}
        out.append({"tier": label or c.tier, "model": c.model, "task": c.task,
                    "band": band(c.model), "params_b": BY_KEY[c.model].params_b,
                    "succ": sum(1 for e in eps if e.get("success")), "n": len(eps),
                    "programs": len(progs),
                    # Per-scene outcomes, so a figure can re-derive the paired
                    # quantities the text quotes instead of a lookalike. The
                    # scene-level contrast is DISCORDANT pairs (one succeeded,
                    # the other did not); summing per-cell differences gives a
                    # different number -- 428/120 against the true 443/135 --
                    # and a figure disagreeing with its own sentence is worse
                    # than no figure.
                    "by_state": {str(e["state_id"]): bool(e.get("success"))
                                 for e in eps if e.get("state_id") is not None}})
    return out


def silent() -> dict:
    """Raising vs silent failing programs per API level, for Figure 2b.

    Uses silent_failure_report's own file sets and its own `raises` test, so
    the figure and the script that generates the quoted 51/70 cannot drift.
    Local files only; no hub access.
    """
    import silent_failure_report as sfr
    out = {}
    for label, files in sfr.SETS:
        recs = [r for f in files for r in json.loads((ROOT / f).read_text())]
        out[label] = {"raises": sum(sfr.raises(r) for r in recs), "n": len(recs),
                      "programs": [{"model": r["models"][0], "band": band(r["models"][0]),
                                    "task": r["task"], "raises": sfr.raises(r)}
                                   for r in recs]}
    (OUT / "silent.json").write_text(json.dumps(out, indent=1))

    # Repair distances at the two sensor levels: verified minimal edits only
    # (level L3_edit), the same population the paper's sensor-level figures use.
    red = json.loads((ROOT / "results/tags_reduced.json").read_text())
    sd = [{"pid": r["pid"], "model": r["models"][0], "band": band(r["models"][0]),
           "task": r["task"], "tier": r["tier"], "distance": r["distance"]}
          for r in red.values()
          if r.get("level") == "L3_edit" and r.get("distance") is not None]
    (OUT / "distances_sensor.json").write_text(json.dumps(sd, indent=1))
    return out


def silent_m1() -> list[dict]:
    """Raising vs silent failures AFTER the retry loop, for Figure 2b.

    CaP-X returns stdout and stderr after every attempt and lets the model
    write another program (its Sec. 3.2), up to 12 in all here, without
    resetting the simulator. Each failed scene is read with
    opencap.results.final_attempt_error, which -- corrected 2026-12-01 -- finds
    an error if ANY program the loop ran in that scene raised: CaP-X's final
    summary joins every attempt's stderr. (The stored `turns` list is sorted
    by dir name, not time, so the attempt order is not recoverable.)

    Unit, as at every other level: a model-task pair is one failing program,
    and it raises if ANY failed scene had a raising program (the 'any episode'
    rule of silent_failure_report). `raises` uses the same \\w*Error: pattern
    as the other levels. `raises_excl_time_limit` drops the simulator's own
    time-limit error, which the loop meets once earlier attempts have spent
    the step budget and which ends the loop before the model sees it, so it
    counts only errors shown to the model; the text quotes both.
    """
    from opencap.results import TIME_LIMIT, final_attempt_error
    S = open_store(M1)
    out = []
    for c in S.completed():
        failed = [e for e in S.read_cell(c) if not e.get("success")]
        if not failed:
            continue
        errs = [final_attempt_error(e) for e in failed]
        out.append({"model": c.model, "band": band(c.model), "task": c.task,
                    "failed_scenes": len(failed),
                    "raised_scenes": sum(bool(x) for x in errs),
                    "time_limit_scenes": sum(TIME_LIMIT in x for x in errs),
                    "raises": any(errs),
                    "raises_excl_time_limit": any(x and TIME_LIMIT not in x
                                                  for x in errs)})
    (OUT / "silent_m1.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    OUT.mkdir(exist_ok=True)
    silent()
    silent_m1()

    grid = cells(CANON)
    m1 = cells(M1, "M1")
    hint = [{**r, "arm": "frame_hint"} for r in cells(HINT)]
    sampled = []
    for k, spec in enumerate(SAMPLED, start=1):
        for r in cells(spec):
            sampled.append({**r, "draw": k})
    (OUT / "cells.json").write_text(json.dumps(
        {"grid": grid, "m1": m1, "frame_hint": hint, "sampled_cube_stack_s3": sampled}, indent=1))

    # Defect tags, exactly as cross_tier_report --no-truncated reads them.
    groups = ctr.load()
    tags = []
    for tier, recs in groups.items():
        for r in recs:
            # identical to cross_tier_report --no-truncated: drop only programs
            # that are cut mid-token AND carry nothing but `syntax`
            if r.get("truncated") and set(r["tags"]) <= {"syntax"}:
                continue
            fam_tags = [t for t in r["tags"] if t in FAMILY]
            tags.append({"tier": tier, "pid": r["pid"], "model": r["models"][0],
                         "band": band(r["models"][0]), "task": r["task"],
                         "tags": fam_tags,
                         "families": sorted({FAMILY[t] for t in fam_tags}),
                         "level": r.get("level")})
    (OUT / "tags.json").write_text(json.dumps(tags, indent=1))

    # S1 repair distances (the register's source: tags_seeded + failures_seeded).
    seeded = json.loads((ROOT / "results/tags_seeded.json").read_text())
    fails = {x["pid"]: x for x in json.loads((ROOT / "results/failures_seeded.json").read_text())}
    dist = [{"pid": r["pid"], "model": r["models"][0], "band": band(r["models"][0]),
             "task": r["task"], "distance": r["distance"],
             "succ": 30 - fails[r["pid"]]["n_episodes"]}
            for r in seeded if r.get("distance") is not None]
    (OUT / "distances.json").write_text(json.dumps(dist, indent=1))

    held = json.loads((ROOT / "results/heldout_scenes.json").read_text())
    (OUT / "heldout.json").write_text(json.dumps(
        [{k: r[k] for k in ("pid", "task", "model", "kind", "band", "in_sample",
                            "in_sample_n", "heldout", "heldout_n")} for r in held], indent=1))

    print(f"grid {len(grid)} cells, M1 {len(m1)}, hint {len(hint)}, sampled {len(sampled)}; "
          f"tags {len(tags)}; distances {len(dist)}; held-out {len(held)}")
    return 0


if __name__ == "__main__":
    if "--silent-only" in sys.argv:  # local files only, no hub access
        OUT.mkdir(exist_ok=True)
        print(silent())
        raise SystemExit(0)
    raise SystemExit(main())
