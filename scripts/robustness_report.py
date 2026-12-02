"""Robustness checks reported in the paper.

    python3 scripts/robustness_report.py            # local files only
    python3 scripts/robustness_report.py --hub      # also the hub-only checks

Every robustness number in the paper comes from here, from the same
local files the figures read (paper/figures/data/*.json and
results/*.json). Nothing is re-run; no GPU, no model, no simulator.

Sections, in the order the paper uses them:

  1. UNIT OF ANALYSIS. Privileged API vs retry loop over the 83 configurations
     both produced: the scene-level exact McNemar test on discordant scenes,
     the program-level sign test, and the magnitude-aware program-level tests
     (Wilcoxon signed-rank, sign-flip permutation of the
     mean, paired t, and a bootstrap interval of the mean difference).
  2. SUCCESS-RATE INTERVALS CLUSTERED BY PROGRAM (Figure 2a): a percentile
     bootstrap that resamples programs within a size band, against the Wilson
     interval over pooled scenes the figure used to draw.
  3. FAILURE TYPE. Silent share restricted to programs that score 0/30, and
     with programs cut off at the token limit removed; retry loop at the
     scene (episode) level and with the simulator's time-limit error not
     counted as raising; share of failing programs cut off at the token cap.
  4. REPAIR EFFORT. The formula; the sensor-level medians with the
     nut-insertion reference repairs and the 15 mid-token programs added;
     without comment lines; without the shared repair kit's lines.
  5. k-RUN ACCEPTANCE. Single-run success of every accepted sensor-level
     repair, from the verification log.
  6. COHORT ACCOUNTING for the 169 failing sensor-level programs.
  7. FRAME-CONVENTION HINT: every program whose score changed, with its
     baseline tags.
  8. (--hub) the ablation's moved programs split into code vs. execution
     changes, and the retry loop's programs-per-episode histogram.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from opencap.models import BY_KEY  # noqa: E402
from opencap.repair import looks_truncated, strip_markers  # noqa: E402

DATA = ROOT / "paper" / "figures" / "data"
RES = ROOT / "results"
BANDS = ["<=2B", "3-4B", "7-9B", ">=12B"]
TASKS = ["cube_lifting", "cube_stack", "spill_wipe", "nut_assembly"]


def band(m: str) -> str:
    p = BY_KEY[m].params_b
    return "<=2B" if p <= 2 else "3-4B" if p <= 4 else "7-9B" if p < 12 else ">=12B"


def jload(p: Path):
    return json.loads(p.read_text())


def head(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# --------------------------------------------------------------------------- #
def unit_of_analysis(cells: dict) -> None:
    from scipy import stats
    head("1. UNIT OF ANALYSIS: privileged API vs retry loop (83 configurations)")
    s1 = {(c["model"], c["task"]): c for c in cells["grid"] if c["tier"] == "S1"}
    pairs = [(s1[(c["model"], c["task"])], c) for c in cells["m1"]
             if (c["model"], c["task"]) in s1]
    d = np.array([a["succ"] - b["succ"] for a, b in pairs])
    sp = sr = 0
    for a, b in pairs:
        for st, ok in a["by_state"].items():
            o = b["by_state"].get(st)
            if o is not None:
                sp += ok and not o
                sr += o and not ok
    up, dn = int((d > 0).sum()), int((d < 0).sum())
    print(f"configurations {len(d)}; privileged ahead {up}, retry ahead {dn}, tied {len(d) - up - dn}")
    print(f"scene level (exact McNemar on discordant scenes): {sp} vs {sr}, "
          f"p = {stats.binomtest(sp, sp + sr).pvalue:.1e}")
    print(f"program level, sign test on non-tied programs:   {up} vs {dn}, "
          f"p = {stats.binomtest(up, up + dn).pvalue:.2f}")
    print(f"program level, Wilcoxon signed-rank:             "
          f"p = {stats.wilcoxon(d[d != 0]).pvalue:.3f}")
    rng = np.random.default_rng(0)
    null = (rng.choice([-1, 1], size=(200_000, len(d))) * d).mean(1)
    print(f"program level, sign-flip permutation of mean:    "
          f"p = {(np.abs(null) >= abs(d.mean())).mean():.3f}")
    print(f"program level, paired t:                         "
          f"p = {stats.ttest_1samp(d, 0).pvalue:.3f}")
    bs = rng.choice(d, size=(20_000, len(d))).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"mean difference {d.mean():+.2f} scenes per configuration "
          f"[95% bootstrap {lo:.1f}, {hi:.1f}] = {100 * d.mean() / 30:+.1f} points")
    print(f"per-program margins: privileged ahead sums {d[d > 0].sum()}, "
          f"retry ahead sums {-d[d < 0].sum()}")
    print(f"retry loop at 30/30: {sum(b['succ'] == 30 for _, b in pairs)} -> "
          f"{sum(b['succ'] < 30 for _, b in pairs)} failing configurations")


def clustered_intervals(cells: dict) -> None:
    head("2. SUCCESS RATE BY BAND: Wilson over scenes vs bootstrap over programs")
    from math import sqrt
    rng = np.random.default_rng(7)
    for key, src in (("S1", cells["grid"]), ("S3", cells["grid"]),
                     ("S4", cells["grid"]), ("M1", cells["m1"])):
        row = []
        for b in BANDS:
            C = [c for c in src if (key == "M1" or c["tier"] == key) and c["band"] == b]
            k, n = sum(c["succ"] for c in C), sum(c["n"] for c in C)
            p = k / n
            z = 1.96
            dd = 1 + z * z / n
            ctr = (p + z * z / (2 * n)) / dd
            h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
            r = np.array([c["succ"] / c["n"] for c in C])
            bs = rng.choice(r, size=(4000, len(r))).mean(1)
            row.append(f"{b} {100 * p:4.1f} W[{100 * (ctr - h):4.1f},{100 * (ctr + h):4.1f}] "
                       f"B[{100 * np.percentile(bs, 2.5):4.1f},{100 * np.percentile(bs, 97.5):4.1f}]")
        print(f"{key:3} " + " | ".join(row))


def failure_type(cells: dict) -> None:
    import silent_failure_report as sfr
    head("3. FAILURE TYPE: robustness of the silent share")
    sets = (("privileged API", "S1", "failures_seeded"),
            ("sensor API", "S3", "failures_s3"),
            ("sensor API, no example", "S4", "failures_s4"))
    for label, tier, f in sets:
        score = {(c["model"], c["task"]): c["succ"] for c in cells["grid"] if c["tier"] == tier}
        recs = jload(RES / f"{f}.json")
        z, nt, tr = [], [], []
        for b in BANDS:
            R = [r for r in recs if band(r["models"][0]) == b]
            Z = [r for r in R if score.get((r["models"][0], r["task"])) == 0]
            N = [r for r in R if not looks_truncated(r["code"])]
            z.append(f"{sum(not sfr.raises(r) for r in Z)}/{len(Z)}")
            nt.append(f"{sum(not sfr.raises(r) for r in N)}/{len(N)}")
            tr.append(f"{sum(looks_truncated(r['code']) for r in R)}/{len(R)}")
        print(f"{label}")
        print(f"   silent, 0/30 programs only     {z}")
        print(f"   silent, cut-off programs out   {nt}")
        print(f"   cut off at the token cap       {tr}  "
              f"(total {sum(looks_truncated(r['code']) for r in recs)}/{len(recs)})")
    m1 = jload(DATA / "silent_m1.json")
    print("retry loop, one unit per failing configuration (any failed scene raising -> raises)")
    for b in BANDS:
        R = [p for p in m1 if p["band"] == b]
        fs = sum(p["failed_scenes"] for p in R)
        rs = sum(p["raised_scenes"] for p in R)
        tl = sum(p["time_limit_scenes"] for p in R)
        print(f"   {b:6} silent {sum(not p['raises'] for p in R)}/{len(R)}, "
              f"without time-limit {sum(not p['raises_excl_time_limit'] for p in R)}/{len(R)} "
              f"(time-limit-only raisers {sum(p['raises'] and not p['raises_excl_time_limit'] for p in R)}); "
              f"failed scenes silent {fs - rs}/{fs} = {100 * (fs - rs) / fs:.0f}%, "
              f"without time-limit {fs - rs + tl}/{fs} = {100 * (fs - rs + tl) / fs:.0f}%")
    fs = sum(p["failed_scenes"] for p in m1)
    rs = sum(p["raised_scenes"] for p in m1)
    tl = sum(p["time_limit_scenes"] for p in m1)
    mixed = sum(0 < p["raised_scenes"] < p["failed_scenes"] for p in m1)
    print(f"   all    failed scenes silent {fs - rs}/{fs} = {100 * (fs - rs) / fs:.1f}%; "
          f"time-limit scenes {tl}; configurations mixing raising and silent scenes {mixed}")


# --------------------------------------------------------------------------- #
def _lines(s: str, drop_comments: bool = False) -> list[str]:
    out = [ln.strip() for ln in strip_markers(s).splitlines() if ln.strip()]
    return [ln for ln in out if not ln.startswith("#")] if drop_comments else out


def effort(a: str, b: str, drop_comments: bool = False) -> float:
    """opencap.repair.normalised_edit_distance, optionally without comments:
    1 - 2M / (L_orig + L_rep) over stripped non-blank lines (difflib ratio)."""
    x, y = _lines(a, drop_comments), _lines(b, drop_comments)
    if not x and not y:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(a=x, b=y, autojunk=False).ratio()


def strip_kit(code: str) -> str:
    """Drop the shared repair kit: the delimited kit block and `# kit` calls."""
    out, inkit = [], False
    for ln in code.splitlines():
        s = ln.strip()
        if re.match(r"#\s*-+\s*repair kit", s):
            inkit = True
            continue
        if re.match(r"#\s*-+\s*end repair kit", s):
            inkit = False
            continue
        if inkit or re.search(r"#\s*kit\b", ln):
            continue
        out.append(ln)
    return "\n".join(out)


def repair_effort() -> None:
    head("4. REPAIR EFFORT: formula and sensitivity (band medians)")
    print("effort = 1 - 2M/(L_orig + L_rep), M = matching lines (difflib), lines "
          "whitespace-stripped, blank lines and CaP-X block markers dropped, comments kept")
    minimal = {}
    for t in TASKS:
        minimal.update(jload(RES / "minimal" / f"{t}.json"))
    orig = {r["pid"]: r for f in ("failures_seeded", "failures_s3", "failures_s4")
            for r in jload(RES / f"{f}.json")}

    def med(rows):
        return " ".join(f"{np.median([d for b2, d in rows if b2 == b]):.2f}" for b in BANDS)

    seeded = jload(RES / "tags_seeded.json")
    P = [(band(r["models"][0]), r["pid"]) for r in seeded if r.get("distance") is not None]
    print(f"privileged API (n={len(P)})")
    print(f"   as reported        {med([(b, effort(orig[p]['code'], minimal[p]['code'])) for b, p in P])}")
    print(f"   without comments   {med([(b, effort(orig[p]['code'], minimal[p]['code'], True)) for b, p in P])}")
    red = jload(RES / "tags_reduced.json")
    for tier in ("S3", "S4", None):
        sel = [r for r in red.values() if tier is None or r["tier"] == tier]
        L3 = [r for r in sel if r["level"] == "L3_edit"]
        base = [(band(r["models"][0]), r["distance"]) for r in L3]
        nut = base + [(band(r["models"][0]), r["distance"]) for r in sel
                      if r["level"] == "L5_shared_reference"]
        allp = nut + [(band(r["models"][0]), 1.0) for r in sel if r["level"] is None]
        nocom = [(band(r["models"][0]), effort(orig[r["pid"]]["code"],
                                               minimal[r["pid"]]["code"], True)) for r in L3]
        nokit = [(band(r["models"][0]), effort(orig[r["pid"]]["code"],
                                               strip_kit(minimal[r["pid"]]["code"]))) for r in L3]
        print(f"{tier or 'both sensor levels'} (verified n={len(L3)})")
        print(f"   as reported (verified minimal)            {med(base)}")
        print(f"   + nut-insertion reference repairs (n={len(nut)})  {med(nut)}")
        print(f"   + mid-token programs scored 1.0 (n={len(allp)})   {med(allp)}")
        print(f"   without comments                          {med(nocom)}")
        print(f"   without the shared kit's lines            {med(nokit)}")
    L3 = [r for r in red.values() if r["level"] == "L3_edit"]
    kit = [r for r in L3 if "repair kit" in minimal[r["pid"]]["code"]
           or re.search(r"#\s*kit\b", minimal[r["pid"]]["code"])]
    n_kit = [len(_lines(minimal[r["pid"]]["code"])) - len(_lines(strip_kit(minimal[r["pid"]]["code"])))
             for r in kit]
    print(f"verified sensor repairs containing kit lines: {len(kit)}/{len(L3)} "
          f"({min(n_kit)}-{max(n_kit)} lines each); by task {Counter(r['task'] for r in kit)}")
    subs = Counter(k for r in red.values() for k in (r.get("substitutions") or {}))
    print(f"substitutions recorded per program: {dict(subs)}")


def acceptance() -> None:
    head("5. k-RUN ACCEPTANCE: single-run success of accepted sensor-level repairs")
    V = jload(RES / "reduced_verify.json")
    red = jload(RES / "tags_reduced.json")
    rows = []
    for pid, r in red.items():
        if r["level"] not in ("L3_edit", "L4_scene_limited"):
            continue
        acc = [e for e in V.get(pid, []) if e.get("accepted")]
        e = acc[-1]
        rows.append((r["task"], np.mean(e["scores"]) / 30, e["k_used"], bool(e.get("below_reference"))))
    x = np.array([r[1] for r in rows])
    print(f"accepted {len(rows)}: per-run success median {np.median(x):.2f} "
          f"IQR {np.percentile(x, 25):.2f}-{np.percentile(x, 75):.2f} min {x.min():.2f}")
    for t in ("cube_lifting", "cube_stack", "spill_wipe"):
        y = np.array([r[1] for r in rows if r[0] == t])
        k = [r[2] for r in rows if r[0] == t]
        print(f"   {t:13} n={len(y):3} median {np.median(y):.2f} IQR {np.percentile(y, 25):.2f}-"
              f"{np.percentile(y, 75):.2f} min {y.min():.2f}; runs used median {np.median(k):.0f} "
              f"max {max(k)}; flagged below reference {sum(r[3] for r in rows if r[0] == t)}")
    print("references the k values are calibrated on (verify_reduced_repair.py): lifting 86.8% "
          "per run (k=5); stacking plan-grasp v7pg 66.9% (k=12), text-prompt v7pg_text 60.2% "
          "(k=16); nut v8 87/90 (k=8); wiping 90/90 (k=1)")


def cohort() -> None:
    head("6. COHORT: the 169 failing sensor-level programs")
    s3, s4 = jload(RES / "failures_s3.json"), jload(RES / "failures_s4.json")
    for name, R in (("sensor API", s3), ("no example", s4)):
        c = Counter((r["models"][0], r["task"]) for r in R)
        dup = {k: v for k, v in c.items() if v > 1}
        print(f"{name}: {len(R)} programs over {len(c)} configurations; "
              f"configurations with >1 program: {dup}")
    red = jload(RES / "tags_reduced.json")
    print("repair level:", dict(Counter(r["level"] for r in red.values())))
    tag_only = [r for r in red.values() if r["level"] is None]
    print(f"mid-token, tag-only: {len(tag_only)} (by band "
          f"{dict(Counter(band(r['models'][0]) for r in tag_only))}); "
          f"tag denominator = {len(red) - len(tag_only)}")


def defect_families() -> None:
    from scipy.stats import fisher_exact
    head("6b. DEFECT FAMILIES: privileged vs sensor levels (Section 7, Table 3 caption)")
    T = jload(DATA / "tags.json")
    P = [t for t in T if t["tier"] == "S1"]
    S = [t for t in T if t["tier"] != "S1"]
    for fam in ("FRAME", "INTERFACE"):
        a, b = sum(fam in t["families"] for t in P), sum(fam in t["families"] for t in S)
        p = fisher_exact([[a, len(P) - a], [b, len(S) - b]]).pvalue
        mp = len({t["model"] for t in P if fam in t["families"]})
        ms = len({t["model"] for t in S if fam in t["families"]})
        print(f"{fam:9} {a}/{len(P)} -> {b}/{len(S)}, Fisher p = {p:.1e}; models {mp} -> {ms} of 21")
    print("failing programs per band: privileged", dict(Counter(t["band"] for t in P)),
          "sensor levels", dict(Counter(t["band"] for t in S)))


def frame_hint(cells: dict) -> None:
    head("7. FRAME-CONVENTION HINT: every program whose score changed")
    g = {(c["tier"], c["model"], c["task"]): c["succ"] for c in cells["grid"]}
    h = {(c["tier"], c["model"], c["task"]): c["succ"] for c in cells["frame_hint"]}
    red = jload(RES / "tags_reduced.json")
    for tier in ("S3", "S4"):
        print(f"{tier}: {sum(v for k, v in g.items() if k[0] == tier)} -> "
              f"{sum(v for k, v in h.items() if k[0] == tier)} scenes")
        for k in sorted(h):
            if k[0] == tier and g[k] != h[k]:
                tags = [r["tags"] for r in red.values()
                        if (r["tier"], r["models"][0], r["task"]) == k]
                print(f"   {k[1]:12} {k[2]:13} {g[k]:2} -> {h[k]:2}   baseline tags {tags}")


def hub_checks() -> None:
    from opencap import config  # noqa: F401  (loads .env)
    from opencap.repair import program_id, program_of
    from opencap.results import loop_attempts
    from opencap.store import open_store
    head("8a. ABLATION: moved programs, code change vs. execution change")
    conds = [("baseline", "abl-baseline"), ("numpy_off", "abl-numpyoff"),
             ("batch8", "abl-batch8"), ("prefix_on", "abl-prefixon"),
             ("workers1", "abl-workers1"), ("bigcap", "abl-bigcap-8192"),
             ("sampled", "abl-sampled-t07")]
    D = {}
    for n, s in conds:
        S = open_store(f"hf:savoji/capx-{s}")
        D[n] = {}
        for c in S.completed():
            eps = list(S.read_cell(c))
            pids = {program_id(program_of(e)) for e in eps if (program_of(e) or "").strip()}
            D[n][(c.model, c.task)] = (sum(1 for e in eps if e.get("success")), frozenset(pids))
    base = D["baseline"]
    print("grid:", sorted(base))
    for n, _ in conds[1:]:
        moved = [(k, base[k][0], D[n][k][0], "code" if D[n][k][1] != base[k][1] else "same code")
                 for k in base if k in D[n] and D[n][k][0] != base[k][0]]
        code = sum(1 for k in base if k in D[n] and D[n][k][1] != base[k][1])
        print(f"{n:10} moved {len(moved)}: {moved}; programs with different code {code}/10")
    head("8b. RETRY LOOP: programs written per episode (the loop's own counter)")
    S = open_store("hf:savoji/capx-m1-seeded")
    hist = Counter(loop_attempts(e) for c in S.completed() for e in S.read_cell(c))
    print(sorted(hist.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)))
    tot = sum(hist.values())
    multi = sum(v for k, v in hist.items() if k and k > 1)
    print(f"{multi} of {tot} episodes wrote more than one program ({100 * multi / tot:.1f}%)")


def main() -> int:
    cells = jload(DATA / "cells.json")
    unit_of_analysis(cells)
    clustered_intervals(cells)
    failure_type(cells)
    repair_effort()
    acceptance()
    cohort()
    defect_families()
    frame_hint(cells)
    if "--hub" in sys.argv:
        hub_checks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
