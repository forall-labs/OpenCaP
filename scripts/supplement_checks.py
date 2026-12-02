"""Supplementary checks reported in the paper.

    python3 scripts/supplement_checks.py              # local files only
    python3 scripts/supplement_checks.py --hub        # also the retry-loop log checks

Nothing is re-run: no GPU, no model, no simulator. Every number in the
sections below comes from here, from the same files the figures
read (paper/figures/data/*.json, results/*.json,
artifacts/second_rater/*) and, with --hub, the stored retry-loop episodes.

Sections, in the order the paper uses them:

  1. SILENT FAILURES AT THE SENSOR LEVELS under the same counting rules as the
     privileged API (Table 9): 0/30 only, cut-off programs left out, both
     together, and the cut-off counts.
  2. WITHIN-FAMILY CHECKS: silent share at the privileged API for Gemma-3 and
     for the Qwen checkpoints; success by band for the two Qwen series that
     cover every band (Qwen3 and Qwen3.5).
  3. SUCCESS WITHOUT CUT-OFF PROGRAMS, by band and level.
  4. UNIT OF ANALYSIS for pairs of settings that each run one program per
     configuration (privileged vs sensor API; sensor API with vs without the
     example): scene-level McNemar vs program-level sign and Wilcoxon tests.
  5. DEFECTS PER FAILING PROGRAM restricted to the 114 verified minimal
     sensor-level repairs (no reference substitutions).
  6. THE YES/NO DEFECT FORM ON THE 60-PROGRAM RELIABILITY SAMPLE, for the
     original tags, the same rater's blind re-tag and the independent rater.
  7. (--hub) THE RETRY LOOP AND ERROR MESSAGES. CaP-X's final summary joins
     the stderr of EVERY attempt (trial.py: stderr = "\\n\\n".join(stderr_history)),
     so opencap.results.final_attempt_error finds an error if ANY attempt in
     the episode raised, not only the last one. The simulator's time-limit
     error ends the loop before the model is prompted (trial.py breaks on
     "terminated episode" before _handle_multi_turn_step), so the model never
     sees it. This section counts, per episode, whether an error message
     reached the model, and how often such episodes ended in success.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from opencap.models import BY_KEY  # noqa: E402
from opencap.repair import looks_truncated  # noqa: E402

DATA = ROOT / "paper" / "figures" / "data"
RES = ROOT / "results"
BANDS = ["<=2B", "3-4B", "7-9B", ">=12B"]
FILES = {"S1": "failures_seeded", "S3": "failures_s3", "S4": "failures_s4"}
NAMES = {"S1": "privileged API", "S3": "sensor API", "S4": "sensor API, no example"}


def band(m: str) -> str:
    p = BY_KEY[m].params_b
    return "<=2B" if p <= 2 else "3-4B" if p <= 4 else "7-9B" if p < 12 else ">=12B"


def jload(p: Path):
    return json.loads(p.read_text())


def head(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def raises(r: dict) -> bool:          # silent_failure_report.raises
    return bool((r.get("error") or "").strip())


def series(m: str) -> str:
    return ("gemma3" if m.startswith("gemma3") else "qwen35" if m.startswith("qwen35")
            else "qwen3vl" if m.startswith("qwen3vl") else "coder" if "coder" in m
            else "qwen3")


# --------------------------------------------------------------------------- #
def silent_sensor(cells: dict) -> None:
    head("1. SILENT FAILURES BY BAND UNDER EACH COUNTING RULE (Table 9)")
    score = {(c["tier"], c["model"], c["task"]): c["succ"] for c in cells["grid"]}
    recs = {t: jload(RES / f"{f}.json") for t, f in FILES.items()}
    recs["S3+S4"] = recs["S3"] + recs["S4"]
    for t in ("S1", "S3", "S4", "S3+S4"):
        R = recs[t]

        def tier(r):
            return r.get("tier") or t

        def zero(r):
            return score.get((tier(r) if t != "S1" else "S1", r["models"][0], r["task"])) == 0

        rows = {"all": [], "zero": [], "notrunc": [], "zero_notrunc": [], "trunc": []}
        for b in BANDS:
            B = [r for r in R if band(r["models"][0]) == b]
            sel = {"all": B, "zero": [r for r in B if zero(r)],
                   "notrunc": [r for r in B if not looks_truncated(r["code"])],
                   "zero_notrunc": [r for r in B if zero(r) and not looks_truncated(r["code"])]}
            for k, S in sel.items():
                rows[k].append((sum(not raises(r) for r in S), len(S)))
            rows["trunc"].append((sum(looks_truncated(r["code"]) for r in B), len(B)))
        print(f"{NAMES.get(t, 'both sensor levels')} (n={len(R)})")
        for k, v in rows.items():
            tot = (sum(a for a, _ in v), sum(n for _, n in v))
            iv = "  ".join(f"[{100 * wilson(a, n)[0]:.0f},{100 * wilson(a, n)[1]:.0f}]" for a, n in v)
            print(f"   {k:13} " + "  ".join(f"{a}/{n}" for a, n in v)
                  + f"   total {tot[0]}/{tot[1]}   Wilson {iv}")


def within_family(cells: dict) -> None:
    head("2. WITHIN-FAMILY CHECKS")
    S1 = jload(RES / "failures_seeded.json")
    for fam, pred in (("Gemma-3", lambda m: series(m) == "gemma3"),
                      ("Qwen (all four series)", lambda m: series(m) != "gemma3"),
                      ("Qwen3 + Qwen3.5", lambda m: series(m) in ("qwen3", "qwen35"))):
        R = [r for r in S1 if pred(r["models"][0])]
        by = [(sum(not raises(r) for r in R if band(r["models"][0]) == b),
               sum(band(r["models"][0]) == b for r in R)) for b in BANDS]
        print(f"privileged silent, {fam:24} " + "  ".join(f"{a}/{n}" for a, n in by)
              + f"   total {sum(a for a, _ in by)}/{len(R)}")
    print("success by band (scenes solved / scenes), series that cover every band")
    for fam in ("qwen3", "qwen35"):
        for lab, src, tier in (("privileged", cells["grid"], "S1"), ("sensor", cells["grid"], "S3"),
                               ("no example", cells["grid"], "S4"), ("retry loop", cells["m1"], None)):
            C = [c for c in src if series(c["model"]) == fam and (tier is None or c["tier"] == tier)]
            row = []
            for b in BANDS:
                B = [c for c in C if c["band"] == b]
                k, n = sum(c["succ"] for c in B), sum(c["n"] for c in B)
                ms = sorted({c["model"] for c in B})
                row.append(f"{100 * k / n:5.1f}% ({len(ms)}m)" if n else "   --   ")
            print(f"   {fam:7} {lab:11} " + " | ".join(row))
    G = [c for c in cells["grid"] if series(c["model"]) == "gemma3"]
    for tier in ("S1", "S3", "S4"):
        C = [c for c in G if c["tier"] == tier]
        print(f"   gemma3  {tier}: {100 * sum(c['succ'] for c in C) / sum(c['n'] for c in C):.1f}%")


def success_without_cutoff(cells: dict) -> None:
    head("3. SUCCESS RATE WITH CUT-OFF PROGRAMS LEFT OUT; zero-score bands (Figure 2a)")
    for tier in ("S1", "S3", "S4"):
        for b in BANDS:
            C = [c for c in cells["grid"] if c["tier"] == tier and c["band"] == b]
            if C and not any(c["succ"] for c in C):
                n = len(C)
                print(f"{NAMES[tier]:24} {b:6} all {n} programs at 0: one-sided 95% exact bound "
                      f"on the share of programs solving any scene = {100 * (1 - 0.05 ** (1 / n)):.1f}%")
    for tier, f in FILES.items():
        cut = {(r["models"][0], r["task"]) for r in jload(RES / f"{f}.json")
               if looks_truncated(r["code"])}
        row = []
        for b in BANDS:
            C = [c for c in cells["grid"] if c["tier"] == tier and c["band"] == b]
            K = [c for c in C if (c["model"], c["task"]) not in cut]
            row.append(f"{100 * sum(c['succ'] for c in C) / sum(c['n'] for c in C):4.1f}% -> "
                       f"{100 * sum(c['succ'] for c in K) / max(1, sum(c['n'] for c in K)):4.1f}% "
                       f"({len(C) - len(K)} out)")
        print(f"{NAMES[tier]:24} " + " | ".join(row))


def unit_pairs(cells: dict) -> None:
    from scipy import stats
    head("4. UNIT OF ANALYSIS FOR SINGLE-PROGRAM PAIRS")
    g = {(c["tier"], c["model"], c["task"]): c for c in cells["grid"]}
    for a, b in (("S1", "S3"), ("S3", "S4"), ("S1", "S4")):
        keys = sorted({(m, t) for (tr, m, t) in g if tr == a} & {(m, t) for (tr, m, t) in g if tr == b})
        d, sa, sb = [], 0, 0
        for k in keys:
            A, B = g[(a, *k)], g[(b, *k)]
            d.append(A["succ"] - B["succ"])
            for st, ok in A["by_state"].items():
                o = B["by_state"].get(st)
                if o is not None:
                    sa += ok and not o
                    sb += o and not ok
        d = np.array(d)
        up, dn = int((d > 0).sum()), int((d < 0).sum())
        w = stats.wilcoxon(d[d != 0]).pvalue if (d != 0).sum() else float("nan")
        print(f"{NAMES[a]} vs {NAMES[b]}: {len(keys)} configurations")
        print(f"   by scene  : {sa} vs {sb}, exact McNemar p = {stats.binomtest(sa, sa + sb).pvalue:.1e}")
        print(f"   by program: {up} vs {dn} ({len(d) - up - dn} tied), sign p = "
              f"{stats.binomtest(up, up + dn).pvalue:.1e}, Wilcoxon p = {w:.1e}")


def defects_verified() -> None:
    head("5. DISTINCT DEFECTS PER FAILING PROGRAM, sensor levels, by repair set")
    T = jload(DATA / "tags.json")
    red = jload(RES / "tags_reduced.json")
    lvl = {pid: r["level"] for pid, r in red.items()}
    for lab, sel in (("privileged API", lambda t: t["tier"] == "S1"),
                     ("sensor levels, all tagged (n=154)", lambda t: t["tier"] != "S1"),
                     ("sensor levels, verified minimal only",
                      lambda t: t["tier"] != "S1" and lvl.get(t["pid"]) == "L3_edit")):
        S = [t for t in T if sel(t)]
        print(f"{lab:38} n={len(S):3}  " + "  ".join(
            f"{b} {np.mean([len(t['tags']) for t in S if t['band'] == b]):.2f}"
            f" (n={sum(t['band'] == b for t in S)})" for b in BANDS))


def rater_sample() -> None:
    head("6. NEEDING >=3 CAUSES ON THE 60-PROGRAM RELIABILITY SAMPLE")
    # Same sources and filtering as scripts/score_second_rater.py (filed_tags,
    # tags restricted to the taxonomy, one count per distinct tag), so the
    # means reproduce the count gap quoted in the paper (2.80 vs 3.43 filed).
    from score_second_rater import filed_tags
    from opencap.editclass import FAMILY
    pk = ROOT / "artifacts" / "second_rater"
    key = jload(pk / "key.json")
    filed = filed_tags()
    retag = jload(pk / "retag_session2.json")
    with open(pk / "answers_codex.csv") as fh:
        codex = {row["id"]: [x.strip() for x in (row["tags"] or "").split(";") if x.strip()]
                 for row in csv.DictReader(fh)}

    def clean(ts):
        return [t for t in ts if t in FAMILY]

    for lab, get in (("original tags", lambda i: clean(filed.get(key[i]["pid"], {}).get("tags", []))),
                     ("blind re-tag", lambda i: clean(retag[i])),
                     ("independent rater", lambda i: clean(codex[i]))):
        out = []
        for side, pred in (("privileged", lambda i: key[i]["tier"] == "S1"),
                           ("sensor", lambda i: key[i]["tier"] != "S1")):
            ids = [i for i in key if pred(i)]
            k = sum(len(set(get(i))) >= 3 for i in ids)
            mean = np.mean([len(set(get(i))) for i in ids])
            out.append(f"{side} {k}/{len(ids)} >=3 (mean {mean:.2f})")
        print(f"{lab:18} " + " | ".join(out))


def retry_errors() -> None:
    from scipy.stats import fisher_exact
    from opencap import config  # noqa: F401  (loads .env)
    from opencap.results import TIME_LIMIT, final_attempt_error, loop_attempts
    from opencap.store import open_store
    head("7. RETRY LOOP: did an error message reach the model, and did the episode succeed?")
    S = open_store("hf:savoji/capx-m1-seeded")
    X = Counter()
    XB = defaultdict(Counter)
    for c in S.completed():
        for e in S.read_cell(c):
            err = final_attempt_error(e)     # any attempt's error (joined stderr)
            shown = bool(err) and TIME_LIMIT not in err
            multi = (loop_attempts(e) or 0) > 1
            k = (shown, multi, bool(e.get("success")))
            X[k] += 1
            XB[band(c.model)][k] += 1
    tot = sum(X.values())
    solved = sum(v for k, v in X.items() if k[2])
    err_eps = sum(v for k, v in X.items() if k[0])
    err_ok = sum(v for k, v in X.items() if k[0] and k[2])
    first_ok = X[(False, False, True)]
    print(f"episodes {tot}; solved {solved}")
    print(f"an error message reached the model in {err_eps} episodes; {err_ok} of them ended solved "
          f"({100 * err_ok / err_eps:.1f}%)")
    print(f"solved without any error message: {solved - err_ok} "
          f"(by the first and only program: {first_ok}; after several programs: "
          f"{solved - err_ok - first_ok})")
    a = X[(True, True, True)]
    b = X[(True, True, False)]
    c_ = X[(False, True, True)]
    d = X[(False, True, False)]
    print(f"episodes with more than one program: error message {a}/{a + b} solved; "
          f"none {c_}/{c_ + d} solved; Fisher p = {fisher_exact([[a, b], [c_, d]]).pvalue:.1e}")
    for B in BANDS:
        C = XB[B]
        e_n = sum(v for k, v in C.items() if k[0])
        e_ok = sum(v for k, v in C.items() if k[0] and k[2])
        n_n = sum(v for k, v in C.items() if not k[0] and k[1])
        n_ok = sum(v for k, v in C.items() if not k[0] and k[1] and k[2])
        print(f"   {B:6} error message: {e_ok}/{e_n} solved | several programs, no error "
              f"message: {n_ok}/{n_n} solved | solved by first program {C[(False, False, True)]}")


def main() -> int:
    cells = jload(DATA / "cells.json")
    silent_sensor(cells)
    within_family(cells)
    success_without_cutoff(cells)
    unit_pairs(cells)
    defects_verified()
    rater_sample()
    if "--hub" in sys.argv:
        retry_errors()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
