"""Share of failing programs that raise an exception, by API level.

    python3 scripts/silent_failure_report.py

A failure that raises stops the arm. A failure that does not raise runs to
completion and moves the arm incorrectly, which on hardware is the expensive
kind -- and it is the share for which a retry loop gets no error message.
(CaP-X's loop returns stdout and stderr after EVERY attempt and the model may
retry after a clean run, so this is not a hard cap on what it can recover.)

The number was quoted in docs/experiment-plan.md with no generator behind it
(27% / 60%). This is the generator. It re-derives 27% at the privileged API
exactly and 58% at the sensor levels, against the 60% that was written down --
so the written figure was close but not reproducible, which is the whole
reason for this file.

`error` in the export is the FIRST `*Error:` found anywhere in a program's
episodes, so a non-empty value means the program raised in at least one
scene. That is the right direction for the claim: it OVERCOUNTS raising and
therefore UNDERSTATES the silent share.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opencap.analysis import wilson  # noqa: E402

SETS = (("privileged API", ["results/failures_seeded.json"]),
        ("sensor API", ["results/failures_s3.json"]),
        ("sensor API, no example", ["results/failures_s4.json"]),
        ("both sensor levels", ["results/failures_s3.json",
                                "results/failures_s4.json"]))


def raises(rec: dict) -> bool:
    return bool((rec.get("error") or "").strip())


def main() -> int:
    print(f"{'level':<24}{'raises':>10}{'silent':>10}   {'silent share':>22}")
    for label, files in SETS:
        recs = [r for f in files for r in json.loads((ROOT / f).read_text())]
        up = sum(raises(r) for r in recs)
        n = len(recs)
        iv = wilson(n - up, n)
        print(f"{label:<24}{up:>4}/{n:<5}{n - up:>4}/{n:<5}   "
              f"{100 * iv.point:>8.0f}%  [{100 * iv.lo:.0f}, {100 * iv.hi:.0f}]")
    print("\nA program counts as raising if ANY of its episodes raised, so the")
    print("silent share is a lower bound.")

    # By model size. At the privileged API the silent share RISES with scale:
    # small models fail by crashing, large ones by running the wrong program.
    from opencap.models import BY_KEY

    def band(m: str) -> str:
        p = BY_KEY[m].params_b
        return "<=2B" if p <= 2 else "3-4B" if p <= 4 else "7-9B" if p < 12 else ">=12B"
    bands = ["<=2B", "3-4B", "7-9B", ">=12B"]
    print(f"\n{'silent share by size':<24}" + "".join(f"{b:>14}" for b in bands))
    for label, files in SETS:
        recs = [r for f in files for r in json.loads((ROOT / f).read_text())]
        cells = []
        for b in bands:
            R = [r for r in recs if band(r["models"][0]) == b]
            s = sum(not raises(r) for r in R)
            cells.append(f"{s}/{len(R)} {100 * s / len(R):.0f}%" if R else "-")
        print(f"{label:<24}" + "".join(f"{c:>14}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
