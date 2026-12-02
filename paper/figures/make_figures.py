"""Render every data figure in the paper from figures/data/*.json.

    python3 paper/figures/make_figures.py [--preview DIR]

Needs matplotlib + numpy only; run collect_data.py first. Figure 1 (the
overview schematic) is TikZ: figures/fig_overview.tex, built by build_overview.sh.

Conventions this file keeps:

1. NO CODES ON THE PAGE. The stores key the API levels as S1/S3/S4 and the
   retry loop as M1. Every label a reader sees comes from LBL below.
2. NO RESCALING IN LATEX. save() fits each figure to the exact column or text
   width of the AAAI style, so \\includegraphics[width=\\columnwidth] is a
   no-op and 7pt here is 7pt on the page.
3. ONE COLOUR PER API LEVEL, EVERYWHERE, introduced in Figure 1:
   privileged = purple, sensor = dark brick red, sensor without the example =
   magenta, retry loop = orange. All four pass the
   categorical checks on ALL pairs, light mode (worst CVD dE 15.6, magenta vs
   brick; worst normal-vision dE 19.6; all >= 3:1 on white). Every level is a
   solid line; the marker shape (circle, square, triangle, diamond) is the
   secondary encoding.
4. LEGENDS, NOT LABELS ON LINES. One shared legend above a multi-panel
   figure; text inside a plot only where it names a region, never a series.
"""
from __future__ import annotations

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE

INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#e8e8e8", "#9a9a9a"
SHADE = "#f3f3f3"
COL = {"S1": "#615ced", "S3": "#8c2f20", "S4": "#c0168f", "M1": "#d97706"}
MARK = {"S1": "o", "S3": "s", "S4": "^", "M1": "D"}
MS = {"o": 3.8, "s": 3.6, "^": 4.4, "D": 3.4}  # equal visual weight per shape
LBL = {"S1": "privileged API", "S3": "sensor API",
       "S4": "sensor API, no example", "M1": "retry loop"}

BANDS = ["<=2B", "3-4B", "7-9B", ">=12B"]
BAND_LBL = ["≤2B", "3–4B", "7–9B", "≥12B"]
TASKS = ["cube_lifting", "cube_stack", "spill_wipe", "nut_assembly"]
TASK_LBL = {"cube_lifting": "Lift", "cube_stack": "Stack",
            "spill_wipe": "Wipe", "nut_assembly": "Nut"}
FAMS = ["FRAME", "INTERFACE", "STRUCTURE", "TRAJECTORY", "SEMANTIC", "SYNTAX"]
NAME = {  # the model's own release name, as on its model card
    "qwen3-0.6b": "Qwen3-0.6B", "qwen35-0.8b": "Qwen3.5-0.8B",
    "qwen25-coder-1.5b": "Qwen2.5-Coder-1.5B", "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3vl-2b": "Qwen3-VL-2B", "qwen35-2b": "Qwen3.5-2B",
    "qwen25-coder-3b": "Qwen2.5-Coder-3B", "qwen3-4b": "Qwen3-4B",
    "qwen3vl-4b": "Qwen3-VL-4B", "gemma3-4b": "Gemma-3-4B",
    "qwen35-4b": "Qwen3.5-4B", "qwen25-coder-7b": "Qwen2.5-Coder-7B",
    "qwen3-8b": "Qwen3-8B", "qwen3vl-8b": "Qwen3-VL-8B", "qwen35-9b": "Qwen3.5-9B",
    "gemma3-12b": "Gemma-3-12B", "qwen3-14b": "Qwen3-14B",
    "gemma3-27b": "Gemma-3-27B", "qwen35-27b": "Qwen3.5-27B",
    "qwen3-32b": "Qwen3-32B", "qwen3vl-32b": "Qwen3-VL-32B"}

# AAAI 2027 style, letterpaper, measured from the class itself.
COLUMN_IN = 239.39438 / 72.0
TEXT_IN = 505.89 / 72.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 7.0, "axes.titlesize": 7.0, "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.8,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "axes.titlepad": 4,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 0, "xtick.minor.size": 0,
    "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.6, "legend.borderaxespad": 0.2,
    "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Bars are solid colours: the four API colours pass the CVD checks on all
# pairs; patterns were harder to read.

PREVIEW = None  # set by --preview DIR: also write 300-dpi PNGs there


def save(fig, name, width="col", pad=0.015):
    """Write the figure at exactly the width it will occupy on the page.

    matplotlib's tight bbox crops whatever margin is left over, so a figure
    declared at 7.0in can arrive as 6.6in and LaTeX then stretches it back,
    enlarging every font with it. Measure the cropped box and rescale the
    canvas until it matches the target, so the PDF goes in at 1:1.
    """
    target = TEXT_IN if width == "text" else COLUMN_IN
    fig.set_dpi(600)    # text measured at 100 dpi runs ~12% narrower than in the PDF
    for _ in range(8):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        cur = bb.width + 2 * pad
        if abs(cur - target) < 0.003:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * (target / cur), h, forward=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=pad)
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=300,
                    bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def load(name):
    return json.loads((DATA / name).read_text())


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def boot_ci(xs, b=4000, seed=7):
    xs = np.asarray(xs, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(xs, size=(b, len(xs)), replace=True).mean(1)
    return xs.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def panel(ax, letter, text):
    """Bold panel letter as "a)", then a short title, left-aligned above the axes."""
    ax.set_title(f"$\\mathbf{{{letter})}}$  {text}", loc="left")


def top_legend(fig, keys, y=1.0, ncol=None, marker=True):
    """One legend for the whole figure, centred above the panels."""
    hs = [Line2D([], [], color=COL[k], lw=1.5,
                 marker=MARK[k] if marker else None, ms=MS[MARK[k]] + 0.4,
                 mfc=COL[k], mec="white", mew=0.6) for k in keys]
    fig.legend(hs, [LBL[k] for k in keys], loc="lower center",
               bbox_to_anchor=(0.5, y), ncol=ncol or len(keys),
               handlelength=2.2)


def bar_legend(fig, keys, y=1.0):
    hs = [Patch(facecolor=COL[k], edgecolor="white", lw=0) for k in keys]
    fig.legend(hs, [LBL[k] for k in keys], loc="lower center",
               bbox_to_anchor=(0.5, y), ncol=len(keys), handlelength=1.6,
               handleheight=1.0)


def level_bars(ax, pos, vals, key, w, floor, horizontal=False):
    """Bars for one API level, grown from `floor` (just below 0) rather than
    from 0, so a value of exactly 0 still shows as a short stub that reaches
    the 0 gridline instead of vanishing."""
    vals = np.asarray(vals, float)
    kw = dict(color=COL[key], edgecolor="white", lw=0.6, zorder=3)
    if horizontal:
        ax.barh(pos, vals - floor, height=w, left=floor, **kw)
    else:
        ax.bar(pos, vals - floor, width=w, bottom=floor, **kw)


def zero_floor(ax, floor, top, step, horizontal=False):
    """Axis from `floor` to `top`, ticks from 0 only, so 0 sits above the spine."""
    ticks = np.arange(0, top + 1e-9, step)
    if horizontal:
        ax.set_xlim(floor, top)
        ax.set_xticks(ticks)
    else:
        ax.set_ylim(floor, top)
        ax.set_yticks(ticks)


def band_x(cells):
    """Each size band sits at the median size of the models in it."""
    size = {c["model"]: c["params_b"] for c in cells}
    return [float(np.median([s for m, s in size.items()
                             if band_of(s) == b])) for b in BANDS]


def band_of(p):
    return "<=2B" if p <= 2 else "3-4B" if p <= 4 else "7-9B" if p < 12 else ">=12B"


def log_size_axis(ax, xlabel=True):
    ax.set_xscale("log", base=2)
    # band medians sit at 1.6, 4, 8 and 27B; half an octave of margin each side
    ax.set_xlim(1.15, 38)
    ax.xaxis.set_major_locator(FixedLocator([2, 4, 8, 16, 32]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["2", "4", "8", "16", "32"])
    if xlabel:
        ax.set_xlabel("Model size (B parameters)", labelpad=2)


# --------------------------------------------------------------------------- #
# Figure 2: the cost of going small, measured four ways
# --------------------------------------------------------------------------- #
def fig_scaling():
    """Four panels on one log-size axis. (a) is what a benchmark reports; (b)-(d)
    are three costs of going smaller it cannot express, per API level. The retry
    loop appears in (a) and (b) only: its failing programs were never repaired
    or tagged, so (c) and (d) cannot be measured for it. Points pool a size
    band and sit at the band's median size; ribbons are 95% intervals (IQR in
    c)."""
    grid = load("cells.json")
    cells, m1 = grid["grid"], grid["m1"]
    progs = load("silent.json")
    m1_silent = load("silent_m1.json")
    tags = load("tags.json")
    d_priv = load("distances.json")
    d_sens = load("distances_sensor.json")
    X = band_x(cells)

    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.85),
                            gridspec_kw={"wspace": 0.42, "left": 0.06,
                                         "right": 0.995, "top": 0.86,
                                         "bottom": 0.22})

    def series(ax, key, ys, lo, hi):
        ys, lo, hi = map(np.asarray, (ys, lo, hi))
        ax.fill_between(X, lo, hi, color=COL[key], alpha=0.13, lw=0, zorder=2)
        ax.plot(X, ys, color=COL[key], lw=1.5, marker=MARK[key],
                ms=MS[MARK[key]], mfc=COL[key], mec="white", mew=0.6, zorder=4)

    # (a) success rate, per level (per-model values are in the heatmap figure).
    # The point is the pooled scene rate a benchmark reports; the interval is
    # a percentile bootstrap that resamples PROGRAMS within the band, because
    # the 30 scenes of one program are not independent (Section 3). A Wilson
    # interval over pooled scenes, drawn here until the 2026-11-30 revision,
    # was 3-4x too narrow (scripts/robustness_report.py, section 2). A band in
    # which every program scores 0 has a zero-width interval.
    ax = axs[0]
    for key, src in (("S1", cells), ("M1", m1), ("S3", cells), ("S4", cells)):
        ys, lo, hi = [], [], []
        for b in BANDS:
            C = [c for c in src if c["tier"] == key and c["band"] == b]
            p = sum(c["succ"] for c in C) / sum(c["n"] for c in C)
            _, l, h = boot_ci([c["succ"] / c["n"] for c in C])
            ys.append(100 * p); lo.append(100 * l); hi.append(100 * h)
        series(ax, key, ys, lo, hi)
    ax.set_ylim(-3, 80)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Success rate (%)", labelpad=2)
    panel(ax, "a", "Success rate")

    # (b) share of failing programs that never raise
    ax = axs[1]
    for key, label in (("S1", "privileged API"), ("M1", "retry loop"),
                       ("S3", "sensor API"), ("S4", "sensor API, no example")):
        # retry loop: one model-task pair = one failing program, raising if
        # ANY program it ran in a failed scene raised (CaP-X's summary joins
        # every attempt's stderr; collect_data.silent_m1, and
        # scripts/supplement_checks.py section 7)
        P = m1_silent if key == "M1" else progs[label]["programs"]
        ys, lo, hi = [], [], []
        for b in BANDS:
            R = [p for p in P if p["band"] == b]
            p, l, h = wilson(sum(not r["raises"] for r in R), len(R))
            ys.append(100 * p); lo.append(100 * l); hi.append(100 * h)
        series(ax, key, ys, lo, hi)
        if key == "M1":
            # Open diamonds: only errors the model was shown. The simulator's
            # time-limit error -- met because the loop never resets the scene
            # -- ends the loop before the model is prompted, so it is left
            # out. The series is joined by a thin line
            # so its rise at >=12B reads as one curve; markers are drawn only
            # where it differs, so an open marker never sits on a filled one.
            y1s = []
            for b in BANDS:
                R = [p for p in P if p["band"] == b]
                y1s.append(100 * sum(not r["raises_excl_time_limit"] for r in R) / len(R))
            ax.plot(X, y1s, color=COL[key], lw=0.8, zorder=3)
            for x, y0, y1 in zip(X, ys, y1s):
                if abs(y1 - y0) > 0.5:
                    ax.plot([x], [y1], ls="none", marker=MARK[key],
                            ms=MS[MARK[key]], mfc="white", mec=COL[key],
                            mew=0.9, zorder=5)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Failures that never raise (%)", labelpad=2)
    panel(ax, "b", "Silent failures")

    # (c) correction effort: median share of lines the verified repair changed
    ax = axs[2]
    for key, D in (("S1", d_priv),
                   ("S3", [r for r in d_sens if r["tier"] == "S3"]),
                   ("S4", [r for r in d_sens if r["tier"] == "S4"])):
        ys, lo, hi = [], [], []
        for b in BANDS:
            v = 100 * np.array([r["distance"] for r in D if r["band"] == b])
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ys.append(med); lo.append(q1); hi.append(q3)
        series(ax, key, ys, lo, hi)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Lines changed by repair (%)", labelpad=2)
    panel(ax, "c", "Effort to fix a failure")

    # (d) distinct defects per failing program
    ax = axs[3]
    for key, sel in (("S1", {"S1"}), ("S3", {"S3"}), ("S4", {"S4"})):
        ys, lo, hi = [], [], []
        for b in BANDS:
            m, l, h = boot_ci([len(r["tags"]) for r in tags
                               if r["tier"] in sel and r["band"] == b])
            ys.append(m); lo.append(l); hi.append(h)
        series(ax, key, ys, lo, hi)
    ax.set_ylim(0, 5.5)  # sensor API at 3-4B reaches 5.39
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Distinct defects", labelpad=2)
    panel(ax, "d", "Defects per failure")

    for ax in axs:
        log_size_axis(ax)
    top_legend(fig, ["S1", "S3", "S4", "M1"], y=0.955)
    save(fig, "fig_scaling", width="text")


# --------------------------------------------------------------------------- #
# Figure 4: the unit of analysis decides the comparison
# --------------------------------------------------------------------------- #
def side_by_side(n, r=0.85):
    """Offsets, in data units, that set n coincident points side by side
    (a sunflower spiral) so each program stays one dot of one size."""
    if n == 1:
        return [(0.0, 0.0)]
    g = np.pi * (3 - np.sqrt(5))
    return [(r * np.sqrt(i + 0.5) * np.cos(i * g),
             r * np.sqrt(i + 0.5) * np.sin(i * g)) for i in range(n)]


def fig_unit():
    """(a) Every program whose score moved between the privileged API and the
    retry loop, one dot each: programs do not drift, they swing. The 44 that
    did not move (43 of them 0/30 in both) are left out and counted in the
    caption; drawn at one point they swamped the panel. (b) The same moved
    units counted two ways: by scene, the privileged API wins overwhelmingly;
    by program, which is what was actually drawn, it does not."""
    cells = load("cells.json")
    s1 = {(c["model"], c["task"]): c for c in cells["grid"] if c["tier"] == "S1"}
    pairs = [(s1[k], c) for c in cells["m1"]
             if (k := (c["model"], c["task"])) in s1]
    moved = [(a, b) for a, b in pairs if a["succ"] != b["succ"]]
    up = sum(1 for a, b in moved if b["succ"] > a["succ"])
    dn = len(moved) - up

    fig = plt.figure(figsize=(3.33, 1.74))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.62,
                          left=0.12, right=0.98, top=0.82, bottom=0.20)

    # (a) paired scatter of the programs that moved, one dot per program
    ax = fig.add_subplot(gs[0])
    cnt = defaultdict(int)
    for a, b in moved:
        cnt[(a["succ"], b["succ"])] += 1
    ax.plot([0, 30], [0, 30], color=AXIS, lw=0.7, ls=(0, (2.5, 2)), zorder=1)
    for (x, y), n in cnt.items():
        key = "M1" if y > x else "S1"
        for dx, dy in side_by_side(n):
            ax.scatter(x + dx, y + dy, s=10, color=COL[key], edgecolor="white",
                       linewidth=0.4, zorder=3)
    ax.set_xlim(-2.5, 32.5)
    ax.set_ylim(-2.5, 32.5)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 10, 20, 30])
    ax.set_box_aspect(1)
    ax.grid(True, axis="both")  # grid(axis=...) alone toggles, and hid the y grid
    ax.set_xlabel("Privileged API (of 30)", labelpad=2)
    ax.set_ylabel("Retry loop (of 30)", labelpad=2)
    panel(ax, "a", "Scenes solved per program")

    # (b) who is ahead among the units that moved, by scene and by program;
    # same height as (a), thin bars
    ax = fig.add_subplot(gs[1])
    ax.set_box_aspect(1)
    s_priv = s_retry = 0
    for a, b in pairs:
        for st, ok in a["by_state"].items():
            o = b["by_state"].get(st)
            if o is None:
                continue
            s_priv += ok and not o
            s_retry += o and not ok
    rows = [("By program", dn, up, "$p$ = 0.34"),
            ("By scene", s_priv, s_retry, "$p$ = 3×10$^{-39}$")]
    for i, (lab, a, b, ptxt) in enumerate(rows):
        fa = a / (a + b)
        for key, left, width in (("S1", 0, fa), ("M1", fa, 1 - fa)):
            ax.barh(i, width, left=left, height=0.30, color=COL[key],
                    edgecolor="white", lw=0.8)
        for x, n, ha in ((0.03, a, "left"), (0.97, b, "right")):
            ax.text(x, i, f"{n}", va="center", ha=ha, color="white",
                    fontsize=6.0, fontweight="bold")
        ax.text(1.0, i + 0.2, ptxt, va="bottom", ha="right", fontsize=6.3,
                color=INK2)
    ax.axvline(0.5, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_ylim(-0.6, 1.75)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_xlabel("Share of units that moved (%)", labelpad=2)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel(ax, "b", "Who is ahead")

    # each entry shows the dot of (a) and the bar of (b)
    hs = [(Line2D([], [], ls="none", marker="o", ms=4.0, color=COL[k]),
           Patch(facecolor=COL[k], edgecolor="white", lw=0))
          for k in ("S1", "M1")]
    fig.legend(hs, ["privileged API ahead", "retry loop ahead"],
               loc="lower center", bbox_to_anchor=(0.5, 0.925), ncol=2,
               handletextpad=0.4, handlelength=2.4, handleheight=1.0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    save(fig, "fig_unit")


# --------------------------------------------------------------------------- #
# Figure 5: what pass/fail cannot resolve
# --------------------------------------------------------------------------- #
def fig_interface():
    """(a) The 55 privileged-API programs that all score 0/30, by how much of
    each its verified repair changed: one published number, a one-line fix to a
    rewrite. (b) Success per task and level: the best task at the privileged
    API is the worst without it. (c) Which defect families failing programs
    carry, sorted by how far they move. (d) Frame defects at every size."""
    cells = load("cells.json")["grid"]
    tags = load("tags.json")
    zeros = [r for r in load("distances.json") if r["succ"] == 0]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.85),
                            gridspec_kw={"width_ratios": [0.85, 1.3, 1.0, 0.85],
                                         "wspace": 0.42, "left": 0.05,
                                         "right": 0.995, "top": 0.86,
                                         "bottom": 0.2})
    axs = list(axs)
    az = axs.pop(0)
    v = 100 * np.array([r["distance"] for r in zeros])
    edges = np.arange(0, 101, 10)
    hist, _ = np.histogram(v, bins=edges)
    az.bar(edges[:-1] + 5, hist, width=10, color=COL["S1"], edgecolor="white",
           lw=1.0, zorder=3)
    az.set_xlim(0, 100)
    az.set_xticks([0, 25, 50, 75, 100])
    az.set_ylim(0, max(hist) + 2)
    az.set_yticks(range(0, max(hist) + 2, 3))          # counts: whole numbers only
    az.set_xlabel("Lines changed by repair (%)", labelpad=2)
    az.set_ylabel("Programs", labelpad=2)
    panel(az, "a", f"{len(v)} programs, all 0/30")

    def rate(task, tier):
        C = [c for c in cells if c["task"] == task and c["tier"] == tier]
        return 100 * sum(c["succ"] for c in C) / sum(c["n"] for c in C)

    LEVELS = ("S1", "S3", "S4")

    def rate_all(tier):
        C = [c for c in cells if c["tier"] == tier]
        return 100 * sum(c["succ"] for c in C) / sum(c["n"] for c in C)

    # (b) success per task, then pooled over all four tasks (set apart)
    ax = axs[0]
    x = np.append(np.arange(len(TASKS)), len(TASKS) + 0.35)
    w = 0.26
    for j, key in enumerate(LEVELS):
        vals = [rate(t, key) for t in TASKS] + [rate_all(key)]
        level_bars(ax, x + (j - 1) * w, vals, key, w, floor=-3)
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax.axvspan(len(TASKS) - 0.325, x[-1] + 0.55, color=SHADE, lw=0, zorder=0)
    ax.set_xticks(x, [TASK_LBL[t] for t in TASKS] + ["All"])
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="x", length=0)
    zero_floor(ax, -3, 60, 20)
    ax.set_ylabel("Success rate (%)", labelpad=2)
    panel(ax, "b", "Success by task")

    # (c) defect families, every API level
    ax = axs[1]

    def share(tier, fam):
        R = [t for t in tags if t["tier"] == tier]
        return 100 * sum(fam in t["families"] for t in R) / len(R)

    # sorted by how far the family moves once privileged poses are withdrawn
    rows = sorted(FAMS, key=lambda f: (share("S3", f) + share("S4", f)) / 2
                  - share("S1", f))
    y = np.arange(len(rows))
    h = 0.27
    for j, key in enumerate(LEVELS):  # privileged on top within each family
        level_bars(ax, y + (1 - j) * h, [share(key, f) for f in rows], key, h,
                   floor=-5, horizontal=True)
    ax.set_yticks(y, [f.capitalize() for f in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    zero_floor(ax, -5, 100, 25, horizontal=True)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Failing programs with the defect (%)", labelpad=2)
    panel(ax, "c", "What fails")

    # (d) frame defects by model size, every API level
    ax = axs[2]
    xb = np.arange(len(BANDS))
    w = 0.26
    for j, key in enumerate(LEVELS):
        vals = []
        for b in BANDS:
            R = [t for t in tags if t["tier"] == key and t["band"] == b]
            vals.append(100 * sum("FRAME" in t["families"] for t in R) / len(R))
        level_bars(ax, xb + (j - 1) * w, vals, key, w, floor=-4)
    ax.set_xticks(xb, BAND_LBL)
    ax.tick_params(axis="x", length=0)
    zero_floor(ax, -4, 80, 20)
    ax.set_ylabel("With a frame defect (%)", labelpad=2)
    ax.set_xlabel("Model size", labelpad=2)
    panel(ax, "d", "Frame defects by size")

    bar_legend(fig, ["S1", "S3", "S4"], y=0.955)
    save(fig, "fig_interface", width="text")


# --------------------------------------------------------------------------- #
# Supplement figures
# --------------------------------------------------------------------------- #
def fig_heatmap():
    """Scenes solved, of 30, for every program: 21 models (rows, by size) x 4
    tasks x 4 settings. One hue, light to dark; zero is left blank so that the
    few non-zero cells at the sensor levels are what the eye finds."""
    C = load("cells.json")
    size = {c["model"]: c["params_b"] for c in C["grid"]}
    rows = sorted(size, key=lambda m: (size[m], m))
    tiers = [("S1", C["grid"]), ("S3", C["grid"]), ("S4", C["grid"]),
             ("M1", C["m1"])]
    val = np.full((len(rows), 16), np.nan)
    for j, (tier, src) in enumerate(tiers):
        for c in src:
            if c["tier"] == tier:
                val[rows.index(c["model"]), 4 * j + TASKS.index(c["task"])] = c["succ"]
    cmap = LinearSegmentedColormap.from_list(
        "seq", ["#f6f5fe", "#dddbfb", "#b8b4f6", "#8f89f1", "#615ced", "#433cc4",
                "#2c2690"])
    cmap.set_bad("white")
    shown = np.where(val == 0, np.nan, val)

    fig, ax = plt.subplots(figsize=(7.0, 3.25),
                           gridspec_kw={"left": 0.15, "right": 0.93,
                                        "top": 0.9, "bottom": 0.07})
    # zero and missing are both blank; missing is marked with a dash
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=30, aspect="auto")
    for i in range(len(rows)):
        for j in range(16):
            v = val[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=6,
                        color=MUTED)
            elif v > 0:
                ax.text(j, i, f"{int(v)}", ha="center", va="center",
                        fontsize=6.0, color="white" if v >= 15 else INK)
    # light cell grid
    ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="#ececec", lw=0.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(16), [TASK_LBL[t] for _ in tiers for t in TASKS],
                  fontsize=6.4)
    ax.set_yticks(range(len(rows)), [NAME[m] for m in rows], fontsize=6.4)
    for j, (tier, _) in enumerate(tiers):
        ax.text(4 * j + 1.5, -0.9, LBL[tier], ha="center", va="bottom",
                fontsize=7.0, fontweight="bold")
        if j:
            ax.axvline(4 * j - 0.5, color="white", lw=4)
            ax.axvline(4 * j - 0.5, color=AXIS, lw=0.6)
    # size-band separators
    for b0 in [i for i in range(1, len(rows))
               if band_of(size[rows[i]]) != band_of(size[rows[i - 1]])]:
        ax.axhline(b0 - 0.5, color=AXIS, lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.012)
    cb.set_label("Scenes solved, of 30 (blank = 0)", fontsize=6.6)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.2, length=0)
    save(fig, "fig_heatmap", width="text")


def fig_permodel():
    """Every model, privileged dot to sensor dot. (a) distinct defects per
    failing program; (b) share of failing programs with a frame defect. Rows
    are the 21 models by size; models below 3B are shaded. Single column,
    panels stacked, each with its own model axis."""
    tags = load("tags.json")
    C = load("cells.json")["grid"]
    size = {c["model"]: c["params_b"] for c in C}
    per = defaultdict(lambda: {"S1": [], "R": []})
    frame = defaultdict(lambda: {"S1": 0, "R": 0})
    for r in tags:
        k = "S1" if r["tier"] == "S1" else "R"
        per[r["model"]][k].append(len(r["tags"]))
        frame[r["model"]][k] += "FRAME" in r["families"]
    models = sorted(size, key=lambda m: (-size[m], m))   # largest at top
    y = np.arange(len(models))

    fig, axs = plt.subplots(2, 1, figsize=(3.33, 6.0),
                            gridspec_kw={"hspace": 0.24, "left": 0.27,
                                         "right": 0.985, "top": 0.95,
                                         "bottom": 0.065})

    def dumbbell(ax, a_vals, b_vals, span):
        for i, (a, b) in enumerate(zip(a_vals, b_vals)):
            if a is not None and b is not None:
                ax.plot([a, b], [i, i], color="#c8c8c8", lw=1.4, zorder=2)
            # Two values closer than a marker's width would hide the circle
            # under the square (otherwise Qwen3-VL-2B in (a) reads as missing
            # a marker), so coincident pairs are spread vertically.
            dy = 0.2 if (a is not None and b is not None
                         and abs(a - b) < 0.025 * span) else 0.0
            if a is not None:
                ax.plot(a, i - dy, "o", ms=3.8, color=COL["S1"], mec="white",
                        mew=0.5, zorder=4)
            if b is not None:
                ax.plot(b, i + dy, "s", ms=3.5, color=COL["S3"], mec="white",
                        mew=0.5, zorder=4)
        small = [i for i, m in enumerate(models) if size[m] < 3]
        ax.axhspan(min(small) - 0.5, max(small) + 0.5, color=SHADE, lw=0,
                   zorder=0)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0, labelsize=6.3, pad=2)
        ax.set_yticks(y, [NAME[m] for m in models])
        ax.set_ylim(len(models) - 0.4, -0.6)

    def mean_or_none(v):
        return float(np.mean(v)) if v else None

    def frac_or_none(k, n):
        return 100 * k / n if n else None

    ax = axs[0]
    dumbbell(ax, [mean_or_none(per[m]["S1"]) for m in models],
             [mean_or_none(per[m]["R"]) for m in models], span=5.1)
    ax.set_xlim(0.5, 5.6)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Distinct defects per failing program", labelpad=2)
    panel(ax, "a", "Defects per failure")
    small = [i for i, m in enumerate(models) if size[m] < 3]
    mid = (min(small) + max(small)) / 2
    ax.text(0.62, mid, "below 3B", ha="left", va="center", fontsize=6.0, color=INK2)

    ax = axs[1]
    dumbbell(ax, [frac_or_none(frame[m]["S1"], len(per[m]["S1"])) for m in models],
             [frac_or_none(frame[m]["R"], len(per[m]["R"])) for m in models], span=108)
    ax.set_xlim(-4, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Failing programs with a frame defect (%)", labelpad=2)
    panel(ax, "b", "Frame defects")
    ax.text(102, mid, "below 3B", ha="right", va="center", fontsize=6.0, color=INK2)

    hs = [Line2D([], [], ls="none", marker="o", ms=3.8, color=COL["S1"]),
          Line2D([], [], ls="none", marker="s", ms=3.5, color=COL["S3"])]
    fig.legend(hs, ["privileged API", "sensor API (both levels)"],
               loc="lower center", bbox_to_anchor=(0.5, 0.977), ncol=2,
               columnspacing=1.2)
    save(fig, "fig_permodel")


if __name__ == "__main__":
    import sys
    if "--preview" in sys.argv:
        PREVIEW = sys.argv[sys.argv.index("--preview") + 1]
    fig_scaling()
    fig_unit()
    fig_interface()
    fig_heatmap()
    fig_permodel()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))
