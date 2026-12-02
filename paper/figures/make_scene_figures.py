"""Compose the scene figures from replay_render.py output.

    python3 paper/figures/make_scene_figures.py [RENDERS_DIR]

RENDERS_DIR defaults to figures/renders (pulled from the runtime). Every image
is a render of a real replay: the program's own code on the scene it was
scored on. The drawn path is the gripper's measured position at every control
step, projected with the render camera's intrinsics -- it is data, not an
illustration. Colours: the outcome pair of Figure 1 (red = the original
program, green = its verified repair); the reference programs of the task
figure use the privileged-API purple, since they are privileged-API programs.

Scores on the panels come from the stores, not from the replay: the original's
from the grid (cells.json, 30 seeded scenes), the repair's from the seeded
verification runs (results/minimal_verify*.json).
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_repairs import LEVEL, NAME, load_stores  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RENDERS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "renders"
COLUMN_IN = 239.39438 / 72.0
BAD, OK, PRIV, INK, INK2 = "#DB3D23", "#248A4A", "#615CED", "#000000", "#4d4d4d"
PX_PER_IN = 360          # embedded image resolution at print size

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],   # DejaVu supplies the ✓/✗ glyphs
    "font.size": 6.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.bf": "Arial:bold",
})

TASK_LBL = {"cube_lifting": "Lift", "cube_stack": "Stack", "spill_wipe": "Wipe",
            "nut_assembly": "Nut"}
FAMILY = {"SEMANTIC": "Semantic", "TRAJECTORY": "Trajectory", "FRAME": "Frame",
          "INTERFACE": "Interface", "STRUCTURE": "Structure", "SYNTAX": "Syntax"}

ASPECT = 0.68            # height / width of every scene panel


def box(cx, cy, wf, asp=ASPECT):
    """Crop box (fractions of the 1280x960 render) of width wf at a fixed aspect."""
    hf = wf * 1280 * asp / 960
    return (cx - wf / 2, cy - hf / 2, cx + wf / 2, cy + hf / 2)


# One camera per task, used everywhere that task appears, so the reference run
# and every replay of that task are seen from the same place. Lift is seen wide:
# a lifted cube leaves the close-up's frame, and the lift is the point. Wipe is
# seen from above, where coverage (the swept area against the spill) is legible.
VIEW = {"cube_lifting": ("wide", box(0.50, 0.47, 0.62)),
        "cube_stack": ("close", box(0.50, 0.44, 0.72)),
        "spill_wipe": ("top", box(0.50, 0.56, 0.86)),
        "nut_assembly": ("wide", box(0.48, 0.50, 0.84))}


# ---------------------------------------------------------------- data
def load(name):
    d = RENDERS / name
    return d, json.loads((d / "path.json").read_text())


def jobs():
    return {j["name"]: j for j in json.loads((HERE / "data" / "replay_jobs.json").read_text())}


def scores(pid):
    """(original successes, repair successes, n): the same stores and rule as the
    repair-diff figures (make_repairs.load_stores), so the numbers agree."""
    global _STORES
    if _STORES is None:
        _STORES = load_stores()
    _, _, tags, before, after = _STORES
    t = tags[pid]
    return before[(t["model"], t["task"], t["tier"])], max(after[pid]), 30


_STORES = None


# ---------------------------------------------------------------- drawing
def crop(img, box, width_in):
    """Crop by fractional box and resample to PX_PER_IN at the printed width.
    Returns (image, scale, (x0, y0)) so render pixels map to image pixels."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    c = Image.fromarray(img[y0:y1, x0:x1])
    tw = max(1, int(round(width_in * PX_PER_IN)))
    s = min(1.0, tw / c.width)
    if s < 1.0:
        c = c.resize((tw, int(round(c.height * s))), Image.LANCZOS)
    return np.asarray(c), s, (x0, y0)


def events(grip):
    """Grasps and releases from the finger opening, with hysteresis around the
    fully-open width: a grasp is the fingers closing from open (on an object
    they stop part-way, so a midpoint threshold misses wide grasps); a release
    is the next re-opening. The reset pose starts closed and every program
    opens first; that opening is not a release and is not marked."""
    g = np.asarray(grip, float)
    if not len(g) or np.isnan(g).all():
        return [], []
    top = np.nanmax(g)
    shut_at, open_at = top - 0.015, top - 0.008
    state, grasps, releases = None, [], []
    for i, x in enumerate(g):
        if x >= open_at:
            if state == "closed":
                releases.append(i)
            state = "open"
        elif x <= shut_at and state == "open":
            grasps.append(i)
            state = "closed"
    return grasps, releases


def draw_path(ax, meta, cam, color, s, off, upto=None):
    pts = np.asarray(meta["proj"].get(cam) or [], float)
    if not len(pts):
        return
    pts = (pts - np.asarray(off, float)) * s
    if upto is not None:
        pts = pts[:upto + 1]
    dense = len(pts) > 150                    # raster wipes: thin line, light halo
    lw = 0.55 if dense else 1.0
    halo = [pe.Stroke(linewidth=lw + (0.9 if dense else 1.4), foreground="white", alpha=0.8),
            pe.Normal()]
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round",
            solid_joinstyle="round", path_effects=halo, zorder=3)
    ax.plot(*pts[0], marker="o", ms=3.4, color="white", mec=color, mew=1.0, zorder=4)
    shut, opened = events(meta["grip"])
    for i in shut:
        if i < len(pts):
            ax.plot(*pts[i], marker="o", ms=3.6, color=color, mec="white", mew=0.6, zorder=5)
    for i in opened:
        if i < len(pts):
            ax.plot(*pts[i], marker="D", ms=3.0, color="white", mec=color, mew=1.0, zorder=5)


def show(ax, img, edge=INK, lw=0.6):
    ax.imshow(img, interpolation="none")
    h, w = img.shape[:2]
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(edge)
        sp.set_linewidth(lw)


def chip(ax, text, loc="tl", color=INK, fs=6.0, weight="normal"):
    x, y, ha, va = {"tl": (0.025, 0.965, "left", "top"), "tr": (0.975, 0.965, "right", "top"),
                    "bl": (0.025, 0.035, "left", "bottom"),
                    "br": (0.975, 0.035, "right", "bottom")}[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, color=color, fontsize=fs,
            fontweight=weight, zorder=10,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.12", fc="white", ec="none",
                      alpha=0.92))


def path_legend(fig, y, color=INK, start=True):
    hs = [Line2D([], [], color=color, lw=1.0)]
    lb = ["gripper path"]
    if start:
        hs.append(Line2D([], [], ls="", marker="o", ms=3.4, color="white", mec=color, mew=1.0))
        lb.append("start")
    hs += [Line2D([], [], ls="", marker="o", ms=3.6, color=color, mec="white", mew=0.6),
           Line2D([], [], ls="", marker="D", ms=3.0, color="white", mec=color, mew=1.0)]
    lb += ["grasp", "release"]
    fig.legend(hs, lb, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(hs),
               frameon=False, fontsize=6.4, handlelength=1.4, handletextpad=0.4,
               columnspacing=1.2, borderaxespad=0)


class Sheet:
    """Lay out axes in inches, top-down, on a fixed-width figure."""

    def __init__(self, width=COLUMN_IN):
        self.W, self.items, self.y = width, [], 0.0

    def gap(self, h):
        self.y += h

    def row(self, n, aspect, hgap=0.05, left=0.0):
        w = (self.W - left - hgap * (n - 1)) / n
        h = w * aspect
        pos = [(left + i * (w + hgap), self.y, w, h) for i in range(n)]
        self.y += h
        return pos, w

    def text(self, h):
        y = self.y
        self.y += h
        return y

    def build(self):
        H = self.y
        fig = plt.figure(figsize=(self.W, H))
        return fig, H


def axes_at(fig, H, W, box):
    x, y, w, h = box
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def fig_text(fig, H, W, x, y, s, **kw):
    fig.text(x / W, 1 - y / H, s, **kw)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", dpi=600, pad_inches=0.0)
    (HERE / "renders").mkdir(exist_ok=True)
    fig.savefig(HERE / "renders" / f"{name}_preview.png", dpi=220, pad_inches=0.0)
    plt.close(fig)
    print("wrote", name)


def rgb(d, kind, cam):
    return np.asarray(Image.open(d / f"{kind}_{cam}.png").convert("RGB"))


# ---------------------------------------------------------------- figures
TASKS = ["cube_lifting", "cube_stack", "spill_wipe", "nut_assembly"]


def fig_tasks(instr, height_in=None):
    """The four tasks: initial scene | reference program's final state + path.

    height_in: if given, the figure is stretched to this height by adding the
    same space to every row, half above the goal line and half between the goal
    line and the images (Figure 8 fills the free space in its column this way)."""
    extra = 0.0
    if height_in is not None:
        extra = max(0.0, (height_in - _tasks_height(instr)) / len(TASKS))
    sh = Sheet()
    leg_y = sh.text(0.17)
    ttl_y = sh.text(0.10)
    rows = []
    for task in TASKS:
        cam, box = VIEW[task]
        asp = ASPECT
        lines = textwrap.wrap(f"{TASK_LBL[task]}   Goal: {instr[task]}", 74)
        hy = sh.text(0.04 + 0.105 * len(lines) + extra) + extra / 2
        pos, w = sh.row(2, asp)
        rows.append((task, cam, box, hy, pos, w, len(lines)))
        sh.gap(0.03)
    fig, H = sh.build()
    W = sh.W
    for x, t in ((0.0, "Initial scene"), (rows[0][4][1][0], "Reference program: end state")):
        fig_text(fig, H, W, x, ttl_y + 0.085, t, fontsize=6.4, color=INK2, va="baseline")
    for task, cam, box, hy, pos, w, nl in rows:
        d, meta = load(f"task_{task}")
        lines = textwrap.wrap(f"{TASK_LBL[task]}   Goal: {instr[task]}", 74)
        lines[0] = lines[0].replace(TASK_LBL[task], f"$\\mathbf{{{TASK_LBL[task]}}}$", 1)
        for k, ln in enumerate(lines):
            fig_text(fig, H, W, 0.0, hy + 0.105 * (k + 1), ln, fontsize=6.4, color=INK,
                     va="baseline")
        for k, (kind, p) in enumerate((("start", pos[0]), ("end", pos[1]))):
            img, s, off = crop(rgb(d, kind, cam), box, w)
            ax = axes_at(fig, H, W, p)
            show(ax, img)
            if kind == "end":
                draw_path(ax, meta, cam, PRIV, s, off)
                ok = meta.get("task_completed")
                chip(ax, "✓ solved" if ok else "✗ not solved", "tl",
                     color=OK if ok else BAD, weight="bold")
    path_legend(fig, 1 - (leg_y + 0.135) / H, color=PRIV)
    save(fig, "fig_scene_tasks")


def _tasks_height(instr):
    """Natural height (inches) of fig_tasks, by the same layout steps."""
    sh = Sheet()
    sh.text(0.17)
    sh.text(0.10)
    for task in TASKS:
        lines = textwrap.wrap(f"{TASK_LBL[task]}   Goal: {instr[task]}", 74)
        sh.text(0.04 + 0.105 * len(lines))
        sh.row(2, ASPECT)
        sh.gap(0.03)
    return sh.y


# Figure 8 shares its supplement column with text below it; its natural
# 405.64 pt left a 73 pt gap above that text, against ~34 pt elsewhere in the
# paper. Growing it by 36 pt closes the gap without moving any text.
SUPP_TASKS_HEIGHT_IN = (405.64 + 36.0) / 72.0


def spill_left(d, cam):
    """Centroid of spill-coloured pixels left in the end render, or None. The
    colour test finds the whole spill at reset and none after a solved wipe."""
    im = rgb(d, "end", cam).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = (r > 50) & (r < 140) & (g > 30) & (g < 100) & (b < 60) & (r > g + 15) & (g > b + 5)
    if m.sum() < 50:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def project(meta, cam, pt):
    """World point -> fractional (u, v) in a camera of this replay (the same
    pinhole model replay_render.py uses for the path)."""
    c = meta["cam"][cam]
    pos, R = np.asarray(c["pos"]), np.asarray(c["R"])
    Wp, Hp = c["res"]
    f = (Hp / 2) / np.tan(np.radians(c["fovy"]) / 2)
    pc = (np.asarray(pt, float) - pos) @ R
    return (Wp / 2 + f * pc[0] / -pc[2]) / Wp, (Hp / 2 - f * pc[1] / -pc[2]) / Hp


def focus(meta, cam, body, wf, lift=0.06):
    """VIEW-width crop of the same camera, centred on a body's end position
    (and slightly above it, where a stacked cube sits), kept inside the frame."""
    u, v = project(meta, cam, meta["objects_end"][body])
    x0, y0, x1, y1 = box(u, v - lift, wf)
    dx = -min(x0, 0) - max(x1 - 1, 0)
    dy = -min(y0, 0) - max(y1 - 1, 0)
    return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


def pair_row(fig, H, W, name, task, p_orig, p_fix, w, aspect=ASPECT):
    cam, box_ = VIEW[task]
    if task == "cube_stack":     # the close-up aims at the red cube's start; the
        # outcome happens at the green cube, which does not move in either run
        box_ = focus(load(f"{name}__orig")[1], cam, "cubeB_main", box_[2] - box_[0])
    if aspect < ASPECT:          # a shorter panel: trim the crop's top and bottom equally
        x0, y0, x1, y1 = box_
        cut = (y1 - y0) * (1 - aspect / ASPECT) / 2
        box_ = (x0, y0 + cut, x1, y1 - cut)
    for job, p, col, label in ((f"{name}__orig", p_orig, BAD, "\u2717 original"),
                               (f"{name}__fix", p_fix, OK, "\u2713 repair")):
        d, meta = load(job)
        img, s, off = crop(rgb(d, "end", cam), box_, w)
        ax = axes_at(fig, H, W, p)
        show(ax, img, edge=col, lw=1.2)
        draw_path(ax, meta, cam, col, s, off)
        chip(ax, label, "tl", color=col, weight="bold")
        if task == "spill_wipe" and (c := spill_left(d, cam)):
            x, y = (c[0] - off[0]) * s, (c[1] - off[1]) * s
            ax.annotate("spill left", (x, y), xytext=(x + 0.16 * img.shape[1], y + 0.12 * img.shape[0]),
                        fontsize=6.0, color=INK, va="center", ha="left",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1, shrinkB=4),
                        bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.1", fc="white",
                                  ec="none", alpha=0.92), zorder=11)


def task_of(job):
    return job["config"].split("/")[1]


def wrap(text, width_in, size):
    """Greedy word wrap by the rendered width in the figure font, not by
    character count. Measured at the PDF's 600 dpi: this matplotlib lays text
    out ~12% narrower at low dpi than it renders in the PDF."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties
    r, fp = RendererAgg(10, 10, 600), FontProperties(family=plt.rcParams["font.family"], size=size)
    limit = (width_in - 0.02) * 600
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and r.get_text_width_height_descent(trial, fp, ismath=False)[0] > limit:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur]


NOTE_PT = 6.1


def fig_pairs(groups, out, notes, letters="abcdefghij", rules=True, height_in=None,
              img_gap=0.0):
    """Before/after gallery: each row is one program on a scene it failed in the
    grid, beside its verified repair on the same seeded scene; rows are grouped
    under bold family rules, as the tables are.

    height_in: if given, the figure is stretched to this height by adding the
    same space to every row, half between the row title and its note and half
    between the note and the images (Figure 15 fills its column this way).

    img_gap: extra space (inches) between each row's text and its images, taken
    from the images (their crop loses as much height, top and bottom equally), so
    the figure keeps its height and the page layout around it does not move."""
    extra = 0.0
    if height_in is not None:
        natural = _pairs_height(groups, notes, rules)
        n_rows = sum(len(ns) for _, ns in groups)
        extra = max(0.0, (height_in - natural) / n_rows)
    J = jobs()
    sh = Sheet()
    leg_y = sh.text(0.15)
    sh.gap(0.02)
    plan, k = [], 0
    for fam, names in groups:
        gy = sh.text(0.20) if rules else None
        rows = []
        for nm in names:
            lines = wrap(notes[nm], COLUMN_IN, NOTE_PT)
            ty = sh.text(0.14 + 0.1 * len(lines) + extra)
            sh.gap(img_gap)
            aspect = ASPECT - img_gap / ((sh.W - 0.05) / 2)   # 0.05 = Sheet.row's hgap
            pos, w = sh.row(2, aspect)
            rows.append((nm, letters[k], ty, lines, pos, w, aspect))
            k += 1
            sh.gap(0.03)
        plan.append((fam, gy, rows))
    fig, H = sh.build()
    W = sh.W
    path_legend(fig, 1 - (leg_y + 0.135) / H)
    scores_at = []
    for fam, gy, rows in plan:
        if rules:
            fig_text(fig, H, W, 0.0, gy + 0.125, FAMILY[fam], fontsize=7.0, fontweight="bold")
            yr = 1 - (gy + 0.165) / H
            fig.add_artist(Line2D([0, 1], [yr, yr], color=INK, lw=0.5,
                                  transform=fig.transFigure))
        for nm, letter, ty, lines, pos, w, aspect in rows:
            j = J[f"{nm}__orig"]
            task = task_of(j)
            lead = "" if rules else f"$\\mathbf{{{FAMILY[fam]}}}$ \u00b7 "
            fig_text(fig, H, W, 0.0, ty + 0.105,
                     f"$\\mathbf{{{letter})}}$  {lead}{TASK_LBL[task]} \u00b7 {NAME[j['model']]} "
                     f"\u00b7 {LEVEL[j['tier']]} \u00b7 scene {j['trial']}", fontsize=6.4)
            scores_at.append((1 - (ty + 0.105) / H, scores(j["pid"])))
            for i, ln in enumerate(lines):
                fig_text(fig, H, W, 0.0, ty + 0.205 + extra / 2 + 0.1 * i, ln,
                         fontsize=NOTE_PT, color=INK2)
            pair_row(fig, H, W, nm, task, pos[0], pos[1], w, aspect)
    score_labels(fig, scores_at)
    save(fig, out)


def _pairs_height(groups, notes, rules=True):
    """Natural height (inches) of fig_pairs, by the same layout steps (img_gap
    does not change it)."""
    sh = Sheet()
    sh.text(0.15)
    sh.gap(0.02)
    for _, names in groups:
        if rules:
            sh.text(0.20)
        for nm in names:
            sh.text(0.14 + 0.1 * len(wrap(notes[nm], COLUMN_IN, NOTE_PT)))
            sh.row(2, ASPECT)
            sh.gap(0.03)
    return sh.y


# Figure 15 fills its supplement column: the column (650.43 pt) minus the
# caption block measured in LaTeX (120 pt, caption skip included), less 1 pt.
SUPP_PAIRS_HEIGHT_IN = (650.43 - 120.0 - 1.0) / 72.0


def score_labels(fig, at):
    """'o/n -> f/n' flush right, as in the repair-diff headers: place the
    rightmost piece, measure it, place the next to its left. Measured at the
    save dpi (see wrap)."""
    fig.set_dpi(600)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for y, (o, f, n) in at:
        x = 1.0
        for txt, col in ((f"{f}/{n}", OK), ("\u2192", INK), (f"{o}/{n}", BAD)):
            t = fig.text(x, y, txt, color=col, fontsize=6.4, ha="right",
                         fontweight="bold" if col != INK else "normal")
            x -= t.get_window_extent(r).width / fig.bbox.width + 0.005


REPLAYS_MAIN = [("SEMANTIC", ["lift_wrong_target"]), ("FRAME", ["nut_frame"])]
REPLAYS_SUPP = [("SEMANTIC", ["wipe_coverage", "nut_wrong_target"]),
                ("TRAJECTORY", ["stack_approach", "stack_retreat"])]
NOTES = {
    "lift_wrong_target": "wrong_target: after the grasp it \u201clifts\u201d the cube to the cube's own "
                         "position, so the cube never leaves the table.",
    "nut_frame": "frame_convention: passes the API's (w,x,y,z) quaternions to SciPy, which reads "
                 "(x,y,z,w); the nut reaches the peg in the wrong pose and comes to rest 19 cm "
                 "from it.",
    "wipe_coverage": "missing_coverage: np.arange excludes its upper bound, so the sweep stops one "
                     "step short of the spill's far edge and leaves its tip.",
    "nut_wrong_target": "wrong_target: after grasping the handle it moves to the nut's own "
                        "centre and lets go, so the nut shifts a few centimetres and never "
                        "reaches the peg.",
    "stack_approach": "approach_param: the \u201clift\u201d approaches the cube's own pose, so the "
                      "arm goes up and back down before carrying it; the cube lands beside the "
                      "green one.",
    "stack_retreat": "post_release_retreat: after the release it heads straight back to its lift "
                     "point, 20 cm above the grasp, moving sideways while its open fingers still "
                     "straddle the red cube, and drags the cube off the green one.",
}


if __name__ == "__main__":
    instr = {k: v for k, v in json.loads((HERE / "data" / "task_instructions.json").read_text()).items()
             if not k.startswith("_")}
    fig_tasks(instr, height_in=SUPP_TASKS_HEIGHT_IN)
    have = lambda g: all((RENDERS / f"{n}__{t}" / "path.json").exists()  # noqa: E731
                         for _, ns in g for n in ns for t in ("orig", "fix"))
    if have(REPLAYS_MAIN):
        fig_pairs(REPLAYS_MAIN, "fig_scene_replays", NOTES, rules=False, img_gap=0.04)
    if have(REPLAYS_SUPP):
        fig_pairs(REPLAYS_SUPP, "fig_scene_pairs", NOTES, letters="abcdefgh",
                  height_in=SUPP_PAIRS_HEIGHT_IN)
