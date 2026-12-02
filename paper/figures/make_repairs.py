"""Supplement figures: two verified repairs per defect family, drawn as diffs.

    python3 paper/figures/make_repairs.py

Writes fig_repairs_<family>.tex (standalone TikZ, the diff style and column
width of Figure 3; lines longer than the column are soft-wrapped onto
unnumbered continuation rows) and builds them with pdflatex.

Everything on the page comes from the stores, never retyped:
  original program  results/failures.json, failures_s3.json, failures_s4.json
  verified repair   results/minimal/<task>.json
  tags              figures/data/tags.json (the taxonomy the paper reports)
  before score      figures/data/cells.json (the grid)
  after score       results/minimal_verify*.json (privileged API, 30 scenes) or
                    results/reduced_verify.json (sensor levels: every draw)
Hunks are difflib's, with two lines of context. A hunk not shown is listed in
the panel with the reason, so nothing is dropped silently.
"""
from __future__ import annotations

import difflib
import glob
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
DATA = HERE / "data"

NAME = {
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
TASK = {"cube_lifting": "Lift", "cube_stack": "Stack",
        "spill_wipe": "Wipe", "nut_assembly": "Nut"}
LEVEL = {"S1": "privileged API", "S3": "sensor API", "S4": "no example"}

# (family, pid, hunks shown, label per hunk, why the others are not shown)
FIGS = {
    "syntax": [
        ("Syntax", "e99032108cea", [1], {1: "syntax"},
         "not shown: the grasp-and-lift (missing\\_action) and its import"),
        ("Syntax", "143db90b314a", "excerpt", {0: "syntax, missing\\_action"}, None),
    ],
    "structure": [
        ("Structure", "fafa1ac500c5", [1], {1: "missing\\_action, never\\_invoked"},
         "1 hunk not shown: an import for the added lines"),
        ("Structure", "003de971e81e", [1, 2],
         {1: "wrong\\_formula, gripper\\_order", 2: "gripper\\_order"},
         "1 hunk not shown: an import for the quaternion conversion"),
    ],
    "interface": [
        ("Interface", "d664c03db81d", [0, 1], {0: "object\\_name", 1: "wrong\\_target"}, None),
        ("Interface", "c1fbfd045ada", [1, 2], {1: "unbound\\_name", 2: "missing\\_action"},
         "1 hunk not shown: an import for the quaternion conversion"),
    ],
    "semantic": [
        ("Semantic", "66b818dc7474", [0], {0: "missing\\_coverage"}, None),
        ("Semantic", "8c20bcd8b218", [1], {1: "wrong\\_target"},
         "1 hunk not shown: an import for the quaternion conversion"),
    ],
    "trajectory": [
        ("Trajectory", "81ee85d0f933", [0], {0: "approach\\_param"}, None),
        ("Trajectory", "e7356f7f0021", [0], {0: "post\\_release\\_retreat"}, None),
    ],
    "frame": [
        ("Frame", "3e958e6b91ee", [1], {1: "frame\\_convention, wrong\\_target"},
         "1 hunk not shown: an import for the quaternion conversion"),
        ("Frame", "e9789142dc06", [0], {0: "frame\\_convention, approach\\_param"}, None),
    ],
}

# geometry (pt) and type: Figure 3's, at \columnwidth
W, G, H, D, HH, R, GAP = 239.39, 15.5, 8.3, 2.45, 12.0, 2.5, 7.0
CODE_X = G + 8.4
CHAR = 6.8 * 0.95 * 0.5          # inconsolata advance at 6.8pt, scaled 0.95
MAXCH = int((W - CODE_X - 3) / CHAR)
HANG = 4                          # extra indent of a continuation row
EXCERPT_CLIP = 50                 # prose lines are clipped here, marked "..."


def load_stores():
    orig = {}
    for fn in ("failures.json", "failures_s3.json", "failures_s4.json"):
        for r in json.loads((RES / fn).read_text()):
            orig[r["pid"]] = r
    rep = {}
    for fn in glob.glob(str(RES / "minimal" / "*.json")):
        rep.update(json.loads(Path(fn).read_text()))
    tags = {t["pid"]: t for t in json.loads((DATA / "tags.json").read_text())}
    grid = json.loads((DATA / "cells.json").read_text())["grid"]
    before = {(c["model"], c["task"], c["tier"]): c["succ"] for c in grid}
    after = {}
    for fn in ("minimal_verify.json", "minimal_verify_seeded.json"):
        for r in json.loads((RES / fn).read_text()):
            if r.get("ok"):
                after.setdefault(r["pid"], [r["successes"]])
    for pid, rs in json.loads((RES / "reduced_verify.json").read_text()).items():
        r = rs[-1] if isinstance(rs, list) else rs
        if r.get("accepted"):
            after[pid] = [d["score"] for d in r["draws"]]
    return orig, rep, tags, before, after


# ----------------------------------------------------------------- text
ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_",
       "#": r"\#", "%": r"\%", "&": r"\&", "$": r"\$",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
       "'": r"\textquotesingle{}", "`": r"\textasciigrave{}", " ": r"\ "}


def esc(s):
    return "".join(ESC.get(ch, ch) for ch in s)


def comment_start(line):
    """Index of a '#' that starts a comment (not inside a string), or None."""
    q = None
    for i, ch in enumerate(line):
        if q:
            if ch == "\\":
                continue
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
        elif ch == "#":
            return i
    return None


TOK = re.compile(r"\w+|\s+|[^\w\s]")


def changed_spans(a, b):
    """One span per side of a paired (deleted, added) line: from the first
    token that differs to the last, so a change reads as one piece rather than
    as fragments around shared commas and zeros."""
    ta, tb = TOK.findall(a), TOK.findall(b)
    if difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio() < 0.35:
        return None, None
    p = 0
    while p < min(len(ta), len(tb)) and ta[p] == tb[p]:
        p += 1
    s = 0
    while (s < min(len(ta), len(tb)) - p and ta[len(ta) - 1 - s] == tb[len(tb) - 1 - s]):
        s += 1
    def span(toks):
        text = "".join(toks)
        lo = sum(len(t) for t in toks[:p])
        hi = len(text) - sum(len(t) for t in toks[len(toks) - s:])
        while lo < hi and text[lo] == " ":
            lo += 1
        while hi > lo and text[hi - 1] == " ":
            hi -= 1
        return [(lo, hi)] if hi > lo else []
    return span(ta), span(tb)


def styled(line, spans=None):
    """(char, shaded, comment) for every character of a code line."""
    cs = comment_start(line)
    return [(ch, bool(spans) and any(s <= i < e for s, e in spans),
             cs is not None and i >= cs) for i, ch in enumerate(line)]


def wrap(chars):
    """Split a styled line at the last blank that fits the column; each
    continuation keeps the line's indent plus HANG. Text is never altered."""
    indent = len(chars) - len("".join(c for c, _, _ in chars).lstrip(" "))
    out, width = [], MAXCH
    while len(chars) > width:
        text = "".join(c for c, _, _ in chars)
        bp = text.rfind(" ", indent + 8, width + 1)
        bp = width if bp <= 0 else bp
        out.append(chars[:bp])
        rest = chars[bp:]
        while rest and rest[0][0] == " ":
            rest = rest[1:]
        chars = [(" ", False, False)] * (indent + HANG) + rest
    out.append(chars)
    return out


def tex(chars, hl=None):
    out, i = [], 0
    while i < len(chars):
        j = i
        while j < len(chars) and chars[j][1:] == chars[i][1:]:
            j += 1
        _, h, c = chars[i]
        t = esc("".join(ch for ch, _, _ in chars[i:j]))
        if c:
            t = r"\cm{%s}" % t
        if h:
            t = r"\hl{%s}{%s}" % (hl, t)
        out.append(t)
        i = j
    return "".join(out)


def code_rows(kind, num, line, spans=None, hl=None):
    parts = wrap(styled(line, spans))
    rows = [(kind, num, tex(parts[0], hl))]
    rows += [(kind, "", tex(p, hl), "cont") for p in parts[1:]]
    return rows


# ----------------------------------------------------------------- rows
def hunk_rows(a, b, group, label):
    i1, i2 = group[0][1], group[-1][2]
    j1, j2 = group[0][3], group[-1][4]
    rows = [("hunk", f"@@ -{i1 + 1},{i2 - i1} +{j1 + 1},{j2 - j1} @@", label)]
    for op, a1, a2, b1, b2 in group:
        if op == "equal":
            for k in range(a1, a2):
                rows += code_rows("ctx", str(k + 1), a[k])
            continue
        dl, al = a[a1:a2], b[b1:b2]
        pair = [changed_spans(x, y) for x, y in zip(dl, al)] if op == "replace" else []
        for n, k in enumerate(range(a1, a2)):
            sp = pair[n][0] if n < len(pair) else None
            rows += code_rows("del", str(k + 1), a[k], sp, "delhl")
        for n, k in enumerate(range(b1, b2)):
            sp = pair[n][1] if n < len(pair) else None
            rows += code_rows("add", "", b[k], sp, "addhl")
    return rows


def excerpt_rows(a, b, label):
    """A reply that is prose, not code: its first lines, then the repair's."""
    rows = [("hunk", f"@@ -1,{len(a)} +1,{len(b)} @@", label)]
    for k in range(3):
        s = a[k]
        clip = s[:EXCERPT_CLIP].rstrip()
        rows.append(("del", str(k + 1), tex(styled(clip)) +
                     (r"\textcolor{numfg}{...}" if len(s) > EXCERPT_CLIP else "")))
    rows.append(("skip", f"{len(a) - 3} more lines of numbered reasoning, cut off mid-sentence"))
    for k in range(6):
        rows += code_rows("add", "", b[k])
    rows.append(("skip", f"{len(b) - 6} more lines: a serpentine over the spill's extent"))
    return rows


def example(stores, fam, pid, show, labels, omitted):
    orig, rep, tags, before, after = stores
    t = tags[pid]
    assert t["families"] and fam.upper() in t["families"], (pid, t["families"])
    a = orig[pid]["code"].splitlines()
    b = rep[pid]["code"].splitlines()
    if show == "excerpt":
        rows = excerpt_rows(a, b, labels[0])
    else:
        groups = list(difflib.SequenceMatcher(None, a, b, autojunk=False)
                      .get_grouped_opcodes(2))
        rows = []
        for g in show:
            rows += hunk_rows(a, b, groups[g], labels.get(g, ""))
        assert len(show) + (0 if omitted is None else 1) <= len(groups) + 1
        if omitted is None:
            assert len(show) == len(groups), (pid, len(groups))
        else:
            rows.append(("skip", omitted))
    for r in rows:
        if r[0] == "skip":
            assert len(r[1]) <= 66, (pid, r[1])
        if r[0] == "hunk":
            assert len(r[1]) * CHAR + len(r[2].replace("\\", "")) * 3.0 + 30 <= W - CODE_X, (pid, r)
    sc = after[pid]
    lo, hi = min(sc), max(sc)
    aft = f"{hi}/30" if lo == hi else f"{lo}--{hi}/30"
    title = (rf"\textbf{{{fam}}}\enspace {NAME[t['model']]} \textperiodcentered\ "
             rf"{TASK[t['task']]} \textperiodcentered\ {LEVEL[t['tier']]}")
    return {"title": title, "before": f"{before[(t['model'], t['task'], t['tier'])]}/30",
            "after": aft, "rows": rows, "pid": pid}


# ----------------------------------------------------------------- TikZ
PRE = r"""%% Generated by make_repairs.py -- do not edit by hand.
\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.92]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[varqu,scaled=0.95]{inconsolata}
\usepackage{sansmath}
\usepackage{tikz}
\definecolor{ink}{HTML}{000000}
\definecolor{muted}{HTML}{3D444D}
\definecolor{numfg}{HTML}{59636E}
\definecolor{cmt}{HTML}{4F5761}
\definecolor{border}{HTML}{000000}
\definecolor{hdrbg}{HTML}{F6F8FA}
\definecolor{hunkbg}{HTML}{EEF0F2}
\definecolor{hunkgut}{HTML}{E1E4E8}
\definecolor{delbg}{HTML}{FFEBE9}
\definecolor{delgut}{HTML}{FFD7D5}
\definecolor{delhl}{HTML}{FFB8B3}
\definecolor{delfg}{HTML}{CF222E}
\definecolor{addbg}{HTML}{E6FFEC}
\definecolor{addgut}{HTML}{CCFFD8}
\definecolor{addhl}{HTML}{ABF2BC}
\definecolor{addfg}{HTML}{1A7F37}
\newcommand{\fs}[2]{\fontsize{#1}{#2}\selectfont}
\newcommand{\hl}[2]{{\setlength{\fboxsep}{0pt}\colorbox{#1}{\rule[-%(D)spt]{0pt}{%(H)spt}#2}}}
\newcommand{\cm}[1]{\textcolor{cmt}{#1}}
\begin{document}
\sansmath
\begin{tikzpicture}[x=1pt, y=1pt, text=ink, inner sep=0pt, font=\ttfamily\fs{6.8}{8}]
""" % {"D": D, "H": H}


def panel_tex(ex, letter, top):
    out = []
    n = len(ex["rows"])
    bot = top - HH - n * H
    out.append(r"\begin{scope}")
    out.append(rf"\clip[rounded corners={R}] (0,{top:.2f}) rectangle ({W},{bot:.2f});")
    out.append(rf"\fill[hdrbg] (0,{top:.2f}) rectangle ({W},{top - HH:.2f});")
    y = top - HH
    for r in ex["rows"]:
        kind = r[0]
        base = y - H + D
        bg, gut = {"del": ("delbg", "delgut"), "add": ("addbg", "addgut"),
                   "hunk": ("hunkbg", "hunkgut"), "skip": ("hunkbg", "hunkgut")}.get(
                       kind, ("white", "white"))
        if bg != "white":
            out.append(rf"\fill[{bg}] (0,{y:.2f}) rectangle ({W},{y - H:.2f});")
            out.append(rf"\fill[{gut}] (0,{y:.2f}) rectangle ({G},{y - H:.2f});")
        if kind in ("ctx", "del", "add"):
            if r[1]:
                out.append(rf"\node[anchor=base east, text=numfg] at ({G - 2.6},{base:.2f}) {{{r[1]}}};")
            cont = len(r) > 3
            sign = None if cont else {"del": r"\textcolor{delfg}{-}", "add": r"\textcolor{addfg}{+}"}.get(kind)
            if sign:
                out.append(rf"\node[anchor=base west] at ({G + 2.2},{base:.2f}) {{{sign}}};")
            out.append(rf"\node[anchor=base west] at ({CODE_X},{base:.2f}) {{{r[2]}}};")
        elif kind == "hunk":
            out.append(rf"\node[anchor=base west, text=muted] at ({CODE_X},{base:.2f}) {{{r[1]}}};")
            if r[2]:
                out.append(rf"\node[anchor=base east, text=muted, font=\sffamily\itshape\fs{{6.2}}{{7}}] "
                           rf"at ({W - 4},{base:.2f}) {{fixes: {r[2]}}};")
        elif kind == "skip":
            out.append(rf"\node[anchor=base west, text=muted, font=\sffamily\itshape\fs{{6.2}}{{7}}] "
                       rf"at ({CODE_X},{base:.2f}) {{$\cdots$\enspace {r[1]}}};")
        y -= H
    out.append(r"\end{scope}")
    out.append(rf"\draw[border, line width=0.4pt] (0,{top - HH:.2f}) -- ({W},{top - HH:.2f});")
    out.append(rf"\draw[border, line width=0.6pt, rounded corners={R}] (0,{top:.2f}) rectangle ({W},{bot:.2f});")
    out.append(rf"\node[anchor=west, inner sep=0, font=\sffamily\fs{{6.6}}{{7.6}}] at (4.0,{top - HH / 2:.2f}) "
               rf"{{\textbf{{{letter})}}\hspace{{4.5pt}}{ex['title']}}};")
    out.append(rf"\node[anchor=east, inner sep=0, font=\sffamily\fs{{6.6}}{{7.6}}] at ({W - 4.0},{top - HH / 2:.2f}) "
               rf"{{\textcolor{{delfg}}{{{ex['before']}}}\,$\rightarrow$\,\textcolor{{addfg}}{{{ex['after']}}}}};")
    return out, bot


def main():
    stores = load_stores()
    for fig, specs in FIGS.items():
        letters = iter("ab")
        body, top = [], 0.0
        for spec in specs:
            ex = example(stores, *spec)
            lines, bot = panel_tex(ex, next(letters), top)
            body += [f"% {ex['pid']}"] + lines
            top = bot - GAP
        tex = PRE + "\n".join(body) + "\n\\end{tikzpicture}\n\\end{document}\n"
        name = f"fig_repairs_{fig}"
        (HERE / f"{name}.tex").write_text(tex)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        f"{name}.tex"], cwd=HERE, check=True,
                       stdout=subprocess.DEVNULL)
        for ext in (".aux", ".log"):
            (HERE / f"{name}{ext}").unlink(missing_ok=True)
        print("wrote", f"{name}.pdf")


if __name__ == "__main__":
    main()
