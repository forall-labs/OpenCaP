# Project page

A static page with no build step: `index.html` plus `static/`. It is published to GitHub Pages
by `.github/workflows/pages.yml` on every push to `main` that touches this folder (enable Pages in
the repository settings with **GitHub Actions** as the source).

Serve the folder, since the program explorer loads its data with `fetch`:

```bash
python -m http.server --directory website 8000    # then open http://localhost:8000
```

The charts are drawn in HTML so they follow the light and dark themes. Their numbers come from
`paper/figures/data/` (Figures 1, 2 and 4), `scripts/m1_report.py` (Figure 3) and
`scripts/cross_tier_report.py --no-truncated` (Figure 5).

The program explorer (Figure 6) reads `static/explorer.json`, built from the tag and failure files in
`results/` by

```bash
python3 website/tools/build_explorer.py
```

The hero replays two silent failures from `paper/figures/data/replay_jobs.json` (`lift_wrong_target` and
`nut_frame`) next to their verified repairs; `static/replay-*.jpg` are the final frames of those replays.

`static/fl-page.css` and `static/fl-page.js` are the interactive layer shared by the Forall Labs
project pages (OpenCaP, AutoPolish, CALVIN-MAX): the hero with a visual beside the title, the sticky
section bar, the compare slider, figure zoom and the hover states. The same two files ship in each
repository, so edit them in one and copy them to the others.
