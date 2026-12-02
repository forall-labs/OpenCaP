# Where each number in the paper comes from

Paper: *What Does the Success Rate Hide? Auditing Open-Weight Code-as-Policy Benchmarks for Deployment*.

Nothing below needs a GPU, a simulator, a Hugging Face account or a token. Scripts that read traces download them
once from the public dataset [`savoji/OpenCaP`](https://huggingface.co/datasets/savoji/OpenCaP). To work offline,
download the dataset and point `OPENCAP_DATA` at it:

```bash
pip install -e ".[paper]"
hf download savoji/OpenCaP --repo-type dataset --local-dir opencap-data   # optional
export OPENCAP_DATA=$PWD/opencap-data                                     # optional
```

| Result | Script |
|---|---|
| Success by API level, size band and task (26.5 / 2.8 / 0.3%; retry loop 14.5%) | `paper/figures/collect_data.py`, then `paper/figures/data/cells.json` |
| Silent failures, 51 of 70 and 71 of 169; silent share by size band | `scripts/silent_failure_report.py` |
| Silent failures after the retry loop, 47 of 81 | `paper/figures/collect_data.py`, then `paper/figures/data/silent_m1.json` |
| Retry loop: 1,164 of 2,490 episodes wrote more than one program; 443:135 scenes, 23:16 programs | `scripts/m1_report.py` |
| Error messages in the retry loop (12 of 531 episodes) | `scripts/supplement_checks.py --hub` |
| Unit of analysis; clustered intervals; repair-effort variants; k-run acceptance | `scripts/robustness_report.py --hub` |
| Serving and harness ablation, control arms | `scripts/condition_report.py`, `scripts/claims_register.py` |
| Cross-GPU comparison | `scripts/host_compare_report.py` (reads `retired/` arms) |
| Sampled programs at T = 0.7 (98 of 100 draws at 0/30) | `scripts/sampled_report.py --task cube_stack --tier S3` |
| Defect families by API level; defects by size; at least three causes | `scripts/cross_tier_report.py --no-truncated [--by-band \| --by-task \| --presence]` |
| Per-model profiles (19 of 21 models, 15 of 15 from 3B up) | `scripts/per_model_profile.py` |
| Rater agreement | `scripts/score_second_rater.py artifacts/second_rater/answers_codex.csv` |
| Repairs on held-out scenes (899 to 898 of 900) | `scripts/heldout_report.py` |
| Frame hint | `scripts/frame_report.py` |
| Reference programs at the sensor API | `results/reduced_gate0/README.md` |
| 43 claims with their current status | `scripts/claims_register.py` |

The data figures come from `paper/figures/make_figures.py` and the repair diffs from `paper/figures/make_repairs.py`;
both read only committed files (the diffs also need `pdflatex`). The scene renders need a GPU machine with CaP-X (`paper/figures/render_setup.sh`,
then `replay_render.py`).

## Names

Scripts name an experiment by the store it was collected into (`hf:savoji/capx-ab-on-seeded`). `opencap/store.py`
maps each of those to its arm of the dataset (`opencap:main`), and either form works wherever a script takes a store.
Released arms are read-only: collect new episodes into your own store (`local:PATH` or `hf:USER/REPO`).

| In the code | In the paper |
|---|---|
| S1 | privileged API |
| S3 | sensor API |
| S4 | sensor API without the example |
| M1 | retry loop |
