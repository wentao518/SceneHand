# SciPilot Figure Redraw Report

Date: 2026-06-25

## Skill Installation

- Installed skill: `scipilot-figure-skill`
- Source repository: `Haojae/scipilot-figure-skill`
- Install path: `/home/wt/.codex/skills/scipilot-figure-skill`
- Note: the skill states that it covers scientific data figures and explicitly does not cover architecture / flowchart diagrams. Therefore:
  - SciPilot constraints were applied to all quantitative figures.
  - Fig. 1 was rebuilt with the high-impact figure workflow as an image-led overview rather than as a SciPilot data chart.

## Redrawn Figures

The new script is:

- `scripts/figure_generation/scipilot_redraw_submission_figures.py`

It redraws and synchronizes:

- `fig1_pipeline_overview.pdf`
- `fig2_qualitative_renderings.pdf`
- `fig3_cross_domain_ablation.pdf`
- `fig4_trajectory_profiles.pdf`
- `fig5_paired_trajectory_scatter.pdf`
- `fig6_stage_timing.pdf`
- `fig7_instruction_type_heatmap.pdf`
- `fig8_mujoco_replay_feasibility.pdf`

Output directories:

- `paper/figures/`
- `paper/accv2026_submission_bundle/figures/`
- `paper/manuscript/figures/`
- `paper/overleaf_bundle/figures/`

## Main Visual Changes

- Fig. 1 rebuilt from scratch as a 2x2 image-led overview:
  - motivation task brief
  - source RGB-D
  - source-scene output
  - MuJoCo replay
  - compact logged-artifact strip and four evidence numbers
- Fig. 2 retained as a large qualitative source/output plate, redrawn at final LNCS width.
- Quantitative plots now use final single-column sizing, colorblind-safe colors, larger labels, and direct units.
- Fig. 8 rebuilt as a consumability result with clearer replay snapshots and SceneHand-vs-B1 latch/no-latch bars.

## QA

- ACCV PDF compiles successfully.
- Final page count: 14 pages.
- High-risk text scan passed:
  - no `Anonymous ECCV`
  - no `gpt-5.4`
  - no `Robot-Usable`
  - no `TBD`, `FIXME`, or `XXX`
- `pdffonts` confirms embedded fonts in the compiled PDF.
- SciPilot `check_figure.py --strict` completed with informational warnings only because optional `pypdf` is not installed.

## Previews

- Figure contact sheet:
  - `paper/figures/previews/scipilot_redraw_v2/contact_sheet.png`
- Final PDF contact sheet:
  - `paper/figures/previews/scipilot_pdf_final/contact_all_pages.png`

## Final Artifacts

- Compiled PDF:
  - `paper/scenehand_accv2026_compiled.pdf`
- Submission zip:
  - `paper/accv2026_submission_bundle.zip`
- Overleaf zip:
  - `paper/overleaf_bundle.zip`

