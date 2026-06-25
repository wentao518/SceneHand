# SceneHand

SceneHand is a training-free, auditable pipeline for generating source-scene
hand-object trajectory data from a single RGB-D image and a natural-language
instruction.

The repository contains the code, experiment scripts, figure-generation scripts,
and paper evidence needed to reproduce the ACCV 2026 submission artifacts. Raw
datasets, model weights, logs, and large generated videos are intentionally not
included.

## What is included

- `code/`: core pipeline modules.
- `experiments/`: paired-evaluation and evidence-building utilities.
- `scripts/experiments/`: BC, robot-readiness, RRT*, trajectory-smoothness, and MuJoCo checks.
- `scripts/figure_generation/`: manuscript figure generation.
- `paper/evidence/`: lightweight JSON/CSV/Markdown evidence files.
- `paper/figures/`: generated paper figures.
- `paper/manuscript/`: LaTeX source.

## Setup

```bash
conda create -n scenehand python=3.10 -y
conda activate scenehand
pip install -r requirements.txt
```

Several perception backends require external model weights or API keys. See
`paper/REPRODUCIBILITY.md` for the full reproduction notes and dataset
availability constraints.

## Reproduce figures

```bash
python scripts/figure_generation/scipilot_redraw_submission_figures.py
```

## Reproduce key evidence

```bash
python scripts/experiments/trajectory_smoothness_independent.py
python scripts/experiments/robot_readiness_eval.py
python scripts/experiments/mujoco_replay_eval.py --max-samples 200 --include-ho3d --conditions all
```

## Data availability

Custom-20 processed samples are intended for release with the project when
license permits. HO-3D frames must be obtained from the official HO-3D release
and converted using the documented selection manifest.

## Citation

```bibtex
@inproceedings{scenehand2026,
  title     = {SceneHand: Auditable Hand--Object Trajectory Data from Source RGB-D Instructions},
  author    = {Anonymous},
  booktitle = {ACCV},
  year      = {2026}
}
```
