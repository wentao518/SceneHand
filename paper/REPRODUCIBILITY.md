# Reproducibility

## Code

The repository is organized around reusable pipeline stages and paper-evidence scripts.

- `trajectory_prediction/` — primitive parsing, keyframe construction, interpolation, and validation.
- `object_hand_estimation/` — grounding, segmentation, geometry, and hand-estimation utilities.
- `visualization/` and `world_synthesis/` — overlay and rendering utilities.
- `experiments/eval/` — evidence builders for paired runs.
- `scripts/figure_generation/` — figure generation scripts.
- `scripts/analysis/` — final analysis and pre-writing packaging scripts.
- `scripts/experiments/` — BC and robot-readiness feasibility scripts.

Key scripts:

- `scripts/figure_generation/generate_cross_domain_figures.py`
- `scripts/analysis/generate_eccv_remaining_outputs.py`
- `scripts/analysis/build_final_pre_writing_package.py`
- `scripts/experiments/bc_train.py`
- `scripts/experiments/robot_readiness_eval.py`
- `scripts/prepare_user_study_materials.py`
- `manual_annotation/ga_audit_50/evaluate_manual_ga.py`
- `user_study/analysis_template.py`
- `experiments/eval/build_external_evidence.py`
- `experiments/eval/paired_trajectory_replay.py`

Environment files:

- `requirements.txt`
- `requirements_frozen.txt`
- `.env` for private API keys; keys are not printed or committed.

Hardware:

- Evidence was generated on a workstation-class GPU setup. A 24 GB RTX 4090 or equivalent is recommended for rerunning heavy vision stages.
- The final pre-writing package does not require GPU and reads existing evidence only.

## Data

- Custom-20: canonicalized competition/organizer samples under `data/samples_v1_canonical/`, sample IDs `sample_01` to `sample_20`.
- HO-3D-180: adapted from HO-3D-v3 evaluation split under `data/samples_v2_ho3d180/`; selection metadata is in `data/samples_v2_ho3d180/selection_manifest.csv`.
- Total paired samples: 200.
- Current local `data/` size: approximately 7.4 GB.

## Random seeds

- Paired ablations, user-study sampling, manual GA sampling, and BC splits use seed 42 unless stated otherwise.
- Cache sharing is documented in `paper/evidence/cross_domain_ablation_table.json`.
- The corrected HO-3D run uses the complete B1 grounding cache to avoid the earlier local-cache bug.

## Failure modes documented

- Cache-bug correction: `paper/evidence/main_run_cache_correction.md`.
- B2 LLM-trajectory backend blocker: `paper/evidence/b2_llm_traj/blocker_report.json`.
- World-model API blocker: `paper/evidence/world_model_comparison/summary.md`.
- Robot-readiness proxy limitations: `paper/evidence/robot_readiness/summary.md`.

## How to reproduce each paper result

- Figure 3 and Table 4 trajectory evidence:
  `python scripts/figure_generation/generate_cross_domain_figures.py`
- Figure 4, Figure 6, Figure 7, timing, primitive diversity, and instruction breakdown:
  `python scripts/analysis/generate_eccv_remaining_outputs.py`
- Behavior cloning feasibility:
  `python scripts/experiments/bc_train.py --epochs 100 --batch-size 16 --lr 1e-3`
- Robot-readiness metrics:
  `python scripts/experiments/robot_readiness_eval.py`
- User-study analysis after Prolific results:
  `python user_study/analysis_template.py --ratings user_study/prolific_results.csv --out-dir paper/evidence/user_study_results`
- Manual GA audit after LabelMe annotation:
  `python manual_annotation/ga_audit_50/evaluate_manual_ga.py --package-root manual_annotation/ga_audit_50 --output-dir paper/evidence/manual_ga_audit_50`
- Final pre-writing package:
  `python scripts/analysis/build_final_pre_writing_package.py`
