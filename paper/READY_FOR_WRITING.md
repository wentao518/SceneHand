# Paper Writing Readiness Checklist

## Available Evidence

- `paper/evidence/cross_domain_ablation_table.json` — Cross-domain paired ablation table for the five main variants on Custom-20 and HO-3D-180.
- `paper/evidence/cross_domain_ablation_table.md` — Manuscript-readable version of the paired ablation table.
- `paper/evidence/custom20_b1_baseline/summary.json` — Custom-20 B1 baseline success and failure counts.
- `paper/evidence/custom20_b1_plus_refinement/summary.json` — Custom-20 MANO-refinement-only ablation.
- `paper/evidence/custom20_b1_plus_parsing/summary.json` — Custom-20 structured-parsing-only ablation.
- `paper/evidence/custom20_b1_plus_minjerk/summary.json` — Custom-20 min-jerk-only ablation.
- `paper/evidence/custom20_scenehand_all/summary.json` — Custom-20 full SceneHand paired result.
- `paper/evidence/ho3d180_b1_wilor_linear/summary.json` — HO-3D-180 B1 baseline paired result.
- `paper/evidence/ho3d180_b1_plus_refinement/summary.json` — HO-3D-180 MANO-refinement-only ablation.
- `paper/evidence/ho3d180_b1_plus_parsing/summary.json` — HO-3D-180 structured-parsing-only ablation.
- `paper/evidence/ho3d180_b1_plus_minjerk/summary.json` — HO-3D-180 min-jerk-only ablation.
- `paper/evidence/ho3d180_clean_ablation_full/summary.json` — HO-3D-180 full SceneHand paired result with corrected grounding cache.
- `paper/evidence/grounding_failure_analysis_main_vs_b1.json` — Audit showing old HO-3D main failures were dominated by missing local grounding cache.
- `paper/evidence/main_run_cache_correction.md` — Paper-facing cache-bug correction statement.
- `paper/evidence/paired_trajectory_robustness_table.csv` — Per-sample min-jerk versus linear trajectory robustness table.
- `paper/evidence/paired_trajectory_robustness_table.md` — Dataset-level trajectory robustness summary statistics.
- `paper/evidence/efficiency_analysis/timing_breakdown.json` — Stage-wise wall-clock timing aggregates.
- `paper/evidence/efficiency_analysis/timing_breakdown.csv` — Table-ready stage-wise timing data.
- `paper/evidence/efficiency_analysis/timing_breakdown.md` — Manuscript-readable Table 5 timing breakdown.
- `paper/evidence/primitive_diversity_analysis/summary.json` — Primitive sequence diversity and success/failure relationship.
- `paper/evidence/instruction_type_breakdown.json` — Verb-level success rates across variants.
- `paper/evidence/instruction_type_breakdown.md` — Manuscript-readable instruction-type breakdown.
- `paper/evidence/b2_llm_traj/blocker_report.json` — External LLM-trajectory baseline blocker report.
- `paper/evidence/b2_llm_traj/summary.json` — B2 status summary showing no usable API backend completed preflight.
- `paper/evidence/bc_experiment/bc_dataset.npz` — Extracted BC dataset with image/text features, 24-frame 6-DoF targets, sample IDs, and splits.
- `paper/evidence/bc_experiment/dataset_manifest.csv` — BC sample provenance and split manifest.
- `paper/evidence/bc_experiment/train_log.json` — 100-epoch BC training trace after encoder upgrade.
- `paper/evidence/bc_experiment/test_metrics.json` — BC held-out metrics: 6.37 cm MAE and 0.449 trajectory cosine.
- `paper/evidence/bc_experiment/summary.md` — BC interpretation and encoder-upgrade comparison.
- `paper/evidence/robot_readiness/metrics.csv` — Per-sample robotics-readiness metrics for SceneHand and B1.
- `paper/evidence/robot_readiness/summary.json` — Aggregate robot-readiness statistics and paired tests.
- `paper/evidence/robot_readiness/summary.md` — Trade-off interpretation for robot-readiness metrics.
- `paper/evidence/world_model_comparison/capability_table.md` — Structural comparison with Cosmos-Predict1, Wan-2, and SVD.
- `paper/evidence/world_model_comparison/summary.md` — World-model qualitative generation status and limitations.
- `manual_annotation/ga_audit_50/README.md` — LabelMe-ready manual grounding audit instructions.
- `manual_annotation/ga_audit_50/manifest.json` — Seed-42 50-sample manual GA audit manifest.
- `user_study/README.md` — User-study video rating protocol.
- `user_study/prolific_task_template.csv` — Prolific-ready anonymized video task template.
- `user_study/rating_form_template.json` — Five-axis Likert rating schema.
- `user_study/analysis_template.py` — User-study analysis scaffold with reliability and paired tests.
- `user_study/cost_estimate.md` — Prolific cost estimate.

## Available Figures

- `paper/figures/fig1_pipeline_overview.png` — Pipeline overview graphic.
- `paper/figures/fig2_qualitative_results.png` — Qualitative result examples.
- `paper/figures/fig3_cross_domain_ablation.pdf` — Cross-domain ablation success, velocity, and reprojection evidence; caption draft: `paper/figures/fig3_caption.md`.
- `paper/figures/fig4_trajectory_profiles.pdf` — Paired trajectory profile cases; caption draft: `paper/figures/fig4_trajectory_profiles_caption.md`.
- `paper/figures/fig5_paired_trajectory_scatter.pdf` — Paired min-jerk versus linear robustness scatter.
- `paper/figures/fig5_mano_refinement.pdf` — MANO refinement evidence figure.
- `paper/figures/fig6_stage_timing.pdf` — Stage-wise wall-clock timing stacked bars.
- `paper/figures/fig7_instruction_type_heatmap.pdf` — Instruction-type success-rate heatmap.

## Claim Calibration

- C1 (data for robotics): supported. The upgraded BC run uses ResNet18 ImageNet and all-MiniLM-L6-v2 encoders and reaches 6.37 cm held-out MAE; frame this as learnable imitation data, not robot execution precision.
- C2 (generation quality): supported with trade-off. SceneHand improves velocity safety and grasp configuration, while B1 is better on jerk integral, reachability ratio, trajectory length, and penetration proxy.
- C3 (vs world models): structural complementarity only. The capability table supports the claim that SceneHand exposes structured trajectories and stage-attributable failures, but there is no successful Cosmos/Wan/SVD qualitative API comparison.

## What Should NOT Be Claimed

- "We outperform world models on visual quality" — no successful Cosmos/Wan/SVD qualitative comparison was produced.
- "Our trajectories are robot-grade precision" — BC reaches 6.37 cm held-out MAE after encoder upgrade, which supports learnability but not precision teleoperation.
- "All design choices improve performance" — paired ablations and robot-readiness metrics are mixed.
- "SceneHand is uniformly more robot-ready than B1" — SceneHand trades better velocity safety and grasp coverage for worse jerk integral, path length, reachability, and penetration proxy.
- "B2 LLM-Traj failed because the method is weak" — the B2 result is an API/backend blocker, not a valid performance estimate.

## Recommended Paper Framing

- Focus on SceneHand as a structured complement to world models: explicit intermediate geometry, trajectory outputs, and stage-attributable failures.
- Lead with the paired 200-sample ablation design and the corrected grounding-cache audit.
- Present mixed findings honestly: min-jerk helps velocity safety, structured parsing helps some instruction types and grasp configuration, and not every component improves raw success.
- Use BC and robot-readiness as feasibility evidence for robotics data generation, not as proof of deployable robot execution.
- Avoid claims that exceed the current evidence; the strongest story is a transparent, inspectable pipeline with paired ablations and calibrated limitations.
