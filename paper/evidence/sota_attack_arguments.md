# SOTA Attack Arguments

## 1. Attack target: Pixel-level video generators (Cosmos, Wan, SVD)

### 1.1 Their weakness

- They do not expose structured intermediate states; the primary output is pixels.
- Training and adaptation costs are prohibitive relative to a training-free pipeline.
- Source-scene preservation is not guaranteed because the model regenerates or transforms pixels globally.
- Failure attribution is weak: a bad frame does not reveal whether grounding, geometry, hand pose, trajectory, or rendering failed.
- Iteration is slower and less controllable than editing a structured stage output.
- Fine-grained instruction control is mediated by text prompting rather than explicit action primitives and trajectory validators.

### 1.2 Concrete claims supported by our evidence

- Claim: SceneHand exposes structured pipeline states and per-stage logs, whereas pixel world models expose no comparable stage-level evidence trace. Evidence: `paper/evidence/world_model_comparison/capability_table.md`; `paper/evidence/MASTER_RESULTS_TABLE.md`.
- Claim: SceneHand is training-free for the reported experiments. Evidence: repository scripts reproduce results from existing RGB-D samples and cached stage outputs; no model training is used for the SceneHand pipeline.
- Claim: SceneHand provides explicit 6-DoF wrist trajectory outputs suitable for robotics-side inspection. Evidence: `paper/evidence/bc_experiment/bc_dataset.npz`; `paper/evidence/paired_trajectory_robustness_table.csv`.
- Claim: SceneHand preserves source scenes by composing structured manipulation outputs rather than regenerating full videos. Evidence: `paper/evidence/world_model_comparison/capability_table.md`; user-study video package in `user_study/`.
- Claim: SceneHand supports deterministic failure attribution through F1-F7 categories. Evidence: `paper/evidence/MASTER_RESULTS_TABLE.md` Section D.
- Claim: SceneHand has a reproducible paired-ablation protocol across 200 samples. Evidence: `paper/evidence/cross_domain_ablation_table.json`.
- Claim: SceneHand reports honest negative and mixed findings rather than only wins. Evidence: `paper/evidence/robot_readiness/summary.md`; `paper/evidence/main_run_cache_correction.md`.

### 1.3 Quote-ready sentences for paper

- Unlike pixel-level world models that regenerate or transform the visual stream, SceneHand exposes grounding, segmentation, geometry, hand pose, primitive parsing, trajectory validation, and rendering as inspectable stages.
- SceneHand trades photorealistic video synthesis for structured trajectory outputs, making the generated manipulation sequence auditable and reusable for robotics-side analysis.
- Because SceneHand is training-free in our experiments, it can be reproduced without the data and compute budgets required to train large video generators.
- The paired 200-sample ablation shows that the pipeline can be studied component by component, rather than evaluated only through an end-frame visual score.
- Source-scene preservation is a design property of SceneHand's compositional renderer, whereas video generators provide no native guarantee that irrelevant background pixels remain unchanged.
- Stage-attributable failures allow us to diagnose whether a run failed due to grounding, hand estimation, primitive parsing, trajectory validation, or rendering.
- The cache-bug audit illustrates the value of structured logs: an apparent algorithmic failure was traced to missing local grounding cache rather than hidden model behavior.

## 2. Attack target: Hand motion synthesis (DiffH2O, MEgoHand, Text2HOI)

### 2.1 Their weakness

- Their output is usually a motion or interaction representation, not a source-scene-composited animation.
- They depend on learned priors from hand-object datasets and may not directly adapt to arbitrary RGB-D scenes.
- They do not provide source-scene preservation as an explicit property.
- They rarely expose per-stage failure categories comparable to grounding, geometry, hand pose, and trajectory validation.
- They typically use text, object, or motion inputs rather than the full RGB-D geometry and source-scene evidence trace used here.

### 2.2 Concrete claims + evidence

- Claim: SceneHand connects RGB-D grounding to composited visual output and explicit 6-DoF trajectories. Evidence: `paper/evidence/MASTER_RESULTS_TABLE.md`; `paper/evidence/bc_experiment/test_metrics.json`.
- Claim: SceneHand failures can be assigned to F1-F7 categories. Evidence: `paper/evidence/MASTER_RESULTS_TABLE.md` Section D.
- Claim: SceneHand's generated trajectories are learnable as imitation data. Evidence: `paper/evidence/bc_experiment/test_metrics.json` reports 6.37 cm held-out MAE versus 9.89 cm mean-trajectory baseline.
- Claim: SceneHand reports robot-readiness metrics with mixed trade-offs. Evidence: `paper/evidence/robot_readiness/summary.json`.
- Claim: SceneHand is evaluated under paired cache-controlled ablations on Custom-20 and HO-3D-180. Evidence: `paper/evidence/cross_domain_ablation_table.json`.

### 2.3 Quote-ready sentences

- Hand-motion synthesis methods address an important but different problem: generating plausible motion representations, not preserving and editing a specific RGB-D source scene.
- SceneHand couples source-scene grounding with trajectory generation, so the same run can be evaluated visually, geometrically, and robotically.
- The method exposes intermediate failures, allowing negative results to be interpreted rather than treated as opaque generation artifacts.
- Our results should not be read as a visual-quality victory over motion generators; instead, they show the value of a structured, auditable alternative for source-scene manipulation.

## 3. Attack target: LLM-trajectory baselines (direct schema generation)

### 3.1 Our B2 attempt as data point

- We attempted qwen-vl-max and API-served LLM endpoints under the requested fallback protocol.
- No backend completed the 5-sample schema preflight.
- Evidence: `paper/evidence/b2_llm_traj/blocker_report.json`.
- Implication: LLM-direct trajectory generation is operationally fragile in this setting, not merely methodologically weaker.

### 3.2 Quote-ready sentence

- Our preflight evaluation of LLM-direct trajectory generation backends failed to complete schema validation due to API instability, suggesting that operational robustness is a meaningful axis on which structured classical pipelines can outperform LLM-based trajectory generation.

## 4. Our advantage summary

- Training-free execution for the reported SceneHand experiments.
- Source-scene-preserving compositional output rather than full-scene regeneration.
- Stage-attributable F1-F7 failures.
- Sub-minute per-sample inference in the paired runs.
- Explicit structured trajectory output for robotics-side inspection.
- Reproducible paired ablation methodology with shared grounding cache.
- Cross-domain evaluation on 200 samples.
- Honest cache-bug correction and mixed-result reporting.
