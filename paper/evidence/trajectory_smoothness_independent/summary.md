# Validator-Independent Trajectory Smoothness

These metrics do not use the Stage-7 velocity-change threshold.
They are computed from the same reconstructed 24-frame wrist trajectories used by the BC and robot-readiness analyses.

| Dataset | Method | Normalized jerk mean | SPARC mean | n |
|---|---|---:|---:|---:|
| Custom-20 | B1 linear | 12432.31 | -2.414 | 17 |
| HO-3D-180 | B1 linear | 10891.63 | -2.882 | 167 |
| Custom-20 | SceneHand core | 4850.04 | -1.632 | 20 |
| HO-3D-180 | SceneHand core | 7539.05 | -1.941 | 167 |

## Paired tests

- normalized_jerk: SceneHand mean 7417.927, B1 mean 11179.487, n=176, Wilcoxon p=4.31e-29 (lower is better).
- sparc: SceneHand mean -1.941, B1 mean -2.817, n=176, Wilcoxon p=1.24e-30 (higher is better).
