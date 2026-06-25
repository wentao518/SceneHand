# HO-3D GT Pose and Grounding Evaluation

This audit uses official HO-3D metadata for the adapted 180 single-frame samples. It evaluates target-box and initial wrist alignment against ground truth, independent of the Stage-7 velocity validator. It is not a full trajectory ADE/FDE benchmark because the paper's instructions synthesize new grasp motions from single frames.

| Run | n | Wrist 3D err mean/median (cm) | Wrist 2D err mean/median (px) | Object bbox IoU mean | Hand bbox IoU mean |
|---|---:|---:|---:|---:|---:|
| B1 linear | 180 | 6.62/5.10 | 22.7/12.0 | 0.649 | 0.711 |
| SceneHand core | 180 | 6.62/5.10 | 22.7/12.0 | 0.636 | 0.711 |
| +MANO refinement | 180 | 6.96/4.47 | 28.6/15.4 | 0.636 | 0.711 |
| +structured parsing | 180 | 6.62/5.10 | 22.7/12.0 | 0.636 | 0.711 |
| Full optional stack | 180 | 6.96/4.47 | 28.6/15.4 | 0.636 | 0.711 |

Interpretation: the best-success configuration (SceneHand core) is not worse than the full optional stack on GT wrist alignment. The optional refinement/parsing stack should therefore be described as diagnostic/geometry-supporting rather than as the flagship success configuration.
