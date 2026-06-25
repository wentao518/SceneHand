# Master Results Table

## A. Cross-Domain Paired Ablation (5 variants x 2 datasets)

| Variant | Custom-20 Success | C20 F5 | C20 Mean Δv | HO-3D Success | HO F5 | HO Mean Δv |
|---|---:|---:|---:|---:|---:|---:|
| B1 baseline | 17/20 | 3 | 0.338 | 167/180 | 8 | 0.223 |
| B1 + MANO refinement | 16/20 | 4 | 0.324 | 166/180 | 9 | 0.223 |
| B1 + structured parsing | 16/20 | 4 | 0.340 | 165/180 | 10 | 0.224 |
| SceneHand (core) | 20/20 | 0 | 0.109 | 167/180 | 8 | 0.088 |
| Optional full stack | 20/20 | 0 | 0.159 | 165/180 | 10 | 0.088 |

## B. Robot-Readiness Trade-off

| Metric | SceneHand core mean | B1 linear mean | Winner | Δ |
|---|---:|---:|---|---:|
| Jerk integral | 2.3817 | 2.0280 | B1 linear | 0.3537 |
| Max acceleration norm | 0.4679 | 0.5301 | SceneHand core | -0.0622 |
| Trajectory length | 0.5488 | 0.4616 | B1 linear | 0.0871 |
| Reachability ratio | 0.9060 | 0.9531 | B1 linear | -0.0472 |
| Grasp coverage proxy | 0.5137 | 0.5024 | SceneHand core | 0.0113 |
| Penetration ratio proxy | 0.0448 | 0.0266 | B1 linear | 0.0182 |

## C. BC Feasibility

| Metric | Value | Comparison |
|---|---:|---|
| Held-out MAE | 6.37 cm | Mean baseline 9.89 cm |
| Cosine similarity | 0.449 | Trajectory-shape cosine |
| Encoder backend | ResNet18 ImageNet + all-MiniLM-L6-v2 | Frozen image/text encoders |
| N samples | 186 | Successful generated samples |

## D. Independent HO-3D Metadata Evaluation

| Run | Wrist 3D mean (cm) | Wrist 2D mean (px) | Object IoU | Hand IoU |
|---|---:|---:|---:|---:|
| B1 linear | 6.62 | 22.7 | 0.649 | 0.711 |
| SceneHand core | 6.62 | 22.7 | 0.636 | 0.711 |
| Optional full stack | 6.96 | 28.6 | 0.636 | 0.711 |

## E. Auditability Case Study

| Item | Value |
|---|---:|
| Obsolete stale HO-3D result | 100/180 |
| Audited F1 failures | 69 |
| Repaired affected samples reaching downstream success | 68/69 |
| Corrected SceneHand core result | 167/180 |
| Optional full-stack result | 165/180 |
