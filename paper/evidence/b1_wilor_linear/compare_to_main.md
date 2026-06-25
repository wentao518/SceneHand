# B1 WiLoR + Linear Compared with Main

| metric | main | B1 | main - B1 |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.550 | +0.150 |
| Normalized IFA | 0.900 | 0.800 | +0.100 |
| Proxy GA | 0.950 | 0.950 | 0.000 |
| Pipeline success | 19/20 | 16/20 | +3 samples |
| Stage-7 validation, reached samples | 19/19 | 16/19 | +15.8 pp |
| F5 trajectory failures | 0 | 3 | -3 failures |
| Mean inference time | 38.167 s | 25.122 s | +13.045 s |
| Retry count | 0 | 0 | 0 |

IFA is not a clean B1 effect in this run. Main and B1 used the same VLM
configuration, but each made fresh remote calls and received different labels
and bboxes. The controlled evidence below is therefore the trajectory
validation behavior, with this grounding variability retained as a caveat.

## Per-Sample Trajectory Metrics

| sample | main min-jerk max velocity delta (m/s) | B1 linear max velocity delta (m/s) | main pass | B1 pass |
|---|---:|---:|---:|---:|
| sample_01 | 0.065250 | 0.237465 | yes | yes |
| sample_02 | 0.056070 | 0.256031 | yes | yes |
| sample_03 | 0.233344 | 0.379999 | yes | yes |
| sample_04 | 0.486721 | 0.157895 | yes | yes |
| sample_05 | 0.468863 | 0.323442 | yes | yes |
| sample_06 | 0.078067 | 0.233885 | yes | yes |
| sample_07 | 0.110118 | 0.485944 | yes | yes |
| sample_08 | 0.199054 | 0.290748 | yes | yes |
| sample_09 | 0.069944 | 0.365440 | yes | yes |
| sample_10 | 0.042761 | 0.371136 | yes | yes |
| sample_11 | n/a | n/a | grounding failed | grounding failed |
| sample_12 | 0.043884 | 0.276492 | yes | yes |
| sample_13 | 0.091563 | 0.503609 | yes | no |
| sample_14 | 0.042805 | 0.338521 | yes | yes |
| sample_15 | 0.088921 | 0.499085 | yes | yes |
| sample_16 | 0.175624 | 1.127629 | yes | no |
| sample_17 | 0.176075 | 0.519664 | yes | no |
| sample_18 | 0.150489 | 0.409489 | yes | yes |
| sample_19 | 0.084667 | 0.484873 | yes | yes |
| sample_20 | 0.042848 | 0.340990 | yes | yes |

The validator threshold is `< 0.5 m/s`. No trajectory retries were performed.

## Failure Types

| failure | main | B1 |
|---|---:|---:|
| F1 grounding | 1 | 1 |
| F5 trajectory | 0 | 3 |
| all other F1-F7 | 0 | 0 |

## Qualitative Cases

| sample | main artifact | B1 artifact | observation |
|---|---|---|---|
| sample_13 | `logs/2026-06-19/main_run_v1/sample_13/sample_13_final_frame.png` | no final frame | min-jerk passes at 0.091563; linear fails at 0.503609 |
| sample_16 | `logs/2026-06-19/main_run_v1/sample_16/sample_16_final_frame.png` | no final frame | min-jerk passes at 0.175624; linear fails at 1.127629 |
| sample_17 | `logs/2026-06-19/main_run_v1/sample_17/sample_17_final_frame.png` | no final frame | min-jerk passes at 0.176075; linear fails at 0.519664 |
| sample_19 | `logs/2026-06-19/main_run_v1/sample_19/sample_19_final_frame.png` | `logs/2026-06-19/b1_wilor_linear/sample_19/sample_19_final_frame.png` | linear is near threshold at 0.484873 versus 0.084667 |

## Honest Assessment

The strongest B1 evidence is trajectory robustness: min-jerk eliminates three
validation failures and substantially lowers velocity discontinuity in most
samples. It is not uniformly lower (`sample_04/05` are counterexamples), and
the independent VLM calls confound label and bbox equality. A Phase 2 paired
evaluation should replay exactly the same Stage 2 artifacts for both methods.
