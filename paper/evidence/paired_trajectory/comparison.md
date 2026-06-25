# Paired Trajectory Comparison

## Protocol Status

- Mode: `log_only_degraded`.
- Samples with complete cached keyframe tensors required for pure replay: 0/20.
- No VLM, SAM2, WiLoR, or pipeline command was invoked by this analysis.
- The Stage 7 cache stores only primitive names and summary metrics, not the transforms, poses, local geometry, MANO parameters, and table-plane tensors needed to recompute interpolation.
- Therefore the table below extracts the existing main and A4 logs. Both runs use the same canonical samples and configuration except interpolation, but they made independent perception calls and RANSAC estimates.
- Fully identical inputs cannot be verified from the logged summaries (0/20 rows match every logged input field). This is not a clean fixed-input causal replay.

## Results

Min-jerk passes 19/20 total samples (19/19 reaching Stage 7); linear passes 15/20 (15/19 reaching Stage 7).

| sample | min-jerk delta (m/s) | min-jerk | linear delta (m/s) | linear | bbox | geometry center | plane | wrist | primitives | verified paired |
|---|---:|---|---:|---|---|---|---|---|---|---|
| sample_01 | 0.065250 | pass | 0.225976 | pass | no | yes | no | yes | yes | no |
| sample_02 | 0.056070 | pass | 0.259232 | pass | no | yes | no | yes | yes | no |
| sample_03 | 0.233344 | pass | 0.395889 | pass | no | yes | no | yes | yes | no |
| sample_04 | 0.486721 | pass | 0.157895 | pass | yes | yes | no | yes | yes | no |
| sample_05 | 0.468863 | pass | 0.279470 | pass | no | yes | no | yes | yes | no |
| sample_06 | 0.078067 | pass | 0.239925 | pass | no | yes | no | yes | yes | no |
| sample_07 | 0.110118 | pass | 0.489290 | pass | no | yes | no | yes | yes | no |
| sample_08 | 0.199054 | pass | 0.275933 | pass | no | no | no | yes | yes | no |
| sample_09 | 0.069944 | pass | 0.357305 | pass | no | yes | no | yes | yes | no |
| sample_10 | 0.042761 | pass | 0.340396 | pass | no | yes | no | yes | yes | no |
| sample_11 | n/a | not_reached | n/a | not_reached | no | no | no | no | no | no |
| sample_12 | 0.043884 | pass | 0.288084 | pass | no | yes | no | yes | yes | no |
| sample_13 | 0.091563 | pass | 0.503425 | fail | no | no | no | yes | yes | no |
| sample_14 | 0.042805 | pass | 0.340594 | pass | no | yes | no | yes | yes | no |
| sample_15 | 0.088921 | pass | 0.506209 | fail | no | no | no | yes | yes | no |
| sample_16 | 0.175624 | pass | 1.098568 | fail | no | yes | no | yes | yes | no |
| sample_17 | 0.176075 | pass | 0.537348 | fail | no | no | no | yes | yes | no |
| sample_18 | 0.150489 | pass | 0.412509 | pass | no | no | no | yes | yes | no |
| sample_19 | 0.084667 | pass | 0.483635 | pass | yes | yes | no | yes | yes | no |
| sample_20 | 0.042848 | pass | 0.337797 | pass | no | no | no | yes | yes | no |

## Interpretation

The observed logs show four linear-only F5 failures (`sample_13`, `sample_15`, `sample_16`, and `sample_17`) while all 19 main samples reaching Stage 7 pass. This is strong robustness evidence under repeated end-to-end runs, but not a clean paired causal estimate because the cache is insufficient and upstream outputs were not frozen. The paper must use this wording and list exact cached replay as future protocol work.
