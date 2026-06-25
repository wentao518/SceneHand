# B1 Compared To Main

| metric | main_run_v1 | B1 WiLoR + linear | delta main - B1 |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.700 | 0.000 |
| Normalized IFA | 0.850 | 0.850 | 0.000 |
| Proxy GA | 1.000 | 1.000 | 0.000 |
| Mean inference time (s) | 15.169 | 11.077 | 4.091 |
| Failure count | 1 | 4 | -3 |

## Qualitative References

| sample | main final frame | B1 final frame | note |
|---|---|---|---|
| sample_01 | `logs/2026-06-19/main_run_v1/sample_01/sample_01_final_frame.png` | `logs/2026-06-19/b1_wilor_linear/sample_01/sample_01_final_frame.png` | compare rendered final frame |
| sample_04 | `logs/2026-06-19/main_run_v1/sample_04/sample_04_final_frame.png` | `logs/2026-06-19/b1_wilor_linear/sample_04/sample_04_final_frame.png` | compare rendered final frame |
| sample_13 | `logs/2026-06-19/main_run_v1/sample_13/sample_13_final_frame.png` | `missing` | B1 trajectory failed before final frame |
| sample_16 | `logs/2026-06-19/main_run_v1/sample_16/sample_16_final_frame.png` | `missing` | B1 trajectory failed before final frame |
| sample_19 | `logs/2026-06-19/main_run_v1/sample_19/sample_19_final_frame.png` | `missing` | B1 trajectory failed before final frame |

## Honest Assessment

B1 matches main on label-only IFA because both runs share the same Stage 2 grounding labels under the current local fallback environment. It is worse on trajectory robustness: three samples fail F5 under linear interpolation, while main has no F5 failures. This is a thesis-threatening result for IFA as the primary differentiator and shifts the usable evidence toward trajectory/failure robustness rather than label accuracy.

**THESIS-THREATENING FINDING:** B1 normalized IFA is within 0.10 of main (gap = 0.000). Stop before G5/G6 for human review.
