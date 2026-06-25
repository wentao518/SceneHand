# A2: Without 21-Keypoint Refinement Compared with Main

| metric | main | A2 no refinement | delta main - A2 |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.700 | 0.000 |
| Normalized IFA | 0.900 | 0.900 | 0.000 |
| Pipeline success | 19/20 | 19/20 | 0 |
| Mean inference time | 38.167 s | 22.955 s | +15.211 s |
| Main mean keypoint error before refinement | 26.312 px | n/a | n/a |
| Main mean keypoint error after refinement | 6.290 px | n/a | n/a |
| Logged refinement reduction | 20.023 px (76.1%) | disabled | n/a |

| sample | main artifact | A2 artifact | comparison |
|---|---|---|---|
| sample_01 | `logs/2026-06-19/main_run_v1/sample_01/sample_01_final_frame.png` | `logs/2026-06-19/a2_no_kpt_refine/sample_01/sample_01_final_frame.png` | refined vs raw WiLoR hand |
| sample_04 | `logs/2026-06-19/main_run_v1/sample_04/sample_04_final_frame.png` | `logs/2026-06-19/a2_no_kpt_refine/sample_04/sample_04_final_frame.png` | refined vs raw WiLoR hand |
| sample_15 | `logs/2026-06-19/main_run_v1/sample_15/sample_15_final_frame.png` | `logs/2026-06-19/a2_no_kpt_refine/sample_15/sample_15_final_frame.png` | refined vs raw WiLoR hand |

**Honest assessment:** refinement has strong internal reprojection evidence but
no effect on IFA or pass rate in these 20 samples. A2 does not compute a
post-refinement error by definition; the 76.1% reduction is traced to main's
paired before/after Stage 5 logs, not imputed into A2.
