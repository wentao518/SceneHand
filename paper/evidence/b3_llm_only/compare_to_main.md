# B3 LLM-only Compared with Main

| metric | main | B3 LLM-only | delta main - B3 |
|---|---:|---:|---:|
| Pipeline/render success | 19/20 | 0/20 | +0.950 |
| Strict IFA | 0.700 | 0.000 | +0.700 |
| Normalized IFA | 0.900 | 0.000 | +0.900 |
| Valid trajectory schema | 19/20 pipeline success | 0/20 | +0.950 |
| Mean inference time | 38.167 s | 157.493 s | -119.326 s |
| F7 failures | 0 | 20 | -20 |
| API retries | 0 | 0 | 0 |

## Qualitative Comparison

No B3 final frames exist, so a rendered side-by-side would be misleading.

| sample | main final frame | B3 result |
|---|---|---|
| sample_01 | `logs/2026-06-19/main_run_v1/sample_01/sample_01_final_frame.png` | API connection failure; no schema/render |
| sample_08 | `logs/2026-06-19/main_run_v1/sample_08/sample_08_final_frame.png` | API connection failure; no schema/render |
| sample_17 | `logs/2026-06-19/main_run_v1/sample_17/sample_17_final_frame.png` | API connection failure; no schema/render |

## Honest Assessment

B3 is unusable in this configured run: it is slower and produces no valid
trajectory. This supports the deployment-reliability case for the structured
pipeline, but it is weak evidence about LLM motion quality because all failures
occurred at API transport completion rather than after receiving malformed or
physically poor keypoints. Phase 2 should repeat B3 with a verified endpoint or
local model while preserving the same one-shot, zero-retry protocol.
