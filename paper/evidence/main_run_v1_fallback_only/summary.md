# Main Run v1 Summary

- Logs root: `logs/2026-06-19/main_run_v1`
- Strict IFA: 14/20 = 0.700 (`paper/evidence/main_run_v1/normalized_ifa/per_sample.csv`)
- Normalized IFA: 17/20 = 0.850 (`paper/evidence/main_run_v1/normalized_ifa/per_sample.csv`)
- Proxy GA: 20/20 = 1.000 (`paper/evidence/main_run_v1/mask_sanity.json`, ga_source: `sam2_self_consistency`)
- Mean inference time: 15.169 s/sample (`logs/2026-06-19/main_run_v1/inference_20_summary.json` + per-stage summaries)
- GMP: not recorded in this run; no traceable peak CUDA memory artifact exists.

## Mean Per-Stage Time

| stage | mean seconds | source pattern |
|---|---:|---|
| load | 0.130 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_load/summary.json` |
| grounding | 12.998 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_grounding/summary.json` |
| segmentation | 0.170 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_segmentation/summary.json` |
| geometry | 0.355 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_geometry/summary.json` |
| hand | 0.153 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_hand/summary.json` |
| parse | 0.002 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_parse/summary.json` |
| trajectory | 0.456 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_trajectory/summary.json` |
| render | 0.904 | `logs/2026-06-19/main_run_v1/<sample_id>/stage_*_render/summary.json` |

## Failure Distribution

| type | count |
|---|---:|
| OK | 19 |
| F1 | 0 |
| F2 | 1 |
| F3 | 0 |
| F4 | 0 |
| F5 | 0 |
| F6 | 0 |
| F7 | 0 |

## Sample Status

- Success samples: sample_01, sample_02, sample_03, sample_04, sample_05, sample_06, sample_07, sample_08, sample_09, sample_10, sample_12, sample_13, sample_14, sample_15, sample_16, sample_17, sample_18, sample_19, sample_20
- Failed / taxonomy-flagged samples: sample_11

## Traceability

- Stage 2 labels, votes, arbitration, and final bboxes: `logs/2026-06-19/main_run_v1/<sample_id>/stage_02_grounding/summary.json`
- Stage 3 masks: `logs/2026-06-19/main_run_v1/<sample_id>/stage_03_segmentation/mask.npy` and `mask.png`
- Stage 5 hand metrics: `logs/2026-06-19/main_run_v1/<sample_id>/stage_05_hand/summary.json`
- Stage 6 parse schema: `logs/2026-06-19/main_run_v1/<sample_id>/stage_06_parse/summary.json`
- Stage 7 trajectory validation: `logs/2026-06-19/main_run_v1/<sample_id>/stage_07_trajectory/summary.json`
- Stage 8 render artifacts: `logs/2026-06-19/main_run_v1/<sample_id>/stage_08_render/summary.json`

## Caveats

- Proxy GA is not paper-grade grounding accuracy; it is SAM2 self-consistency only.
- 20 samples are too few for paper-grade claims; v2 expansion is needed.
- Stage 2 did not run dual Qwen VLM voting because `DASHSCOPE_API_KEY` / model identifiers were unavailable; it used the existing local fallback path.
- GMP is missing because peak CUDA memory was not instrumented in `scripts/run_inference_20.py` during this run.
