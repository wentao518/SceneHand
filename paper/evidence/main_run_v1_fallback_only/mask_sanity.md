# SAM2 Self-Mask Sanity Check

This is a proxy GA sanity check only. It verifies that the SAM2 mask artifact exists and is non-empty, then scores the mask against itself.

- GA source: `sam2_self_consistency`
- Paper-grade: `false`
- Proxy GA: 20.0/20 = 1.000

| sample | mask npy | nonzero pixels | area ratio | proxy GA |
|---|---|---:|---:|---:|
| sample_01 | `logs/2026-06-19/main_run_v1/sample_01/stage_03_segmentation/mask.npy` | 19249 | 0.020887 | 1.0 |
| sample_02 | `logs/2026-06-19/main_run_v1/sample_02/stage_03_segmentation/mask.npy` | 9933 | 0.010778 | 1.0 |
| sample_03 | `logs/2026-06-19/main_run_v1/sample_03/stage_03_segmentation/mask.npy` | 95114 | 0.103205 | 1.0 |
| sample_04 | `logs/2026-06-19/main_run_v1/sample_04/stage_03_segmentation/mask.npy` | 10829 | 0.011750 | 1.0 |
| sample_05 | `logs/2026-06-19/main_run_v1/sample_05/stage_03_segmentation/mask.npy` | 27340 | 0.029666 | 1.0 |
| sample_06 | `logs/2026-06-19/main_run_v1/sample_06/stage_03_segmentation/mask.npy` | 1692 | 0.001836 | 1.0 |
| sample_07 | `logs/2026-06-19/main_run_v1/sample_07/stage_03_segmentation/mask.npy` | 47426 | 0.051461 | 1.0 |
| sample_08 | `logs/2026-06-19/main_run_v1/sample_08/stage_03_segmentation/mask.npy` | 16942 | 0.018383 | 1.0 |
| sample_09 | `logs/2026-06-19/main_run_v1/sample_09/stage_03_segmentation/mask.npy` | 6217 | 0.006746 | 1.0 |
| sample_10 | `logs/2026-06-19/main_run_v1/sample_10/stage_03_segmentation/mask.npy` | 13062 | 0.014173 | 1.0 |
| sample_11 | `logs/2026-06-19/main_run_v1/sample_11/stage_03_segmentation/mask.npy` | 619124 | 0.671793 | 1.0 |
| sample_12 | `logs/2026-06-19/main_run_v1/sample_12/stage_03_segmentation/mask.npy` | 4917 | 0.005335 | 1.0 |
| sample_13 | `logs/2026-06-19/main_run_v1/sample_13/stage_03_segmentation/mask.npy` | 14242 | 0.015454 | 1.0 |
| sample_14 | `logs/2026-06-19/main_run_v1/sample_14/stage_03_segmentation/mask.npy` | 31999 | 0.034721 | 1.0 |
| sample_15 | `logs/2026-06-19/main_run_v1/sample_15/stage_03_segmentation/mask.npy` | 10464 | 0.011354 | 1.0 |
| sample_16 | `logs/2026-06-19/main_run_v1/sample_16/stage_03_segmentation/mask.npy` | 16829 | 0.018261 | 1.0 |
| sample_17 | `logs/2026-06-19/main_run_v1/sample_17/stage_03_segmentation/mask.npy` | 27983 | 0.030363 | 1.0 |
| sample_18 | `logs/2026-06-19/main_run_v1/sample_18/stage_03_segmentation/mask.npy` | 2647 | 0.002872 | 1.0 |
| sample_19 | `logs/2026-06-19/main_run_v1/sample_19/stage_03_segmentation/mask.npy` | 32062 | 0.034789 | 1.0 |
| sample_20 | `logs/2026-06-19/main_run_v1/sample_20/stage_03_segmentation/mask.npy` | 31912 | 0.034627 | 1.0 |
