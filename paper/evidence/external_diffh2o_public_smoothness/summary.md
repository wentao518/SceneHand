# DiffH2O Public Output Smoothness Reference

This is a real cross-method numeric reference computed from the official DiffH2O public output file bundled with the released checkpoint archive.
It is not an end-to-end source-scene baseline because DiffH2O generates GRAB-space 3D hand-object interactions rather than RGB-D source-scene overlays.

- Source file: `external_baselines/diffh2o/save/diffh2o_full/samples_000200000/results_test_objects_unseen.npy`
- Number of generated sequences: 16
- Active wrist trajectory: selected as the left/right wrist with larger path length.
- Scale note: raw DiffH2O coordinates are not assumed to be SceneHand meters; use normalized jerk and SPARC for scale-insensitive comparison.

| Metric | Mean | Median | Std | n |
|---|---:|---:|---:|---:|
| Max step speed, resampled 24 (raw units/s) | 2.4104 | 2.4353 | 0.4160 | 16 |
| Normalized jerk, resampled 24 | 96414.2620 | 93975.4240 | 38328.3350 | 16 |
| SPARC, resampled 24 | -1.8652 | -1.8855 | 0.4023 | 16 |

Paper-safe interpretation: DiffH2O now has a real numeric smoothness reference in Table 2, but it remains a different task family rather than a direct success-rate competitor.
