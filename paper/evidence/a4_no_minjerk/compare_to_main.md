# A4: Without Min-Jerk Compared with Main

| metric | main min-jerk | A4 linear | delta main - A4 |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.600 | +0.100 |
| Normalized IFA | 0.900 | 0.800 | +0.100 |
| Pipeline success | 19/20 | 15/20 | +4 samples |
| F5 failures | 0 | 4 | -4 failures |
| Stage-7 pass among reached samples | 19/19 | 15/19 | +21.1 pp |
| Mean inference time | 38.167 s | 20.335 s | +17.832 s |

IFA differences are confounded by fresh remote VLM calls; A4 changes only the
trajectory interpolation switch, but Stage 2 outputs were not identical.

| sample | main max velocity delta | A4 linear max velocity delta | outcome |
|---|---:|---:|---|
| sample_13 | 0.091563 | 0.503425 | main pass, A4 F5 |
| sample_15 | 0.088921 | 0.506209 | main pass, A4 F5 |
| sample_16 | 0.175624 | 1.098568 | main pass, A4 F5 |
| sample_17 | 0.176075 | 0.537348 | main pass, A4 F5 |
| sample_19 | 0.084667 | 0.483635 | both pass; linear near threshold |

**Honest assessment:** A4 is the strongest component ablation. Min-jerk avoids
four F5 failures under the validator. Remote grounding variability remains a
confound for exact paired geometry and all IFA differences.
