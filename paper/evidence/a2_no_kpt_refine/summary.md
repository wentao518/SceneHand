# a2_no_kpt_refine Summary

- Success: 19/20
- Strict IFA: 14/20 = 0.700
- Normalized IFA: 18/20 = 0.900
- Proxy GA: 19/20 = 0.950 (`sam2_self_consistency`, not paper-grade)
- Mean inference time: 22.955 s/sample
- Grounding modes: dual VLM=19, single VLM=0, local=0, failed=1, local quality fallback=0
- GMP: not recorded; no value is inferred after the run.

## Failure Distribution

| type | count |
|---|---:|
| OK | 19 |
| F1 | 1 |

## Sample Status

- Success: sample_01, sample_02, sample_03, sample_04, sample_05, sample_06, sample_07, sample_08, sample_09, sample_10, sample_12, sample_13, sample_14, sample_15, sample_16, sample_17, sample_18, sample_19, sample_20
- Failed: sample_11

## Caveats

- Proxy GA checks SAM2 mask artifact self-consistency; it is not paper-grade GA.
- This run has only 20 samples; v2 expansion is required.
- Missing stage artifacts are counted as failures, not imputed.
- GMP was not recorded by the pipeline.
