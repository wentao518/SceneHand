# a1_no_dual_vlm Summary

- Success: 20/20
- Strict IFA: 14/20 = 0.700
- Normalized IFA: 17/20 = 0.850
- Proxy GA: 19/20 = 0.950 (`sam2_self_consistency`, not paper-grade)
- Mean inference time: 15.752 s/sample
- Grounding modes: dual VLM=0, single VLM=0, local=20, failed=0, local quality fallback=1
- GMP: not recorded; no value is inferred after the run.

## Failure Distribution

| type | count |
|---|---:|
| OK | 19 |
| F2 | 1 |

## Sample Status

- Success: sample_01, sample_02, sample_03, sample_04, sample_05, sample_06, sample_07, sample_08, sample_09, sample_10, sample_11, sample_12, sample_13, sample_14, sample_15, sample_16, sample_17, sample_18, sample_19, sample_20
- Failed: none

## Caveats

- Proxy GA checks SAM2 mask artifact self-consistency; it is not paper-grade GA.
- This run has only 20 samples; v2 expansion is required.
- Missing stage artifacts are counted as failures, not imputed.
- GMP was not recorded by the pipeline.
