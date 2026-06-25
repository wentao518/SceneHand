# B1 WiLoR + Linear Summary

- Logs root: `logs/2026-06-19/b1_wilor_linear`
- Strict IFA: 14/20 = 0.700
- Normalized IFA: 17/20 = 0.850
- Proxy GA: 20/20 = 1.000 (`sam2_self_consistency`, not paper-grade)
- Mean inference time: 11.077 s/sample
- GMP: not recorded
- Failure distribution: OK=16, F2=1, F5=3
- Failed samples: sample_11, sample_13, sample_16, sample_19

## Caveats

- Stage 2 used the same local fallback caveat as main because DashScope VLM credentials were unavailable.
- B1 failures are real trajectory validation failures from the linear interpolation mode; thresholds were not relaxed.
