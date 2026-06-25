# A1: Without Dual VLM Compared with Main

| metric | main dual VLM | A1 local fallback | delta main - A1 |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.700 | 0.000 |
| Normalized IFA | 0.900 | 0.850 | +0.050 |
| Pipeline success | 19/20 | 20/20 | -1 sample |
| Mean inference time | 38.167 s | 15.752 s | +22.414 s |

| sample | main prediction | A1 prediction | normalized outcome |
|---|---|---|---|
| sample_08 | faucet handle | Turn on the faucet. | main rescues A1 error |
| sample_09 | teapot | purple clay teapot | main rescues A1 error |
| sample_17 | charger | Unplug charger | main rescues A1 error |

Main also regresses on `sample_03` because `the Mac laptop` is not in the locked
equivalence list, and on `sample_11` because a VLM bbox violates the output
schema. The net normalized gain is one sample (+0.050).

**Honest assessment:** DC1 has positive but modest label evidence and a clear
latency/reliability cost. This is not a uniformly better result.
