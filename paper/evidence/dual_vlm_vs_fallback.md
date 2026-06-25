# Dual VLM vs. Local Fallback Grounding

Both runs use the same 20 canonical samples and normalized label-equivalence
protocol. The fallback control is preserved in
`paper/evidence/main_run_v1_fallback_only/`; the dual-VLM run is in
`paper/evidence/main_run_v1/`.

| metric | fallback-only | dual-VLM run | delta |
|---|---:|---:|---:|
| Strict IFA | 0.700 | 0.700 | 0.000 |
| Normalized IFA | 0.850 | 0.900 | +0.050 |
| Recovered labels | 20/20 | 19/20 | -1 |

## Changed Samples

| sample | fallback prediction | fallback norm. | dual prediction | dual norm. | outcome |
|---|---|---:|---|---:|---|
| sample_01 | Sprite | pass | bottle | pass | semantic category changed; normalized result unchanged |
| sample_03 | Mac laptop | pass | the Mac laptop | fail | article-prefixed synonym is not in the locked equivalence list |
| sample_08 | Turn on the faucet. | fail | faucet handle | pass | rescued by object/affordance-part label |
| sample_09 | purple clay teapot | fail | teapot | pass | rescued by exact object label |
| sample_11 | door | pass | missing | fail | both APIs returned, but an out-of-range bbox caused Stage 2 failure before payload persistence |
| sample_17 | Unplug charger | fail | charger | pass | rescued by exact object label; only the weak VLM returned successfully |

All other samples retained the same strict and normalized outcomes.

## Availability

- Traceable dual-VLM payloads: 17/20.
- Single-VLM API output: 2/20 (`sample_10`, `sample_17`), caused by strong-model connection errors.
- Grounding schema failure: 1/20 (`sample_11`), caused by a returned normalized bbox coordinate above 1000.
- Local quality fallback after VLM grounding: 1/20 (`sample_10`).

## Interpretation

Dual VLM improves normalized IFA by 0.050 on this set, rescuing three prior
errors while introducing two protocol failures. This is positive but modest
evidence for DC1. The result is also sensitive to API reliability and strict
output-schema handling, so it should not be presented as a clean 20/20 dual
ensemble run.
