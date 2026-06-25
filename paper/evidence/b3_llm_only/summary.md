# B3 LLM-only Summary

- Samples attempted: 20/20
- Valid trajectory schema: 0/20 = 0.000
- Rendered samples: 0/20
- Strict IFA: 0/20 = 0.000
- Normalized IFA: 0/20 = 0.000
- Failure distribution: F7=20
- Mean inference time: 157.493 s/sample
- API retries: 0

Every single strong-model request ended in `APIConnectionError` after roughly
the client timeout window. Per protocol, the baseline did not retry or replace
the model, and no trajectory or render was fabricated.

## Caveat

This run measures end-to-end deployment viability under the configured
DashScope endpoint, not the intrinsic trajectory quality of an LLM that
successfully returns the requested schema. The observed failures are transport
completion failures before schema validation.
