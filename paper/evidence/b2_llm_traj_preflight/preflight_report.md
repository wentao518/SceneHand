# B2 LLM-Traj preflight report

Endpoint `https://ai.zxcoding.top/v1` is reachable, but AxonHub currently returns `model_not_found` for the requested `gpt-4o` model. Per the preflight rule, the full 200-sample run was not started.

| sample_id | status | wall time (s) | failure |
|---|---:|---:|---|
| sample_01 | failed | 12.91 | model_not_found: no available channel for gpt-4o |
| sample_05 | failed | 9.62 | model_not_found: no available channel for gpt-4o |
| sample_10 | failed | 9.82 | model_not_found: no available channel for gpt-4o |
| sample_13 | failed | 10.86 | model_not_found: no available channel for gpt-4o |
| sample_17 | failed | 11.40 | model_not_found: no available channel for gpt-4o |

Success rate: `0/5`.
Failure distribution: `{'F7': 5}`.
Estimated API cost from reported usage: `$0.0000` (usage returned zero tokens because requests failed before completion).

The endpoint did not expose a stable public `gpt-4o` channel for this preflight. Other endpoint-specific model identifiers are intentionally omitted from the paper evidence because they are not stable public baseline names.
