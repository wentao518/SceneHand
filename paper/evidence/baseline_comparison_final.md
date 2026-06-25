# Final Baseline Comparison

| Method | Trainable | Custom-20 Success | HO-3D Success | Failure attribution | Source-scene preserved | Robotics-ready output |
|---|---|---:|---:|---|---|---|
| Cosmos-Predict1 | Yes (millions $) | N/A (no instruction) | N/A | No | No | No |
| Wan-2 | Yes (millions $) | N/A | N/A | No | No | No |
| SVD | Yes | N/A | N/A | No | No | No |
| DiffH2O | Yes (pretrained) | N/A | N/A | No | No | Partial |
| Direct LLM-Traj | Yes (massive) | no valid preflight completions | no valid preflight completions | No | No | Partial |
| B1 baseline (ours) | No | 17/20 | 167/180 | Yes | Yes | Yes |
| **SceneHand (ours)** | **No** | **20/20** | **165/180** | **Yes** | **Yes** | **Yes** |

Notes:

- N/A means that the method is not designed for this specific source-scene + instruction-grounded animation task.
- These N/A entries should not be described as direct losses. The fair claim is that these methods address different problem formulations, while SceneHand explicitly targets structured source-scene manipulation with auditable intermediate states.
- Direct LLM-Traj is marked as no valid preflight completions because the LLM-direct trajectory baseline did not complete schema validation; it is not a valid performance estimate.
