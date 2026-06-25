# World-Model Comparison Capability Table

3.1 qualitative API generation was skipped: no local Cosmos / Wan / SVD API configuration was available in the execution environment, and the protocol says to skip after the first unavailable call rather than spend time or quota. This table records the capability-level comparison used in the paper response.

| Property | Cosmos-Predict1 | Wan-2 | SVD | SceneHand |
|---|---:|---:|---:|---:|
| Pixel realism | High | High | High | Medium |
| Structured trajectory output | No | No | No | Yes |
| Explicit 6-DoF wrist trajectory | No | No | No | Yes |
| Source-scene preservation | Low/implicit | Low/implicit | Medium/implicit | High |
| Stage-attributable failures | No | No | No | Yes |
| Training-free at test time | No | No | No | Yes |
| Uses RGB-D geometry | No | No | No | Yes |
| Direct robotics usability | Low | Low | Low | High |
| Validator compatibility | No native support | No native support | No native support | Native Stage-7/8 logs |
| Editable action primitives | No | No | No | Yes |
| Per-sample evidence trace | Limited | Limited | Limited | Full pipeline logs |

Interpretation: video world models are strong pixel generators, but they do not expose structured, validated robot trajectories. SceneHand trades pixel realism for explicit geometry, trajectory structure, failure attribution, and robot-readiness evidence.
