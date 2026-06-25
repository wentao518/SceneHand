# Main run cache correction

A post-hoc audit of the HO-3D-180 main run found that the old `100/180` result was caused by an incomplete local-grounding cache, not by a SceneHand algorithm failure. Specifically, samples `sample_091` through `sample_160` did not have usable local GroundingDINO cache entries, causing 69 F1 grounding failures before downstream stages could run.

The corrected paired run uses a complete 180/180 valid grounding cache and reports `165/180` for the SceneHand all-settings variant on HO-3D-180. This is the real number to report for the audited experiment.

This was discovered during post-hoc evidence auditing. The paper should report only the corrected numbers and should not use the stale `100/180` main-run result.
