# RRT* External Baseline Summary

This is a quantitative external baseline for the wrist-planning subtask. It uses a real RRT* planner with rewiring in 3D wrist-position space. It is not a full source-scene hand-object animation system.

| Dataset | Planning success | Rate | Main failure modes |
|---|---:|---:|---|
| Custom-20 | 8/20 | 40.0% | invalid_goal: 8, invalid_start: 4 |
| HO-3D-180 | 121/166 | 72.9% | invalid_goal: 29, invalid_start: 10, no_path_found: 6 |

Overall: `129/186` (69.4%).

Interpretation: RRT* gives a real non-learning planning baseline. It performs well on workspace-valid paths but lacks grounding, hand reconstruction, grasp semantics, source-scene rendering, and the end-to-end failure taxonomy.
