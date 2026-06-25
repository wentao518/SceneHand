# Robot-Readiness Summary

Evaluated 371 method-sample rows across SceneHand and B1 linear successful trajectories.

- jerk_integral: SceneHand mean 2.3817, B1 linear mean 2.0280.
- max_acceleration_norm: SceneHand mean 0.4679, B1 linear mean 0.5301.
- trajectory_length_m: SceneHand mean 0.5488, B1 linear mean 0.4616.
- reachable_frame_ratio: SceneHand mean 0.9060, B1 linear mean 0.9531.
- grasp_angular_coverage_proxy: SceneHand mean 0.5137, B1 linear mean 0.5024.
- mean_penetration_ratio: SceneHand mean 0.0448, B1 linear mean 0.0266.

Dense mesh interpenetration is not available in current logs; penetration is reported with a support-plane/object-sphere proxy.

## RRT* baseline comparison

RRT* planned successfully for 129 samples and failed for 57 samples under a 30-second per-sample budget.
The comparison is apples-to-apples with the existing robot-readiness proxies: the same jerk, acceleration, path length, reachability, grasp-coverage, and penetration-proxy code is used.

# Three-way robot-readiness comparison

| Metric | SceneHand mean | B1 linear mean | RRT* mean | Best |
|---|---:|---:|---:|---|
| Jerk integral | 2.3817 | 2.0280 | 2.8910 | B1 linear |
| Max acceleration norm | 0.4679 | 0.5301 | 0.6108 | SceneHand |
| Trajectory length | 0.5488 | 0.4616 | 0.4998 | B1 linear |
| Reachability ratio | 0.9060 | 0.9531 | 1.0000 | RRT* |
| Grasp coverage proxy | 0.5137 | 0.5024 | 0.5078 | SceneHand |
| Penetration ratio proxy | 0.0448 | 0.0266 | 0.0167 | RRT* |

Interpretation: RRT* is a motion-planning baseline, not an instruction parser or grasp-reasoning system. If it improves geometric metrics such as length or reachability, that shows SceneHand and B1 are not motion-planning optimal. If it is weaker on grasp coverage, that reflects the absence of task-aware fingertip or grasp semantics in a wrist-only planner.
