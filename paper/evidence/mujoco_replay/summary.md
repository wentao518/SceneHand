# MuJoCo Replay Feasibility

This evidence runs a simple MuJoCo Cartesian wrist plus parallel-gripper scene.
SceneHand and B1 wrist trajectories are retargeted into a canonical tabletop workspace and replayed as robot-control waypoints.

## Principle

SceneHand outputs a 24-frame wrist trajectory in camera/world coordinates. The MuJoCo check does not treat this as a full arm planner. Instead, it retargets the generated wrist path into a canonical tabletop workspace and feeds it as Cartesian end-effector waypoints to a simple gripper controller. A real 6-DoF or 7-DoF arm would add an IK or motion-planning layer underneath these end-effector waypoints.

## Scope

- Supports: generated trajectories can drive a simple robot controller to reach, close, and lift an object in simulation.
- Does not claim: full Franka deployment, learned control, real robot transfer, or general grasp planning.

## Results

### Condition summary

| Condition | Success | Grasp latch | Mean max lift (m) | Mean closest distance (m) |
|---|---:|---:|---:|---:|
| B1 linear (latch) | 184/184 | 184/184 | 0.153 | 0.137 |
| B1 linear (no-latch) | 44/184 | 0/184 | 0.043 | 0.133 |
| SceneHand core (latch) | 187/187 | 187/187 | 0.169 | 0.121 |
| SceneHand core (no-latch) | 52/187 | 0/187 | 0.050 | 0.118 |

## Paper-safe wording

A lightweight MuJoCo replay study further checks whether the generated trajectories are usable as robot-control waypoints. After canonical retargeting to a tabletop Cartesian gripper, both SceneHand and B1 trajectories can be replayed by a simple controller when a contact/proximity-gated low-level grasp latch is enabled. The no-latch condition reports the harder direct position-tracking setting and should be interpreted as a controller stress test rather than an end-to-end manipulation benchmark.
