# Cyclo Control

This repository provides control packages for the ROBOTIS Physical AI lineup.

## Repository Structure

```text
├── cyclo_motion_controller/
│   ├── CMakeLists.txt
│   └── package.xml
├── cyclo_motion_controller_core/
│   ├── include/cyclo_motion_controller_core/
│   │   ├── common/
│   │   │   └── ...
│   │   ├── controllers/
│   │   │   └── ...
│   │   ├── kinematics/
│   │   │   └── ...
│   │   └── optimization/
│   │       └── ...
│   ├── src/
│   │   ├── controllers/
│   │   │   └── ...
│   │   ├── kinematics/
│   │   │   └── ...
│   │   ├── retargeting/
│   │   │   └── ...
│   │   └── refined_retargeting/
│   │       └── ...
│   ├── CMakeLists.txt
│   └── package.xml
├── cyclo_motion_controller_ros/
│   ├── config/
│   │   └── ...
│   ├── include/cyclo_motion_controller_ros/
│   │   ├── nodes/
│   │   │   └── ...
│   │   └── utils/
│   │       └── ...
│   ├── launch/
│   │   └── ...
│   ├── src/
│   │   ├── nodes/
│   │   │   └── ...
│   │   └── utils/
│   │       └── ...
│   ├── CMakeLists.txt
│   └── package.xml
├── cyclo_motion_controller_ros_py/
│   ├── resource/
│   │   └── ...
│   ├── scripts/
│   │   └── ...
│   ├── package.xml
│   ├── setup.cfg
│   └── setup.py
├── cyclo_motion_controller_models/
│   ├── launch/
│   │   └── ...
│   ├── models/
│   │   └── ...
│   ├── CMakeLists.txt
│   └── package.xml
├── cyclo_teleoperation/
│   ├── include/cyclo_teleoperation/
│   │   ├── controllers/
│   │   ├── core/
│   │   └── robots/
│   ├── src/
│   ├── CMakeLists.txt
│   └── package.xml
└── osqp_eigen_vendor/
    ├── cmake/
    ├── third_party/
    │   └── osqp-eigen/
    ├── CMakeLists.txt
    ├── THIRD_PARTY_NOTICES.md
    └── package.xml
```

## Directory Description

`cyclo_motion_controller/`

- Meta package containing package related to motion control.

`cyclo_motion_controller_core/`

- Core package containing kinematics solver, controllers, and retargeting utilities.
- `include/cyclo_motion_controller_core/common/`: Shared types and utility functions.
- `include/cyclo_motion_controller_core/optimization/`: QP definitions and solver interfaces.
- `src/controllers/`: Controller implementations for AI Worker and OpenManipulator.
- `src/kinematics/`: Kinematics solver implementation.
- `src/retargeting/` contains the VR arm mapper, dex-retargeting hand utilities and robot wrapper.
- `src/refined_retargeting/`: ROBOTIS hand retargeting with a thumb pinch solver (see [ROBOTIS HX5-D20 Hand Retargeting](#robotis-hx5-d20-hand-retargeting)).

`cyclo_motion_controller_ros/`

- ROS 2 package containing controller nodes, launch files, and runtime configs.
- `config/`: YAML configuration files for AI Worker, OMX, and OMY controllers.
- `launch/`: Launch files for running the controller nodes.
- `src/nodes/`: ROS 2 node executables organized by robot family.
- `src/utils/`: Utility nodes such as interactive markers and reference checking.

`cyclo_motion_controller_ros_py/`

- ROS 2 Python package containing retargeting-related scripts and tests.
- `scripts/`: Python entrypoints.

`cyclo_motion_controller_models/`

- Robot model descriptions and RViz resources package.
- `launch/`: Launch files for visualizing robot models.
- `models/`: URDF/SRDF robot models used by the controller.

`cyclo_teleoperation/`

- Plugin-based runtime for leader teleoperation and model-action control.
- Loads robot and control-mode plugins while sharing follower feedback handling, QP constraints,
  soft hold, and safe mode transitions.
- See [`cyclo_teleoperation/README.md`](cyclo_teleoperation/README.md) for configuration details.

`osqp_eigen_vendor/`

- Vendor package that wraps the upstream `osqp-eigen` source tree for this repository.
- `third_party/osqp-eigen/`: Vendored upstream source.

## Install (from source)

### Prerequisites

- **ROS 2 Jazzy** installed
- **vcs** is used to import workspace dependencies, and **rosdep** is used to install system dependencies
- **numpy<2** is required

### Build in a ROS 2 workspace

Clone the repository and import workspace dependencies:

```bash
cd ~/ros2_ws/src
git clone https://github.com/ROBOTIS-GIT/cyclo_control.git
vcs import . < cyclo_control/cyclo_control_ci.repos
```

Install dependencies via `rosdep`, then build:

```bash
cd ~/ros2_ws
sudo apt update
rosdep install --from-paths src --ignore-src -r -y --rosdistro jazzy
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

## Run

### AI Worker Controllers

Launch AI Worker controllers:

```bash
ros2 launch cyclo_motion_controller_ros ai_worker_controller.launch.py
```

The default follower model is SG2. Select `model:=bg2`, `model:=sh5`, `model:=bh5`, `model:=w1`, or `model:=w2`
for the corresponding follower. For example:

```bash
ros2 launch cyclo_motion_controller_ros ai_worker_controller.launch.py model:=w2 controller_type:=movel
```

BG2 uses its own URDF with the SG2 default/modified SRDF collision policies,
as specified by the packaged BG2 model. W1 and W2 use their own URDF/SRDF files.

Launch arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `model` | `sg2` | Selects the URDF and SRDF for `sg2`, `bg2`, `sh5`, `bh5`, `w1`, or `w2`. |
| `controller_type` | `movel` | Selects the controller mode. Available values are listed below. |
| `config_file` | package default | Controller YAML file. |
| `follower_urdf_path` | package default | Follower robot URDF. |
| `default_srdf_path` | package default | Default follower robot SRDF. |
| `modified_srdf_path` | package default | Follower robot SRDF with gripper-to-gripper collision disabled. |
| `disable_gripper_collisions` | `false` | Uses `modified_srdf_path` instead of `default_srdf_path`. |

`controller_type` values:

| Value | Started nodes |
| --- | --- |
| `movel` | `ai_worker_movel_controller_node` |
| `movej` | `ai_worker_movej_controller_node` |
| `bimanual_movel` | `ai_worker_bimanual_movel_controller_node` |
| `bimanual_movej` | `ai_worker_bimanual_movej_controller_node` |
| `vr` | `vr_controller_node`, `reference_checker_node` |
| `leader` | `leader_controller_node`, `vr_controller_node` |

Interactive marker arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `start_interactive_marker` | `false` | Starts MoveL interactive markers for `movel` and `bimanual_movel`. |
| `base_frame` | `base_link` | Frame used by interactive markers and MoveL goals. |
| `marker_scale` | `0.2` | Interactive marker scale. |
| `right_controlled_link` | `end_effector_r_link` | Follower link tracked by the right marker. |
| `left_controlled_link` | `end_effector_l_link` | Follower link tracked by the left marker. |
| `right_movel_topic` | `/r_goal_move` | MoveL command topic for the right marker. |
| `left_movel_topic` | `/l_goal_move` | MoveL command topic for the left marker. |
| `right_goal_pose_topic` | `/r_goal_pose` | PoseStamped mirror topic for the right marker. |
| `left_goal_pose_topic` | `/l_goal_pose` | PoseStamped mirror topic for the left marker. |

Bimanual MoveL arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `grasp_capture_topic` | `/capture_grasp` | Bool topic used to enable or disable bimanual rigid grasp mode. |
| `virtual_object_movel_topic` | `/virtual_object_goal_move` | MoveL command topic for the bimanual virtual object marker. |
| `virtual_object_pose_topic` | `/virtual_object_goal_pose` | PoseStamped mirror topic for the virtual object marker. |

VR and leader arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `reactivate_topic` | `/reactivate` | Bool topic used to toggle the VR controller. |
| `leader_urdf_path` | package default | Leader robot URDF used by `controller_type:=leader`. |
| `arm` | `true` | Enables arm retargeting in `vr` mode. |
| `arm_retargeter` | `bimanual` | Matches the operator's arm pose at activation, then tracks wrist displacement with optional grasp capture. Select `original` for the previous arm mapper. |
| `use_sim_time` | `false` | Set to `true` for live VR with Gazebo. The bimanual arm mapper checks robot TF and joint feedback against `/clock`. |
| `arm_translation_gain` | `1.0` | Robot metres per metre of shoulder-relative motion in the VR topics. |
| `palm_contact` | `false` | Use the HX5 palm and finger geometry for a guarded approach on SH5 or BH5 with bimanual VR arms. |
| `vr_goal_timeout` | `0.25` | Maximum age and gap in seconds for the bimanual mapper and controller. |
| `grasp_capture_topic` | `/capture_grasp` | Bool topic to capture or release the current two-wrist transform. |
| `hand` | `false` | Enables hand retargeting in `vr` mode. |
| `hand_retargeter` | `original` | Hand retargeting node: `refined` (`hand_retargeting`) or `original` (`retargeting_teleop`). |
| `hand_revision` | `rev2` | Hand model of the refined node, `urdf/hx5_d20_<revision>` of `robotis_hand_description`. The original node uses the included rev2 URDFs with meshes from `robotis_hand_description`. |

#### Bimanual VR manipulation

Rebuild the core, Python and ROS packages together. For an SH5 with a calibrated
[refined hand retargeter](#robotis-hx5-d20-hand-retargeting), launch with

```bash
ros2 launch cyclo_motion_controller_ros ai_worker_controller.launch.py \
  controller_type:=vr model:=sh5 arm_retargeter:=bimanual hand:=true hand_retargeter:=refined
```

For arms alone, omit the two hand arguments. Select the follower model that matches
your robot. The arm mapper leaves finger commands to the selected hand node.
`arm:=false`, leader mode and `arm_retargeter:=original` bypass the new controller behavior.

For live VR with the SH5 Gazebo follower and HX5 rev2 hands, start Gazebo first,
then run the following in a second terminal.

```bash
ros2 launch cyclo_motion_controller_ros ai_worker_controller.launch.py \
  controller_type:=vr model:=sh5 use_sim_time:=true \
  arm_retargeter:=bimanual palm_contact:=true \
  hand:=true hand_retargeter:=original hand_revision:=rev2
```

Leave `use_sim_time` off for hardware. The live VR publisher and VR controller
use synchronized system clocks in both setups. The mapper preserves the incoming
VR timestamps on its goals. Pausing Gazebo can trigger the feedback timeout.
Resume simulation and toggle `/reactivate` off and on to reanchor.

1. **Activate** with your arms close to the follower's current pose, hands apart and
   both elbows tracked. Use the usual VR control that sets `/reactivate` to true.
   The first complete frame places your upper-arm and forearm directions on the
   measured robot shoulders using the follower URDF's neutral link lengths. Wrist
   orientation comes directly from the VR pose in `base_link`. The controller checks
   these goals against the measured wrists before enabling motion. If it reports
   `Startup mismatch`, move closer to the robot's pose. Hold through the startup
   delay until `Controller activated`. Toggle off and on to repeat alignment.
2. **Approach independently.** Each wrist tracks the change in its position relative to
   its own shoulder and the change in its orientation in base axes. The robot lift follows
   TF. Fixed offsets and differences in shoulder width cancel. The gain applies **after**
   any publisher scaling. For example, a publisher scale of 1.1 and
   `arm_translation_gain:=0.90909` give approximately one-to-one travel.
3. **Carry together.** Once both wrists have settled, send `std_msgs/msg/Bool` true on
   `/capture_grasp`. The mapper records the measured wrist pair. It follows the two hands'
   midpoint displacement and fits a common rotation to both wrist orientations and the
   line between the hands. Filtering this common motion preserves the full relative
   transform of the two goals, including when the operator squeezes. Wait for the
   `Grasp captured` log. If either wrist is more than 3 cm or 10 degrees from its last
   goal, capture is declined and independent control continues. Retry after settling.
4. **Release** by sending false on the same topic. Independent motion resumes from the
   last paired goals. The capture signal controls arm coordination only. It does not
   close the fingers, detect contact or regulate grasp force.

The mapper consumes `PoseStamped` samples in `base_link` on `/{r,l}_{shoulder,elbow,wrist}_pose`.
Alignment requires both shoulders, elbows and wrists at one timestamp. After alignment,
only the two shoulders and wrists are required at each timestamp. Missing or straight
elbows suppress the corresponding posture hint. Elbow motion alone cannot move a wrist
goal. The robot needs fresh TF for `arm_{r,l}_link{2,4,7}`.
Invalid frames and large single-frame jumps are rejected.
If valid pairs stop, the controller stops issuing new arm trajectories after the timeout.
Restore tracking and toggle `/reactivate` off and on. A source that re-stamps cached
poses can hide tracking loss from this check.

The controller matches both `/{r,l}_goal_pose` stamps. It uses same-frame
`/{r,l}_subgoal_pose` elbow hints and, during palm approach or capture, `/vr/grasp_pose` (left wrist in
the right wrist frame). The QP gives the relative pose a soft weight alongside
the wrist tasks, joint limits and collision terms. Actual motion can differ from the
goals. Palm approach reuses the same relative pose task as grasp capture.

##### Guarded HX5 palm approach

For SH5 or BH5, add `palm_contact:=true` to the bimanual VR launch above. Use
`model:=sh5` or `model:=bh5` explicitly. The `hand` flag starts a finger retargeter
and does not select the arm collision model. Keep gripper collisions enabled.

The mapper reads the fixed hand mounts from the selected follower URDF and the
articulated hand collision meshes from the installed `robotis_hand_description`
package. Set `hand_revision` to the fitted HX5 revision. Each hand needs a fresh,
stamped `sensor_msgs/JointState` containing all 20 named finger positions on
`joint_states_topic` (default `/joint_states`). The two hands can arrive separately.
Missing or invalid feedback stops new goal pairs. After a tracking timeout,
reactivate with fresh feedback.

Start with hands apart and grasp capture released. Activation records the scaled
VR wrist spacing and the minimum opening from the current HX5 geometry. For
palms facing each other along the wrist line, closing halfway through that range
removes half the initial alignment offset. The same fraction corrects position
and palm tilt around the pair's midpoint. Turning the palms away reduces the
correction. The mapper preserves intentional differences in height and reach.
Both arms can move as soon as the hands start closing. If there is no closing
range at activation, open the hands and reactivate to enable alignment.
Grasp capture still holds the measured wrist relationship until release.

Finger motion updates the separation limit on each frame without changing the
calibrated range. The only palm-specific numeric setting is `palm_clearance` in
[ai_worker_config.yaml](cyclo_motion_controller_ros/config/ai_worker_config.yaml).
It adds a 10 mm target gap between projected hand envelopes by default. If the
mapper cannot verify separation when the palms turn away, it rejects that frame.
Move the hands apart and reactivate if tracking has timed out.

The controller still applies its own wrist, camera and arm collision constraints.
A protruding thumb can keep flat palms apart. The geometric target does not
measure contact, regulate force or guarantee physical clearance during motion.
The selected hand retargeter remains responsible for the fingers.

Run the numerical regressions with NumPy and SciPy from the repository root.

```bash
PYTHONPATH=cyclo_motion_controller_core/src python3 -m unittest cyclo_motion_controller_ros_py/test/test_arm_retargeter.py
```

#### Interactive markers and motion commands

When `controller_type:=movel` and `start_interactive_marker:=true`, `ai_worker_controller.launch.py` starts two configurable interactive markers:

- right marker uses `right_controlled_link` and publishes MoveL commands to `right_movel_topic`
- left marker uses `left_controlled_link` and publishes MoveL commands to `left_movel_topic`

When `controller_type:=bimanual_movel` and `start_interactive_marker:=true`, the launch file starts right and left hand markers while grasp mode is inactive. These markers publish `robotis_interfaces/msg/MoveL` commands to `right_movel_topic` and `left_movel_topic`. The marker commands use `time_from_start: 0`, so the bimanual MoveL controller treats them as direct servo goals, matching the normal MoveL controller behavior.

The bimanual MoveL controller also supports rigid grasp control:

- publish `true` to `grasp_capture_topic` to capture the current relative grasp between both hands
- while grasp mode is active, the right and left hand markers are disabled
- a virtual object marker is enabled and publishes MoveL commands to `virtual_object_movel_topic`
- virtual-object MoveL commands with `time_from_start: 0` act as direct marker goals; positive durations are interpolated inside the controller
- publish `false` to `grasp_capture_topic` to release rigid grasp control and return to independent hand MoveL goals

To disable collision checking only between the two grippers, set `disable_gripper_collisions:=true`. This helps maintain smooth handover-style motions when the grippers come into contact.

Example `movel` commands for normal and bimanual MoveL:

```bash
ros2 topic pub --once /r_goal_move robotis_interfaces/msg/MoveL "{
  pose: {
    header: {frame_id: 'base_link'},
    pose: {
      position: {x: 0.35, y: -0.20, z: 0.85},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  },
  time_from_start: {sec: 2, nanosec: 0}
}"
```

```bash
ros2 topic pub --once /l_goal_move robotis_interfaces/msg/MoveL "{
  pose: {
    header: {frame_id: 'base_link'},
    pose: {
      position: {x: 0.35, y: 0.20, z: 0.85},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  },
  time_from_start: {sec: 2, nanosec: 0}
}"
```

For marker-style direct servo goals, set `time_from_start` to zero:

```bash
ros2 topic pub --once /r_goal_move robotis_interfaces/msg/MoveL "{
  pose: {
    header: {frame_id: 'base_link'},
    pose: {
      position: {x: 0.35, y: -0.20, z: 0.85},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  },
  time_from_start: {sec: 0, nanosec: 0}
}"
```

For bimanual rigid grasp mode, command the virtual object with:

```bash
ros2 topic pub --once /capture_grasp std_msgs/msg/Bool "{data: true}"
```

```bash
ros2 topic pub --once /virtual_object_goal_move robotis_interfaces/msg/MoveL "{
  pose: {
    header: {frame_id: 'base_link'},
    pose: {
      position: {x: 0.35, y: 0.00, z: 0.85},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  },
  time_from_start: {sec: 0, nanosec: 0}
}"
```

`movel` interpolation duration is supplied per command via `time_from_start`. A value of zero is intended for marker-based control and makes the controller track the latest goal directly.

Example `movej` input commands:

```bash
ros2 topic pub --once /leader/joint_trajectory_command_broadcaster_right/raw_joint_trajectory trajectory_msgs/msg/JointTrajectory "{
  joint_names: ['arm_r_joint1', 'arm_r_joint2', 'arm_r_joint3', 'arm_r_joint4', 'arm_r_joint5', 'arm_r_joint6', 'arm_r_joint7', 'gripper_r_joint1'],
  points: [
    {
      positions: [0.3, -0.2, 0.1, 0.0, 0.2, -0.1, 0.0, 0.02],
      time_from_start: {sec: 3, nanosec: 0}
    }
  ]
}"
```

```bash
ros2 topic pub --once /leader/joint_trajectory_command_broadcaster_left/raw_joint_trajectory trajectory_msgs/msg/JointTrajectory "{
  joint_names: ['arm_l_joint1', 'arm_l_joint2', 'arm_l_joint3', 'arm_l_joint4', 'arm_l_joint5', 'arm_l_joint6', 'arm_l_joint7', 'gripper_l_joint1'],
  points: [
    {
      positions: [-0.3, 0.2, -0.1, 0.0, -0.2, 0.1, 0.0, 0.02],
      time_from_start: {sec: 3, nanosec: 0}
    }
  ]
}"
```

`ai_worker_movej_controller` subscribes to the raw trajectory topics and republishes filtered trajectories while preserving gripper values from the input message. `ai_worker_bimanual_movej_controller` uses the same raw trajectory topics, adds bimanual rigid-grasp filtering when enabled through `grasp_capture_topic`, and republishes filtered arm trajectories.

### OMX Controllers

Launch the OMX follower controller:

```bash
ros2 launch cyclo_motion_controller_ros omx_controller.launch.py start_interactive_marker:=true
```

You can switch OMX controllers via `controller_type`:

- default launch runs `omx_movel_controller_node`
- `controller_type:=movej` runs `omx_movej_controller_node`
- `controller_type:=movel` runs `omx_movel_controller_node`

When `controller_type:=movel` and `start_interactive_marker:=true`, `omx_controller.launch.py` starts one configurable interactive marker that publishes to `marker_goal_topic`.

Example `movel` command:

```bash
ros2 topic pub --once /omx_movel_controller/movel robotis_interfaces/msg/MoveL "{
  pose: {
    pose: {
      position: {x: 0.20, y: 0.00, z: 0.18},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  },
  time_from_start: {sec: 3, nanosec: 0}
}"
```

`movel` interpolation duration is supplied per command via `time_from_start`.

Example `movej` command:

```bash
ros2 topic pub --once /omx_movej_controller/movej trajectory_msgs/msg/JointTrajectory "{
  joint_names: ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'gripper_joint_1'],
  points: [
    {
      positions: [0.0, -0.5, 0.8, 0.0, 0.3, 0.02],
      time_from_start: {sec: 3, nanosec: 0}
    }
  ]
}"
```

`omx_movej_controller_node` republishes a patched copy of the input `movej` message, so gripper commands included in the input remain in the published trajectory.

### OMY Controllers

Launch the OMY follower controller:

```bash
ros2 launch cyclo_motion_controller_ros omy_controller.launch.py start_interactive_marker:=true
```

You can switch OMY controllers via `controller_type`:

- default launch runs `omy_movel_controller_node`
- `controller_type:=movej` runs `omy_movej_controller_node`
- `controller_type:=movel` runs `omy_movel_controller_node`

When `controller_type:=movel` and `start_interactive_marker:=true`, `omy_controller.launch.py` starts one configurable interactive marker that publishes to `marker_goal_topic`.

Example `movel` command:

```bash
ros2 topic pub --once /omy_movel_controller/movel robotis_interfaces/msg/MoveL "{
  pose: {
    pose: {
      position: {x: 0.30, y: -0.20, z: 0.5},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  },
  time_from_start: {sec: 3, nanosec: 0}
}"
```

`movel` interpolation duration is supplied per command via `time_from_start`.

Example `movej` command:

```bash
ros2 topic pub --once /omy_movej_controller/movej trajectory_msgs/msg/JointTrajectory "{
  joint_names: ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'rh_r1_joint'],
  points: [
    {
      positions: [0.0, -0.5, 0.8, 0.0, 0.3, 0.0, 1.0],
      time_from_start: {sec: 3, nanosec: 0}
    }
  ]
}"
```

`omy_movej_controller_node` also republishes a patched copy of the input `movej` message, preserving gripper values when the gripper joint is included in the input.

### Model Visualization

You can visualize the robot models used by the controllers with the launch files below.

Examples:

```bash
ros2 launch cyclo_motion_controller_models view_ffw_sg2_follower.launch.py
```

```bash
ros2 launch cyclo_motion_controller_models view_omx_f.launch.py
```

```bash
ros2 launch cyclo_motion_controller_models view_omy_f3m.launch.py
```

## ROBOTIS HX5-D20 Hand Retargeting

In AI Worker VR mode (`controller_type:=vr`), set `hand:=true` and select one hand retargeter for both hands. Each side has its own calibration and tracking state. Both modes interpret the five input tips as fingertip landmarks and use the robot's pad surfaces for pinch contact.

- **`hand_retargeter:=original`** runs [DexPilot](cyclo_motion_controller_core/src/retargeting/optimizer.py) (`retargeting_teleop`). Hold both hands open for the first tracked frame. The optimizer uses each finger's distal length from the URDF to convert angular errors and joint motion into distance costs. It checks pinch thresholds after scaling the input to the robot. During a pinch, it first tracks the full hand, then adjusts only the thumb and the bending joints of the contacting fingers to bring the pads together. Finger spread keeps following the tracked hand throughout the pinch.
- **`hand_retargeter:=refined`** runs [`hand_retargeting`](cyclo_motion_controller_core/src/refined_retargeting/) with the saved calibrations described below. The index through little fingers copy angles relative to the open hand. Thumb IK tracks the wrist-relative landmark at the robot's fingertip frame. The right hand uses mirrored inputs and joint signs with the left-hand model.

The pad point is where the pad normal through the fingertip frame exits the collision mesh. Install `robotis_hand_description` for the meshes. Python callers can instead supply `pad_offsets` as five local XYZ offsets in metres, thumb first. If the meshes are unavailable, DexPilot warns and falls back to its original fingertip-frame projection. A small predicted pad gap alone does not establish grip force or collision-free motion.

Run the offline hand regressions from the repository root with the core Python dependencies installed. The tests generate landmarks from the included hand models and use synthetic pad thicknesses.

```bash
PYTHONPATH="cyclo_motion_controller_core/src:${PYTHONPATH}" python3 -m unittest discover -s cyclo_motion_controller_ros_py/test -p test_hand_retargeting.py
```

**Input**: `(21, 3)` points in metres in MediaPipe order (wrist, then 4 points per finger, thumb first), wrist at the origin, +x out of the palm and +z toward the fingers.
**Output**: `joint1..20` in radians.

### 1. Calibrate the refined retargeter

Finger angles are measured from an open hand, so calibrate each hand once before teleoperation. With hand tracking streaming (VR: `/reactivate` `true`), run this and hold the hands open and flat when asked:

```bash
ros2 run cyclo_motion_controller_ros_py hand_calibration --ros-args -p "sides:=['left', 'right']" -p operator:=user1
```

Each run saves `hand_<side>_<UTC time>[_<operator>].json` in `cyclo_motion_controller_core/src/refined_retargeting/calibrated/` (git-ignored, created when missing; rebuild `cyclo_motion_controller_core` once so the nodes find it). Frames where the hand is not tracked are dropped; if too few are tracked, nothing is saved.

| Parameter | Default | Description |
| --- | --- | --- |
| `sides` | `['left', 'right']` | Hands to calibrate. |
| `operator` | `''` | Name added to the file names (letters, digits, `_`, `-`). |
| `wait`, `duration` | `3`, `2` | Countdown and recording time [s]. |
| `calibration_dir` | `''` | Folder to use instead of `calibrated/`. |
| `bag` | `''` | Take the most open frame of this ros2 bag instead. |

### 2. Retarget

```bash
ros2 run cyclo_motion_controller_ros_py hand_retargeting --ros-args -p operator:=user1
ros2 run cyclo_motion_controller_ros_py hand_retargeting --ros-args -p calibrate:=true -p wait_reactivate:=false  # data glove
```

At start the node loads the latest calibration of each hand, of `operator` when given. If there is none, it exits with an error. It subscribes to `/<side>_hand/hand_joint_pos` (`robotis_interfaces/HandJoints`) and publishes `JointTrajectory` on `/leader/joint_trajectory_command_broadcaster_<side>_hand/joint_trajectory` once per new frame, only while `/reactivate` is `true` (`wait_reactivate:=false` ignores `/reactivate`, for data gloves).

| Parameter | Default | Description |
| --- | --- | --- |
| `sides` | `['left', 'right']` | Hands to retarget. |
| `operator` | `''` | Use the latest calibration of this operator. |
| `calibration` | `''` | Use the calibration of this time (`YYYYMMDD-HHMMSSZ`) or this file. |
| `calibration_dir` | `''` | Folder to use instead of `calibrated/`. |
| `wait_reactivate` | `true` | Publish only after `true` on `/reactivate`. |
| `calibrate` | `false` | Calibrate first, as `hand_calibration` does, then retarget with it. |
| `hand_revision` | `rev2` | Uses the left xacro of `urdf/hx5_d20_<revision>` of `robotis_hand_description`. |
| `description` | `''` | Left-hand xacro or URDF to use instead of `hand_revision`. |
| `rate` | `30` | Retargeting rate [Hz], live and offline; saved as `fps` in the offline output. |
| `pinch_near`, `pinch_far` | `0.118`, `0.295` | Human thumb-to-fingertip distance where the pinch term is fully on / starts, in human hand lengths (wrist to middle fingertip along the bones; 0.118 is 20 mm on a 170 mm hand). |
| `press_mm` | `15` | Pad overlap targeted at a full pinch, at most. |
| `thumb_smoothing` | `0.7` | Share of the new thumb solution taken each frame (1 = no smoothing). |
| `finger_gain` | `[1, 1, 1]` | Gain on the copied mcp, pip and dip flexion. |
| `grasp_gate` | `false` | Grasp mode: when the middle to little fingers curl, blend from pad pinching to a power grasp. |
| `grasp_gate_on_deg`, `grasp_gate_full_deg` | `60`, `85` | Mean summed flexion of the middle, ring and little finger where grasp mode starts / is full. |
| `grasp_bias_deg` | `8` | Extra flexion of every finger joint at full grasp. |
| `bag`, `out` | `''`, `qref.npz` | Offline: retarget this ros2 bag instead of the live topic and save `q` to `out`. |

Every tuning value, including the cost weights, is a field of `PinchConfig` and can be set from Python:

```python
from refined_retargeting.retargeter import HandRetargeter, PinchConfig

r = HandRetargeter(description, 'right', pinch=PinchConfig(pinch_far=0.3))
r.calibrate(open_hand_points)
q = [r.retarget(points) for points in frames]
```

The same node retargets a recorded ros2 bag offline when `bag` is set: it samples `/<side>_hand/hand_joint_pos` of the one given side at `rate` Hz, writes `q` `(T, 20)` to `out` and exits. Calibrate on the bag first. The HX5 tennis-ball reference uses grasp mode (`-p grasp_gate:=true`).

```bash
ros2 bag record -o my_recording /right_hand/hand_joint_pos
ros2 run cyclo_motion_controller_ros_py hand_calibration --ros-args -p "sides:=['right']" \
  -p bag:=my_recording -p operator:=my_recording
ros2 run cyclo_motion_controller_ros_py hand_retargeting --ros-args -p "sides:=['right']" \
  -p bag:=my_recording -p operator:=my_recording -p out:=my_qref.npz -p grasp_gate:=true
```

## Acknowledgements

This repository builds on several excellent open-source projects. The core motion controller implementations are derived from and informed by [`dyros_robot_controller`](https://github.com/JunHeonYoon/dyros_robot_controller), a project researched at Seoul National University. The retargeting modules in this repository are derived from and informed by [`dex-retargeting`](https://github.com/dexsuite/dex-retargeting). The robot kinematics used throughout the controller stack are based on [`pinocchio`](https://github.com/stack-of-tasks/pinocchio), and the optimization layer uses [`osqp-eigen`](https://github.com/robotology/osqp-eigen) for the Eigen-based OSQP solver interface. The pinch contact term of the ROBOTIS hand retargeting is adapted from [`AnyDexRetarget`](https://github.com/qqsq12321/AnyDexRetarget).
