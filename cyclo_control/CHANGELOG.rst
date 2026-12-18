^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_control
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.6.1 (2026-12-15)
------------------
* Added ``refined_retargeting`` with open-hand calibration, finger-angle tracking, and thumb IK
* Improved thumb pinches with the ring and little fingers in ``refined_retargeting``
* Added ``hand_retargeter`` and ``hand_revision`` launch arguments (defaults: ``original`` and ``rev2``)
* Added configurable hand revision and retargeting rate
* Contributors: Dayeon Woo

0.6.0 (2026-12-15)
------------------
* Improve per-arm transitions between teleoperation, presets and INIT poses
* Update AI Worker collision models and reuse meshes from ffw_description
* Contributors: Yeonguk Kim

0.5.8 (2026-12-11)
------------------
* Published the control source and active arms together on ``/control/status``
* Contributors: Taehun Lim

0.5.7 (2026-12-07)
------------------
* Restored the teleoperation slow start, pose transitions and SG2 collision model used before PR #40
* Contributors: Taehyeong Kim

0.5.6 (2026-11-30)
------------------
* Added per-arm transitions between teleoperation, presets and initial poses with velocity-continuous handoffs
* Updated SG2 torso and lift collision geometry
* Contributors: Taehyeong Kim

0.5.5 (2026-11-16)
------------------
* Renamed F1 and F2 calculation models and controller selections to W1 and W2
* Contributors: Yeonguk Kim

0.5.4 (2026-11-11)
------------------
* Stop teleoperation and return to external control when the leader disconnects
* Hold current arm and gripper positions if fresh feedback is available
* Update active-arm status during external EEF control
* Contributors: Yeonguk Kim

0.5.3 (2026-11-02)
------------------
* Refined AI Worker gripper, hand, wrist-camera, and head collision models and SRDF policies
* Restored BH5 and SH5 visuals and added BH5, SH5, and HX5-D20 model viewers
* Standardized F1 and F2 viewer names and corrected HX5-D20 mesh paths
* Contributors: Yeonguk Kim

0.5.2 (2026-10-27)
------------------
* Corrected A1 leader kinematics and synchronized end-effector positions with AI Worker
* Added A1 and A2 model viewers and shared RViz configurations
* Added Cartesian translation scaling while preserving existing leader-reference callers
* Contributors: Yeonguk Kim

0.5.1 (2026-10-26)
------------------
* Enabled BG2, F1, and F2 model selection in the AI Worker controller launch
* Refined F1 and F2 collision geometry and restored fixed head collision models
* Updated follower calculation models and added F1, F2, and BG2 RViz launch files
* Added dedicated BG2 collision-policy files and declared model visualization dependencies
* Contributors: Yeonguk Kim

0.5.0 (2026-10-19)
------------------
* Unified teleoperation and external action control with shared controller plugins and source handoff
* Added reusable leader-reference calculation, fixed-duration slow start, and lift-aware Cartesian control
* Added AI Worker follower models and separated leader models from follower models
* Contributors: Yeonguk Kim

0.4.1 (2026-09-21)
------------------
* Hardened teleoperation input and follower-feedback recovery handling
* Preserved safe slow-start and pose-sequence behavior across follower restarts
* Contributors: Yeonguk Kim

0.4.0 (2026-09-17)
------------------
* Added a plugin-based teleoperation runtime with configurable controller modes and robot-specific interfaces
* Added timed arm and gripper trajectory handling, pose-sequence transitions, and safe control-group release behavior
* Contributors: Yeonguk Kim

0.3.2 (2026-08-20)
------------------
* Unified arm and gripper trajectory commands across AI Worker motion controllers
* Fixed MoveJ time_from_start handling for single commands and leader streaming
* Contributors: Yeonguk Kim

0.3.1 (2026-08-19)
------------------
* Corrected left and right joint7 position limits in the AI Worker URDF
* Contributors: Yeonguk Kim

0.3.0 (2026-06-18)
------------------
* Added bimanual MoveL and MoveJ controllers for AI Worker, including rigid grasp control support
* Modified omx srdf to disable collision between link6 and link7
* Modified pinocchio header includes to match the latest version
* Contributors: Yeonguk Kim

0.2.0 (2026-05-04)
------------------
* Added arm retargeting feature for AI Worker vr controller
* Modified AI Worker, OMY, OMX movej controller to work with leader device
* Refactored QP solver reinitialization
* Contributors: Yeonguk Kim

0.1.4 (2026-04-20)
------------------
* Update acknowledgements to include dyros_robot_controller
* Contributors: Yeonguk Kim

0.1.3 (2026-04-09)
------------------
* Updated the `ai_worker_controller` launch file to run the hand retargeting node alongside the motion controller
* Updated the reference checker node topic QoS to best effort
* Contributors: Yeonguk Kim

0.1.2 (2026-04-06)
------------------
* Removed gripper joint from the trajectory messages
* Renamed meta package to cyclo_control
* Changed reactivate service to topic
* Contributors: Yeonguk Kim

0.1.1 (2026-03-30)
------------------
* Added acknowledgements for the dependencies used in the project
* Contributors: Hyunwoo Nam

0.1.0 (2026-03-25)
------------------
* Refactored package names and added a vendor package for dependency management
* Contributors: Yeonguk Kim

0.0.2 (2026-03-18)
------------------
* Added movel_controller and movel_controller_node for AI Worker
* Renamed the AI Worker joint_space_controller and joint_space_controller_node to movej_controller and movej_controller_node
* Contributors: Yeonguk Kim

0.0.1 (2026-03-12)
------------------
* Added motion controller library for control of articulated robots
* Added robot models for motion controllers
* Added ros wrapper for motion controller library
* Added retargeting teleoperation controller for HX5-D20
* Contributors: Yeonguk Kim, Hyunwoo Nam
