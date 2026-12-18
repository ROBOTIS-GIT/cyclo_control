^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_teleoperation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.6.1 (2026-12-15)
------------------
* None

0.6.0 (2026-12-15)
------------------
* Allow each arm to interrupt or resume preset, INIT and MoveJ motions independently
* Limit the effect of prior velocity during motion changes and start ordinary MoveJ interpolation from rest
* Queue consecutive READY requests and update preset selections only for targeted arms
* Contributors: Yeonguk Kim

0.5.8 (2026-12-11)
------------------
* Updated ``/control/status`` whenever the control source changes and kept the 10 Hz ``/source`` heartbeat
* Reported ``active_arms`` as ``none`` during startup and source handoffs
* Reported the cause of a failed handoff on ``/control/status`` and returned immediate failures to callers of ``/set_source`` and ``/toggle_source``
* Contributors: Taehun Lim

0.5.7 (2026-12-07)
------------------
* Restored linear slow start and the previous per-arm pose transition rules to prevent collision-avoidance velocity from seeding a new trajectory
* Contributors: Taehyeong Kim

0.5.6 (2026-11-30)
------------------
* Allowed per-arm pause, resume, preset and initial-pose requests to interrupt ongoing motion
* Carried the current commanded joint position and velocity into pose and teleoperation transitions
* Added regression tests for direction reversals, repeated interruptions and resuming from a hold
* Contributors: Taehyeong Kim

0.5.5 (2026-11-16)
------------------
* Updated teleoperation examples and configuration paths to use W1 and W2
* Contributors: Yeonguk Kim

0.5.4 (2026-11-11)
------------------
* Require a connected leader to start teleoperation
* Stop all teleoperation moves and return to external control on leader disconnect
* Hold current arm and gripper positions if fresh feedback is available
* Require a new teleoperation request after leader reconnection
* Update active-arm status during external EEF control
* Contributors: Yeonguk Kim

0.5.3 (2026-11-02)
------------------
* None

0.5.2 (2026-10-27)
------------------
* Added an anchored Cartesian translation-gain overload while preserving orientation
* Preserved the existing four-argument leader-reference API with unit gain
* Rejected non-finite and non-positive translation gains
* Documented per-arm scaling and follower-reference-model behavior
* Contributors: Yeonguk Kim

0.5.1 (2026-10-26)
------------------
* None

0.5.0 (2026-10-19)
------------------
* Unified teleoperation and external action control with source switching and direct absolute-joint command compatibility
* Added shared absolute EEF pose control, measured EEF states, and gripper-only action inputs
* Exported a reusable leader-reference library and moved relative pose reference generation to the leader
* Centralized fixed-duration slow start and configurable joint-position and self-collision constraints
* Separated source, mode, feedback, and input management while preserving pose sequences and feedback recovery
* Added lift-aware Cartesian frames for relative teleoperation and absolute external commands
* Contributors: Yeonguk Kim

0.4.1 (2026-09-21)
------------------
* Hardened leader and follower input validation and latest-sample handling
* Preserved slow-start and pose-sequence safety across follower feedback recovery
* Disabled joint-position constraints for MoveJ teleoperation
* Contributors: Yeonguk Kim

0.4.0 (2026-09-17)
------------------
* Initial release of the cyclo_teleoperation package
* Contributors: Yeonguk Kim
