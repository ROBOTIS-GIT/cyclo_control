^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_motion_controller_core
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.5.8 (2026-12-10)
------------------
* Added ``refined_retargeting``, a new ROBOTIS hand retargeting next to the original ``retargeting``
* Copied the index to little finger angles from the human hand relative to an open-hand calibration, instead of optimizing fingertip vectors
* Solved only the thumb with a small per-frame IK that follows the human thumb tip and brings its pad face to face onto the closest finger pads in a pinch
* Chose the pinch partners from the thumb-fingertip distances, so two- and three-finger pinches need no mode switch
* Found the fingertip pad points from the collision meshes and scaled the pinch distances by the human hand length, so other hand revisions and hand sizes need no code change
* Added an optional grasp mode for wrapping an object, in which the robot thumb turns only as far as the human thumb does
* Contributors: Dayeon Woo

0.5.7 (2026-12-07)
------------------
* None

0.5.6 (2026-11-30)
------------------
* None

0.5.5 (2026-11-16)
------------------
* None

0.5.4 (2026-11-11)
------------------
* None

0.5.3 (2026-11-02)
------------------
* None

0.5.2 (2026-10-27)
------------------
* None

0.5.1 (2026-10-26)
------------------
* Synchronized exported CMake package metadata with the package.xml version
* Contributors: Yeonguk Kim

0.5.0 (2026-10-19)
------------------
* None

0.4.1 (2026-09-21)
------------------
* None

0.4.0 (2026-09-17)
------------------
* None

0.3.2 (2026-08-20)
------------------
* None

0.3.1 (2026-08-19)
------------------
* None

0.3.0 (2026-06-18)
------------------
* Added AI Worker bimanual MoveL and MoveJ controller implementations with rigid grasp control support
* Modified pinocchio header includes to match the latest version
* Contributors: Yeonguk Kim

0.2.0 (2026-05-04)
------------------
* Refactored QP solver reinitialization by replacing the local lambda with a helper function.
* Contributors: Yeonguk Kim

0.1.4 (2026-04-20)
------------------
* Update copyright notice for dyros_robot_controller
* Contributors: Yeonguk Kim

0.1.3 (2026-04-09)
------------------
* None

0.1.2 (2026-04-06)
------------------
* None

0.1.1 (2026-03-30)
------------------
* Updated license information
* Contributors: Hyunwoo Nam

0.1.0 (2026-03-25)
------------------
* Namespaced package names to avoid conflicts with other packages
* Contributors: Yeonguk Kim

0.0.2 (2026-03-18)
------------------
* Added a movel_controller for AI Worker
* Renamed the AI Worker joint_space_controller to movej_controller
* Contributors: Yeonguk Kim

0.0.1 (2026-03-12)
------------------
* Added motion controller library for control of articulated robots
* Contributors: Yeonguk Kim, Hyunwoo Nam
