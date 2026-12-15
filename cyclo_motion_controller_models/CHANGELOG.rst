^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_motion_controller_models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0.6.1 (2026-12-15)
------------------
* None

0.6.0 (2026-12-15)
------------------
* Update collision shapes, camera frames and self-collision exclusions for all six AI Worker followers
* Reuse AI Worker and HX5-D20 meshes from ffw_description
* Contributors: Yeonguk Kim

0.5.8 (2026-12-11)
------------------
* None

0.5.7 (2026-12-07)
------------------
* Restored the SG2 torso and lift geometry and collision pairs from before PR #40
* Contributors: Taehyeong Kim

0.5.6 (2026-11-30)
------------------
* Replaced SG2 torso and lift collision meshes with fitted boxes
* Marked the torso carriage and lift rail as adjacent in both SG2 collision policies
* Contributors: Taehyeong Kim

0.5.5 (2026-11-16)
------------------
* Renamed F1 and F2 calculation models, collision policies, and viewers to W1 and W2
* Updated shared mesh references to the renamed AI Worker paths
* Contributors: Yeonguk Kim

0.5.4 (2026-11-11)
------------------
* None

0.5.3 (2026-11-02)
------------------
* Shortened wrist collision capsules and added dedicated two-finger gripper collision spheres
* Replaced BH5 and SH5 hand collision envelopes with palm and four-finger boxes
* Restored BH5 and SH5 visual meshes and fixed head collision models
* Updated wrist-camera collision geometry and same-arm gripper collision exclusions
* Kept inter-gripper and inter-hand collision exclusions specific to modified SRDF files
* Added BH5, SH5, and left/right HX5-D20 RViz launch files
* Renamed F1 and F2 viewers with the ffw prefix and corrected HX5-D20 left mesh package paths
* Contributors: Yeonguk Kim

0.5.2 (2026-10-27)
------------------
* Updated A1 arm geometry and joint axes for physical DHI joint states
* Aligned both A1 end-effector offsets with the current AI Worker Xacro
* Added A1 and A2 RViz launch files with optional GUI and RViz startup
* Shared renamed RViz configurations across leader and follower viewers
* Contributors: Yeonguk Kim

0.5.1 (2026-10-26)
------------------
* Replaced F1 and F2 arm collision boxes with BG2/SG2-style proxies adjusted for F-series link lengths
* Removed F1 and F2 EEF collision boxes while retaining gripper collision geometry
* Restored fixed head collision models using F1 and F2 mounting transforms
* Updated F1 and F2 calculation-model transforms and added description-based visual meshes
* Added dedicated BG2 SRDF files and updated BG2 and SG2 mesh paths and head transforms
* Added RViz launch files for F1, F2, and BG2 with model visualization dependencies
* Contributors: Yeonguk Kim

0.5.0 (2026-10-19)
------------------
* Added BG2, F1, F2, BH5, and SH5 follower models and associated collision configurations
* Added A1 and A2 calculation models and organized A1, A2, and LG2 models in a dedicated leader directory
* Contributors: Yeonguk Kim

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
* Corrected left and right joint7 position limits in the AI Worker URDF
* Contributors: Yeonguk Kim

0.3.0 (2026-06-18)
------------------
* Modified omx srdf to disable collision between link6 and link7
* Contributors: Yeonguk Kim

0.2.0 (2026-05-04)
------------------
* None

0.1.4 (2026-04-20)
------------------
* None

0.1.3 (2026-04-09)
------------------
* None

0.1.2 (2026-04-06)
------------------
* None

0.1.1 (2026-03-30)
------------------
* None

0.1.0 (2026-03-25)
------------------
* Namespaced package names to avoid conflicts with other packages
* Contributors: Yeonguk Kim

0.0.2 (2026-03-18)
------------------
* None

0.0.1 (2026-03-12)
------------------
* Added robot models for motion controllers
* Contributors: Yeonguk Kim, Hyunwoo Nam
