#!/usr/bin/env python3
#
# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Yeonguk Kim


"""Launch the AI worker motion controller stack."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _check_palm_contact(context):
    """Reject incompatible palm configurations before starting any controllers."""
    args = context.launch_configurations
    if (args['controller_type'] != 'vr' or args['arm'] != 'true'
            or args['arm_retargeter'] != 'bimanual' or args['model'] not in ('sh5', 'bh5')
            or args['disable_gripper_collisions'] != 'false'):
        raise ValueError(
            'palm_contact requires bimanual VR arms, model:=sh5 or model:=bh5 '
            'and enabled gripper collisions')


def generate_launch_description():
    """Create the launch description for AI worker controllers."""
    model = LaunchConfiguration('model')
    model_prefix = PythonExpression([
        "'' if '", model, "' in ('w1', 'w2') else 'ffw_'",
    ])
    declared_arguments = [
        DeclareLaunchArgument(
            'model',
            default_value='sg2',
            choices=['sg2', 'bg2', 'sh5', 'bh5', 'w1', 'w2'],
            description='Follower model used for the default URDF and SRDF paths.',
        ),
        DeclareLaunchArgument(
            'start_interactive_marker',
            default_value='false',
            description='Start interactive markers for MoveL goals.',
        ),
        DeclareLaunchArgument(
            'base_frame',
            default_value='base_link',
            description='Frame for interactive markers and MoveL goals.',
        ),
        DeclareLaunchArgument(
            'reactivate_topic',
            default_value='/reactivate',
            description='Bool topic used to toggle the VR controller.',
        ),
        DeclareLaunchArgument(
            'marker_scale',
            default_value='0.2',
            description='Interactive marker scale.',
        ),
        DeclareLaunchArgument(
            'right_controlled_link',
            default_value='end_effector_r_link',
            description='Controlled link for the right interactive marker.',
        ),
        DeclareLaunchArgument(
            'left_controlled_link',
            default_value='end_effector_l_link',
            description='Controlled link for the left interactive marker.',
        ),
        DeclareLaunchArgument(
            'right_movel_topic',
            default_value='/r_goal_move',
            description='MoveL topic for the right interactive marker.',
        ),
        DeclareLaunchArgument(
            'left_movel_topic',
            default_value='/l_goal_move',
            description='MoveL topic for the left interactive marker.',
        ),
        DeclareLaunchArgument(
            'right_goal_pose_topic',
            default_value='/r_goal_pose',
            description='PoseStamped topic for right goal.',
        ),
        DeclareLaunchArgument(
            'left_goal_pose_topic',
            default_value='/l_goal_pose',
            description='PoseStamped topic for left goal.',
        ),
        DeclareLaunchArgument(
            'virtual_object_pose_topic',
            default_value='/virtual_object_goal_pose',
            description='PoseStamped topic for virtual object goal.',
        ),
        DeclareLaunchArgument(
            'virtual_object_movel_topic',
            default_value='/virtual_object_goal_move',
            description='MoveL topic for virtual object interactive marker.',
        ),
        DeclareLaunchArgument(
            'grasp_capture_topic',
            default_value='/capture_grasp',
            description='Bool topic to toggle grasp capture mode.',
        ),
        DeclareLaunchArgument(
            'follower_urdf_path',
            default_value=PathJoinSubstitution(
                [
                    FindPackageShare('cyclo_motion_controller_models'),
                    'models',
                    'ai_worker',
                    [model_prefix, model, '_follower.urdf'],
                ]
            ),
            description='Path to robot URDF file.',
        ),
        DeclareLaunchArgument(
            'default_srdf_path',
            default_value=PathJoinSubstitution(
                [
                    FindPackageShare('cyclo_motion_controller_models'),
                    'models',
                    'ai_worker',
                    [model_prefix, model, '_follower_default.srdf'],
                ]
            ),
            description='Path to robot SRDF file.',
        ),
        DeclareLaunchArgument(
            'modified_srdf_path',
            default_value=PathJoinSubstitution(
                [
                    FindPackageShare('cyclo_motion_controller_models'),
                    'models',
                    'ai_worker',
                    [model_prefix, model, '_follower_modified.srdf'],
                ]
            ),
            description='Path to robot SRDF file with hand collision disabled.',
        ),
        DeclareLaunchArgument(
            'disable_gripper_collisions',
            default_value='false',
            description='Disable collision checking between arm_l_link7 and arm_r_link7.',
        ),
        DeclareLaunchArgument(
            'leader_urdf_path',
            default_value=PathJoinSubstitution(
                [
                    FindPackageShare('cyclo_motion_controller_models'),
                    'models',
                    'ai_worker',
                    'leader',
                    'ffw_lg2_leader.urdf',
                ]
            ),
            description='Path to robot URDF file.',
        ),
        DeclareLaunchArgument(
            'config_file',
            default_value=PathJoinSubstitution(
                [
                    FindPackageShare('cyclo_motion_controller_ros'),
                    'config',
                    'ai_worker_config.yaml',
                ]
            ),
            description='Path to controller config file.',
        ),
        DeclareLaunchArgument(
            'controller_type',
            default_value='movel',
            description=(
                'Controller type (movel, movej, bimanual_movel, '
                'bimanual_movej, leader, vr). Default: movel.'
            ),
        ),
        DeclareLaunchArgument(
            'arm',
            default_value='true',
            description='Whether to run arm retargeting node. Default: true.',
        ),
        DeclareLaunchArgument(
            'arm_retargeter',
            default_value='bimanual',
            choices=['bimanual', 'original'],
            description='VR wrist displacement mapping or original arm direction mapping.',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            choices=['true', 'false'],
            description='Use /clock for bimanual robot TF and joint feedback in Gazebo. '
                        'Live VR poses and goals keep their system timestamps.',
        ),
        DeclareLaunchArgument(
            'palm_contact',
            default_value='false',
            choices=['true', 'false'],
            description='Use HX5 palm geometry and live finger states during paired approach.',
        ),
        DeclareLaunchArgument(
            'arm_translation_gain',
            default_value='1.0',
            description='Metres of robot travel per metre of VR wrist displacement.',
        ),
        DeclareLaunchArgument(
            'vr_goal_timeout',
            default_value='0.25',
            description='Maximum age and silence in seconds for bimanual VR wrist goals.',
        ),
        DeclareLaunchArgument(
            'hand',
            default_value='false',
            description='Whether to run hand retargeting node. Default: false.',
        ),
        DeclareLaunchArgument(
            'hand_retargeter',
            default_value='original',
            choices=['refined', 'original'],
            description='Hand retargeting node: refined (hand_retargeting) or original '
                        '(retargeting_teleop). Default: original.',
        ),
        DeclareLaunchArgument(
            'hand_revision',
            default_value='rev2',
            description='ROBOTIS hand revision for the refined hand retargeting model '
                        '(urdf/hx5_d20_<revision>). Default: rev2.',
        ),
    ]

    start_interactive_marker = LaunchConfiguration('start_interactive_marker')
    follower_urdf_path = LaunchConfiguration('follower_urdf_path')
    default_srdf_path = LaunchConfiguration('default_srdf_path')
    modified_srdf_path = LaunchConfiguration('modified_srdf_path')
    disable_gripper_collisions = LaunchConfiguration('disable_gripper_collisions')
    leader_urdf_path = LaunchConfiguration('leader_urdf_path')
    base_frame = LaunchConfiguration('base_frame')
    reactivate_topic = LaunchConfiguration('reactivate_topic')
    marker_scale = LaunchConfiguration('marker_scale')
    right_controlled_link = LaunchConfiguration('right_controlled_link')
    left_controlled_link = LaunchConfiguration('left_controlled_link')
    right_movel_topic = LaunchConfiguration('right_movel_topic')
    left_movel_topic = LaunchConfiguration('left_movel_topic')
    right_goal_pose_topic = LaunchConfiguration('right_goal_pose_topic')
    left_goal_pose_topic = LaunchConfiguration('left_goal_pose_topic')
    virtual_object_pose_topic = LaunchConfiguration('virtual_object_pose_topic')
    virtual_object_movel_topic = LaunchConfiguration('virtual_object_movel_topic')
    grasp_capture_topic = LaunchConfiguration('grasp_capture_topic')
    config_file = LaunchConfiguration('config_file')
    controller_type = LaunchConfiguration('controller_type')
    arm = LaunchConfiguration('arm')
    arm_retargeter = LaunchConfiguration('arm_retargeter')
    bimanual_vr = PythonExpression([
        "'", controller_type, "' == 'vr' and '", arm, "' == 'true' and '",
        arm_retargeter, "' == 'bimanual'",
    ])
    vr_goal_timeout = ParameterValue(LaunchConfiguration('vr_goal_timeout'), value_type=float)
    hand = LaunchConfiguration('hand')
    hand_retargeter = LaunchConfiguration('hand_retargeter')
    hand_revision = LaunchConfiguration('hand_revision')
    follower_srdf_path = PythonExpression(
        [
            "'",
            modified_srdf_path,
            "' if '",
            disable_gripper_collisions,
            "' == 'true' else '",
            default_srdf_path,
            "'",
        ]
    )
    ai_worker_movel_controller_node = Node(
        package='cyclo_motion_controller_ros',
        executable='ai_worker_movel_controller_node',
        parameters=[
            config_file,
            {
                'urdf_path': follower_urdf_path,
                'srdf_path': follower_srdf_path,
                'virtual_object_pose_topic': virtual_object_pose_topic,
                'grasp_capture_topic': grasp_capture_topic,
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'movel'"])
        ),
    )

    ai_worker_movej_controller_node = Node(
        package='cyclo_motion_controller_ros',
        executable='ai_worker_movej_controller_node',
        parameters=[
            config_file,
            {
                'urdf_path': follower_urdf_path,
                'srdf_path': follower_srdf_path,
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'movej'"])
        ),
    )

    ai_worker_bimanual_movel_controller_node = Node(
        package='cyclo_motion_controller_ros',
        executable='ai_worker_bimanual_movel_controller_node',
        parameters=[
            config_file,
            {
                'urdf_path': follower_urdf_path,
                'srdf_path': follower_srdf_path,
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'bimanual_movel'"])
        ),
    )

    ai_worker_bimanual_movej_controller_node = Node(
        package='cyclo_motion_controller_ros',
        executable='ai_worker_bimanual_movej_controller_node',
        parameters=[
            config_file,
            {
                'urdf_path': follower_urdf_path,
                'srdf_path': follower_srdf_path,
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'bimanual_movej'"])
        ),
    )

    vr_controller_node = Node(
        package='cyclo_motion_controller_ros',
        executable='vr_controller_node',
        parameters=[
            config_file,
            {
                'urdf_path': follower_urdf_path,
                'srdf_path': follower_srdf_path,
                'reactivate_topic': reactivate_topic,
                'base_frame': base_frame,
                'bimanual_retargeting': ParameterValue(bimanual_vr, value_type=bool),
                'vr_goal_timeout': vr_goal_timeout,
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                ["'", controller_type, "' == 'vr' or '", controller_type, "' == 'leader'"]
            )
        ),
    )

    leader_controller_node = Node(
        package='cyclo_motion_controller_ros',
        executable='leader_controller_node',
        parameters=[
            config_file,
            {
                'urdf_path': leader_urdf_path,
                'reactivate_topic': reactivate_topic,
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'leader'"])
        ),
    )

    reference_checker_node = Node(
        package='cyclo_motion_controller_ros',
        executable='reference_checker_node',
        parameters=[config_file],
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'vr'"])
        ),
    )

    right_interactive_marker = Node(
        package='cyclo_motion_controller_ros',
        executable='interactive_marker_node',
        name='right_interactive_marker_node',
        parameters=[
            {
                'base_frame': base_frame,
                'controlled_link': right_controlled_link,
                'goal_topic': right_movel_topic,
                'pose_goal_topic': right_goal_pose_topic,
                'server_name': 'right_goal_marker_server',
                'marker_name': 'right_goal_marker',
                'marker_description': 'Right gripper goal',
                'marker_scale': marker_scale,
                'marker_color_r': 1.0,
                'marker_color_g': 0.2,
                'marker_color_b': 0.2,
            }
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'movel' and '",
                    start_interactive_marker,
                    "' == 'true'",
                ]
            )
        ),
    )

    left_interactive_marker = Node(
        package='cyclo_motion_controller_ros',
        executable='interactive_marker_node',
        name='left_interactive_marker_node',
        parameters=[
            {
                'base_frame': base_frame,
                'controlled_link': left_controlled_link,
                'goal_topic': left_movel_topic,
                'pose_goal_topic': left_goal_pose_topic,
                'server_name': 'left_goal_marker_server',
                'marker_name': 'left_goal_marker',
                'marker_description': 'Left gripper goal',
                'marker_scale': marker_scale,
                'marker_color_r': 0.2,
                'marker_color_g': 0.2,
                'marker_color_b': 1.0,
            }
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'movel' and '",
                    start_interactive_marker,
                    "' == 'true'",
                ]
            )
        ),
    )

    right_interactive_marker_bimanual = Node(
        package='cyclo_motion_controller_ros',
        executable='interactive_marker_node',
        name='right_interactive_marker_bimanual_node',
        parameters=[
            {
                'base_frame': base_frame,
                'controlled_link': right_controlled_link,
                'goal_topic': right_movel_topic,
                'pose_goal_topic': right_goal_pose_topic,
                'active_topic': grasp_capture_topic,
                'active_invert': True,
                'server_name': 'right_goal_marker_server',
                'marker_name': 'right_goal_marker',
                'marker_description': 'Right gripper goal',
                'marker_scale': marker_scale,
                'marker_color_r': 1.0,
                'marker_color_g': 0.2,
                'marker_color_b': 0.2,
            }
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'bimanual_movel' and '",
                    start_interactive_marker,
                    "' == 'true'",
                ]
            )
        ),
    )

    left_interactive_marker_bimanual = Node(
        package='cyclo_motion_controller_ros',
        executable='interactive_marker_node',
        name='left_interactive_marker_bimanual_node',
        parameters=[
            {
                'base_frame': base_frame,
                'controlled_link': left_controlled_link,
                'goal_topic': left_movel_topic,
                'pose_goal_topic': left_goal_pose_topic,
                'active_topic': grasp_capture_topic,
                'active_invert': True,
                'server_name': 'left_goal_marker_server',
                'marker_name': 'left_goal_marker',
                'marker_description': 'Left gripper goal',
                'marker_scale': marker_scale,
                'marker_color_r': 0.2,
                'marker_color_g': 0.2,
                'marker_color_b': 1.0,
            }
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'bimanual_movel' and '",
                    start_interactive_marker,
                    "' == 'true'",
                ]
            )
        ),
    )

    virtual_object_interactive_marker = Node(
        package='cyclo_motion_controller_ros',
        executable='interactive_marker_node',
        name='virtual_object_interactive_marker_node',
        parameters=[
            {
                'base_frame': base_frame,
                'controlled_link': right_controlled_link,
                'secondary_controlled_link': left_controlled_link,
                'initialize_at_midpoint': True,
                'goal_topic': virtual_object_movel_topic,
                'pose_goal_topic': virtual_object_pose_topic,
                'active_topic': grasp_capture_topic,
                'server_name': 'virtual_object_marker_server',
                'marker_name': 'virtual_object_marker',
                'marker_description': 'Virtual object goal',
                'marker_scale': marker_scale,
                'marker_color_r': 0.9,
                'marker_color_g': 0.9,
                'marker_color_b': 0.2,
            }
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'bimanual_movel' and '",
                    start_interactive_marker,
                    "' == 'true'",
                ]
            )
        ),
    )

    arm_retargeting_node = Node(
        package='cyclo_motion_controller_ros_py',
        executable=PythonExpression([
            "'bimanual_arm_retargeting' if ", bimanual_vr, " else 'arm_retargeting_teleop'",
        ]),
        name='arm_retargeting_teleop',
        parameters=[
            config_file,
            {
                'urdf_path': follower_urdf_path,
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool,
                ),
                'base_frame': base_frame,
                'reactivate_topic': reactivate_topic,
                'grasp_capture_topic': grasp_capture_topic,
                'vr_goal_timeout': vr_goal_timeout,
                'palm_contact': ParameterValue(
                    LaunchConfiguration('palm_contact'), value_type=bool,
                ),
                'hand_revision': hand_revision,
                'translation_gain': ParameterValue(
                    LaunchConfiguration('arm_translation_gain'), value_type=float,
                ),
            },
        ],
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'vr' and '",
                    arm,
                    "' == 'true'",
                ]
            )
        ),
    )

    hand_retargeting_node = Node(
        package='cyclo_motion_controller_ros_py',
        executable='hand_retargeting',
        name='hand_retargeting',
        output='screen',
        parameters=[{'hand_revision': hand_revision}],
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'vr' and '",
                    hand,
                    "' == 'true' and '",
                    hand_retargeter,
                    "' == 'refined'",
                ]
            )
        ),
    )

    original_hand_retargeting_node = Node(
        package='cyclo_motion_controller_ros_py',
        executable='retargeting_teleop',
        name='retargeting_teleop',
        output='screen',
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    controller_type,
                    "' == 'vr' and '",
                    hand,
                    "' == 'true' and '",
                    hand_retargeter,
                    "' == 'original'",
                ]
            )
        ),
    )

    return LaunchDescription(
        declared_arguments
        + [
            OpaqueFunction(
                function=_check_palm_contact,
                condition=IfCondition(LaunchConfiguration('palm_contact')),
            ),
            ai_worker_movel_controller_node,
            ai_worker_movej_controller_node,
            ai_worker_bimanual_movel_controller_node,
            ai_worker_bimanual_movej_controller_node,
            leader_controller_node,
            vr_controller_node,
            reference_checker_node,
            right_interactive_marker,
            left_interactive_marker,
            right_interactive_marker_bimanual,
            left_interactive_marker_bimanual,
            virtual_object_interactive_marker,
            arm_retargeting_node,
            hand_retargeting_node,
            original_hand_retargeting_node,
        ]
    )
