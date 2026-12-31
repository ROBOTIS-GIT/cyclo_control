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

"""Exercise stamped ROS input batches and TF with no external publishers."""

from pathlib import Path
from unittest.mock import Mock

from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from geometry_msgs.msg import PoseStamped, TransformStamped
import numpy as np
import pytest
import rclpy
from rclpy.time import Time
from retargeting.arm_retargeter import Palm
from scripts.bimanual_arm_retargeting import BimanualArmRetargeting
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool


def _follower(model):
    package = Path(__file__).resolve().parents[2] / 'cyclo_motion_controller_models'
    if not package.is_dir():
        package = Path(get_package_share_directory('cyclo_motion_controller_models'))
    return package / 'models' / 'ai_worker' / f'ffw_{model}_follower.urdf'


@pytest.fixture
def node(monkeypatch, request):
    """Use a deterministic clock, local TF buffer and in-memory outputs."""
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'OFF')
    args = []
    if hasattr(request, 'param'):
        args = ['--ros-args', '-p', f'urdf_path:={_follower(request.param)}']
    rclpy.init(args=args)
    mapper = BimanualArmRetargeting()
    try:
        mapper.outputs = {key: Mock() for key in mapper.outputs}
        mapper.grasp = Mock()
        mapper.get_clock = Mock(return_value=Mock())
        mapper.vr_clock = mapper.get_clock()
        mapper.get_clock().now.return_value = Time(seconds=1)
        mapper._enable(Bool(data=True))
        yield mapper
    finally:
        mapper.destroy_node()
        rclpy.try_shutdown()


def _frame(node, ms, tf_age_ms=0):
    now = Time(nanoseconds=(1000 + ms) * 10**6)
    node.get_clock().now.return_value = now
    frame = {}
    for key, link in node.links.items():
        side, joint = key
        tf = TransformStamped()
        tf.header.stamp = Time(nanoseconds=now.nanoseconds - tf_age_ms * 10**6).to_msg()
        tf.header.frame_id = node.base
        tf.child_frame_id = link
        tf.transform.rotation.w = 1.0
        tf.transform.translation.x = 0.32 if joint == 'wrist' else 0.0
        tf.transform.translation.y = -0.2 if side == 'r' else 0.2
        tf.transform.translation.z = 1.3 if joint == 'shoulder' else 1.0
        node.tf_buffer.set_transform(tf, 'test')
        msg = PoseStamped()
        msg.header.frame_id = node.base
        msg.header.stamp = node.vr_clock.now().to_msg()
        msg.pose.orientation.w = 2.0
        p = msg.pose.position
        p.x = 0.21 if joint == 'wrist' else 0.0
        p.y, p.z = tf.transform.translation.y, tf.transform.translation.z
        frame[key] = msg
    return frame


def _send(node, frame):
    for key, pose in frame.items():
        node._track(key, pose)
    node._flush()
    right, left = (node.outputs[side, 'goal'].publish for side in ('r', 'l'))
    assert right.call_count == left.call_count


@pytest.mark.parametrize('node', ['sh5', 'bh5'], indirect=True)
def test_model_alignment_and_late_initial_elbow(node):
    """Align both sides from the URDF, even if the timer fires before the last elbow."""
    frame = _frame(node, 40)
    elbow = frame.pop(('l', 'elbow'))
    wrist = frame['r', 'wrist'].pose
    wrist.orientation.w = wrist.orientation.y = np.sqrt(0.5)
    _send(node, frame)
    publish = node.outputs['r', 'goal'].publish
    publish.assert_not_called()
    node._track(('l', 'elbow'), elbow)
    publish.assert_called_once()
    goal = publish.call_args.args[0].pose
    # Link2 to link4 and link4 to link7 in the SH5/BH5 neutral model.
    assert goal.position.x == pytest.approx(np.hypot(0.041004, 0.3415))
    assert goal.position.z == pytest.approx(1.3 - np.hypot(0.041004, 0.3))
    assert goal.orientation.y == pytest.approx(wrist.orientation.y)
    assert goal.orientation.w == pytest.approx(wrist.orientation.w)
    frame = _frame(node, 80)
    frame['r', 'wrist'].pose = wrist
    del frame['r', 'elbow']
    _send(node, frame)
    assert publish.call_count == 2


def test_incomplete_and_invalid_batches(node):
    """Reject stale TF, partial wrists, skewed stamps, invalid poses and old frames."""
    _send(node, _frame(node, 10, tf_age_ms=300))
    incomplete = _frame(node, 30)
    del incomplete['l', 'wrist']
    _send(node, incomplete)
    frame = _frame(node, 60)
    frame['r', 'wrist'].header.stamp.nanosec += 1
    _send(node, frame)
    frame = _frame(node, 90)
    frame['l', 'wrist'].pose.orientation.w = 0.0
    _send(node, frame)
    frame = _frame(node, 120)
    frame['l', 'wrist'].pose.position.x = float('nan')
    _send(node, frame)
    frame = _frame(node, 150)
    frame['l', 'wrist'].header.frame_id = 'other'
    _send(node, frame)
    node.outputs['r', 'goal'].publish.assert_not_called()
    valid = _frame(node, 180)
    _send(node, valid)
    _send(node, valid)
    node.outputs['r', 'goal'].publish.assert_called_once()
    assert node.outputs['r', 'goal'].publish.call_args.args[0].pose.orientation.w == 1.0


def test_capture_timeout_and_reactivation(node):
    """Accept missing elbows, capture a stamped relative pose and require a fresh clutch."""
    batch = _frame(node, 30)
    del batch['l', 'elbow']
    _send(node, batch)
    node.outputs['l', 'subgoal'].publish.assert_not_called()
    node._capture(Bool(data=True))
    _send(node, _frame(node, 60))
    grasp = node.grasp.publish.call_args.args[0]
    assert grasp.header.frame_id == 'arm_r_link7'
    assert grasp.header.stamp == node.outputs['l', 'goal'].publish.call_args.args[0].header.stamp
    assert grasp.pose.position.y == pytest.approx(0.4)
    _send(node, _frame(node, 400))
    node._enable(Bool(data=True))
    _send(node, _frame(node, 430))
    assert node.outputs['l', 'goal'].publish.call_count == 2
    node._enable(Bool(data=False))
    node._enable(Bool(data=True))
    _send(node, _frame(node, 460))
    assert node.outputs['l', 'goal'].publish.call_count == 3
    node.grasp.publish.assert_called_once()


def test_live_vr_with_gazebo_feedback(node):
    """Validate each clock separately and preserve the VR timestamps on both goals."""
    node._enable(Bool(data=False))
    node.vr_clock = Mock()
    node.vr_clock.now.return_value = Time(seconds=1_798_705_000)
    node._enable(Bool(data=True))
    for side, sign in (('r', 1), ('l', -1)):
        normal = np.array([0., sign, 0.])
        hand = Mock(names=[side])
        hand.at.return_value = Palm(normal * 0.02, normal, np.array([normal * 0.035]))
        node.hands[side] = hand
    state = JointState(name=['r', 'l'], position=[0.1, 0.2])
    for ms in (40, 80, 120):
        node.vr_clock.now.return_value = Time(seconds=1_798_705_000, nanoseconds=ms * 10**6)
        frame = _frame(node, ms, tf_age_ms=30)
        # A system-stamped finger message cannot substitute for simulator feedback.
        state.header.stamp = (node.vr_clock if ms == 40 else node.get_clock()).now().to_msg()
        node._joints(state)
        _send(node, frame)
        for side in ('r', 'l'):
            publish = node.outputs[side, 'goal'].publish
            if ms == 40:
                publish.assert_not_called()
            else:
                assert publish.call_args.args[0].header.stamp == frame[side, 'wrist'].header.stamp
    node.get_clock().now.return_value = Time(seconds=2)
    with pytest.raises(ValueError, match='Stale robot arm TF'):
        node._feedback()
    with pytest.raises(ValueError, match='stale HX5'):
        node._palms()


def test_frozen_robot_clock(node, monkeypatch):
    """Allow repeated VR reads per TF update but stop if simulation time freezes."""
    elapsed = Mock(return_value=10.)
    monkeypatch.setattr('scripts.bimanual_arm_retargeting.monotonic', elapsed)
    _send(node, _frame(node, 40))
    elapsed.return_value += node.config.timeout / 2
    node._feedback()
    elapsed.return_value += node.config.timeout
    with pytest.raises(ValueError, match='stopped advancing'):
        node._feedback()
    _frame(node, 80)
    node._feedback()


def test_palm_feedback_and_relative_task(node):
    """Require fresh whole hands and publish changing relative goals without capture."""
    for side, sign in (('r', 1), ('l', -1)):
        normal = np.array([0., sign, 0.])
        hand = Mock(names=[side + '1', side + '2'])
        hand.at.return_value = Palm(normal * 0.02, normal, np.array([normal * 0.035]))
        node.hands[side] = hand
    for step in range(1, 10):
        frame = _frame(node, 30 * step)
        for s, sign in (('r', -1), ('l', 1)):
            frame[s, 'wrist'].pose.position.y = sign * (0.2 - max(0, step - 3) * 0.03)
        state = JointState(name=['r2', 'r1'], position=[0.2, 0.1])
        state.header.stamp = frame['r', 'wrist'].header.stamp
        node._joints(state)
        if step > 1:
            state.name = ['l1', 'l2'] if step > 2 else ['l1']
            state.position = [0.4, 0.5] if step > 2 else [0.4]
            node._joints(state)
        _send(node, frame)
        if step <= 2:
            node.outputs['r', 'goal'].publish.assert_not_called()
    assert not node.mapper.locked and node.mapper.palm_active
    node.hands['r'].at.assert_called_with([0.1, 0.2])
    goals = node.grasp.publish.call_args_list
    assert len(goals) > 1
    assert goals[-1].args[0].pose.position.y < goals[-2].args[0].pose.position.y
    assert goals[-1].args[0].header.stamp == state.header.stamp
    assert goals[-1].args[0].pose.position.y >= 0.08
    _send(node, _frame(node, 540))
    assert node.outputs['r', 'goal'].publish.call_count == 7
    node._enable(Bool(data=False))
    assert not node.fingers


@pytest.mark.parametrize('model', ['sh5', 'bh5'])
def test_hx5_mount_and_finger_envelope(model):
    """Check both follower mounts against the installed hand collision meshes."""
    try:
        folder = get_package_share_directory('robotis_hand_description')
    except PackageNotFoundError:
        pytest.skip('HX5 hand meshes are optional for non-hand robots')
    from retargeting.hx5_palm import HX5Palm
    urdf = _follower(model)
    for side, sign in (('right', 1), ('left', -1)):
        name = side[0]
        hand = HX5Palm(urdf, f'arm_{name}_link7', side, folder, 'rev2')
        q = np.zeros(len(hand.names))
        palm = hand.at(q)
        assert sign * palm.normal[1] > 0.99
        assert palm.center @ palm.normal > 0
        assert palm.center[2] < 0
        q[hand.names.index(f'finger_{name}_joint2')] = -sign * 0.5
        moved = hand.at(q)
        assert max(moved.points @ palm.normal) > max(palm.points @ palm.normal)
        q[0] = np.nan
        with pytest.raises(ValueError):
            hand.at(q)
