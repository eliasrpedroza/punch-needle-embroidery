"""Check stitch service recovery without connecting to a robot."""

import asyncio
from unittest.mock import AsyncMock, Mock

from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetCartesianPath
from motion_planning.stitch_node import Stitch
import numpy as np
import pytest
from trajectory_msgs.msg import JointTrajectoryPoint
from std_srvs.srv import Empty


def test_pattern_aborts_and_accepts_next_request():
    """A rejected plan must stop the pattern without escaping the callback."""
    node = Mock(fabric_calibrated=True, T_world_frameedge=None)
    node.pattern_traj = PoseArray(poses=[Pose(), Pose(), Pose()])
    node.get_originTF.return_value = np.eye(4)
    node.start_offset_world.return_value = np.zeros(2)
    failure = RuntimeError('Cartesian plan failed: code=1, fraction=0.6619718309859155')
    node.stitch = AsyncMock(side_effect=[None, failure])
    response = Empty.Response()

    assert asyncio.run(Stitch.stitch_pattern_cb(node, Empty.Request(), response)) is response
    assert node.stitch.await_count == 2
    message = node.get_logger().error.call_args.args[0]
    assert '2/3' in message and str(failure) in message

    node.stitch = AsyncMock()
    assert asyncio.run(Stitch.stitch_pattern_cb(node, Empty.Request(), response)) is response
    assert node.stitch.await_count == 3


def test_single_stitch_failure():
    """A failed single stitch returns without retrying."""
    node = Mock(stitch_length=0.004)
    node.get_originTF.return_value = np.eye(4)
    node.stitch = AsyncMock(side_effect=RuntimeError('Cartesian plan failed'))
    response = Empty.Response()

    assert asyncio.run(Stitch.single_stitch_cb(node, Empty.Request(), response)) is response
    node.stitch.assert_awaited_once()
    node.get_logger().error.assert_called_once()


def turn_plan(fraction, start, end):
    """Build a Cartesian response with wrist samples in degrees."""
    plan = GetCartesianPath.Response(fraction=fraction)
    plan.error_code.val = MoveItErrorCodes.SUCCESS
    trajectory = plan.solution.joint_trajectory
    trajectory.joint_names = ['wrist_3_joint']
    trajectory.points = [
        JointTrajectoryPoint(positions=[float(np.deg2rad(angle))]) for angle in (start, end)
    ]
    return plan


@pytest.mark.parametrize('sign', [-1, 1])
def test_turn_at_wrist_limit(sign):
    """The alternate turn reaches the same heading via the opposite arc."""
    node = Mock()
    plan = turn_plan(0.66197, -256 * sign, -350 * sign)
    node.planner.plan_cartesian = AsyncMock(side_effect=[(plan, None), (None, None)])
    needle = np.diag([1., -1., -1., 1.])
    angle = np.deg2rad(157 * sign)
    target = Quaternion(x=float(np.cos(angle / 2)), y=float(np.sin(angle / 2)), w=0.)
    asyncio.run(Stitch.turn_needle(node, Point(), needle, target))
    node.planner.exec_plan.assert_not_called()
    first, second = node.planner.plan_cartesian.await_args_list
    assert not first.kwargs['execute']
    assert second.kwargs['execute'] and second.kwargs['min_fraction'] == 1.0
    middle, final = second.args[0]
    assert final.orientation == target
    yaw = 2 * np.arctan2(middle.orientation.y, middle.orientation.x)
    assert np.degrees(yaw) == pytest.approx(-101.5 * sign)


def test_partial_turn_away_from_limits_stops():
    """Do not retry arbitrary incomplete paths."""
    node = Mock()
    plan = turn_plan(0.66, 10, 90)
    node.planner.plan_cartesian = AsyncMock(return_value=(plan, None))
    with pytest.raises(RuntimeError, match='Needle turn failed'):
        asyncio.run(Stitch.turn_needle(node, Point(), np.eye(4), Quaternion()))
    node.planner.plan_cartesian.assert_awaited_once()
    node.planner.exec_plan.assert_not_called()


def test_complete_turn_executes_once():
    """Execute the validated plan without replanning."""
    node = Mock()
    plan = turn_plan(1.0, 10, 90)
    node.planner.plan_cartesian = AsyncMock(return_value=(plan, None))
    node.planner.exec_plan = AsyncMock()
    asyncio.run(Stitch.turn_needle(node, Point(), np.eye(4), Quaternion()))
    node.planner.exec_plan.assert_awaited_once_with(plan.solution)
    node.planner.plan_cartesian.assert_awaited_once()
