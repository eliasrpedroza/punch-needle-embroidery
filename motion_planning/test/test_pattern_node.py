# BEGIN CITATION [2d]
"""Tests for motion_planning/pattern_node.py: the published pattern and select_pattern."""

import math
import time
from typing import Any
from typing import Callable

from geometry_msgs.msg import Point32
from geometry_msgs.msg import PolygonStamped
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseArray
from motion_planning.pattern_node import line_marker
from motion_planning.pattern_node import PatternNode
from motion_planning.pattern_node import to_pose
from motion_planning_interfaces.srv import GetSkeleton
import numpy as np
import pytest
from rcl_interfaces.msg import SetParametersResult
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy
from rclpy.qos import QoSProfile

STITCH_LENGTH = 0.004  # m, pattern_node's default stitch_length


@pytest.fixture
def ros_nodes():
    """Create a PatternNode and a helper node that share one executor."""
    rclpy.init()
    node = PatternNode()
    helper = rclpy.create_node('test_pattern_helper')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        yield node, helper, executor
    finally:
        executor.shutdown()
        helper.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


def spin_until(
    executor: SingleThreadedExecutor, done: Callable[[], bool], timeout: float = 3.0
) -> bool:
    """Spin until done() is true or the timeout passes; return done()."""
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    return done()


def listen(helper: Node) -> list[PoseArray]:
    """Subscribe to pattern the way stitch_node does (latched) and return the msg list."""
    received: list[PoseArray] = []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    helper.create_subscription(PoseArray, 'pattern', received.append, latched)
    return received


def select(helper: Node, executor: SingleThreadedExecutor, **values: Any) -> SetParametersResult:
    """Call select_pattern the way the GUI does and return its result."""
    client = helper.create_client(SetParametersAtomically, 'select_pattern')
    assert client.wait_for_service(timeout_sec=3.0)
    request = SetParametersAtomically.Request()
    request.parameters = [
        Parameter(name, value=value).to_parameter_msg() for name, value in values.items()
    ]
    future = client.call_async(request)
    executor.spin_until_future_complete(future, timeout_sec=5.0)
    assert future.done()
    response = future.result()
    assert response is not None
    return response.result


def give_bound(
    node: PatternNode,
    helper: Node,
    executor: SingleThreadedExecutor,
    frame: str = 'platform',
    half: float = 0.08,
) -> None:
    """Publish a square fabric_bound (half side in m) until pattern_node has one."""
    publisher = helper.create_publisher(PolygonStamped, 'fabric_bound', 10)
    msg = PolygonStamped()
    msg.header.frame_id = frame
    msg.polygon.points = [
        Point32(x=x, y=y) for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))
    ]
    end = time.monotonic() + 3.0
    while node.bound is None and time.monotonic() < end:
        publisher.publish(msg)
        executor.spin_once(timeout_sec=0.05)


def xy(msg: PoseArray) -> np.ndarray:
    """Return the stitch positions of a pattern as an (N, 2) array."""
    return np.array([(p.position.x, p.position.y) for p in msg.poses])


def yaws(msg: PoseArray) -> np.ndarray:
    """Return the heading of each pose (a pure rotation about z)."""
    return np.array([2 * math.atan2(p.orientation.z, p.orientation.w) for p in msg.poses])


def test_to_pose_heading_is_yaw() -> None:
    """A heading of 90 deg is a quaternion turning +x onto +y, at z = 0."""
    pose = to_pose(0.01, 0.02, math.pi / 2)
    assert (pose.position.x, pose.position.y, pose.position.z) == (0.01, 0.02, 0.0)
    assert 2 * math.atan2(pose.orientation.z, pose.orientation.w) == pytest.approx(math.pi / 2)


def test_line_marker_follows_the_poses() -> None:
    """The RViz line goes through every stitch, in order, in the pattern's frame."""
    poses = PoseArray()
    poses.header.frame_id = 'platform'
    poses.poses = [Pose(), to_pose(0.01, 0.0, 0.0)]
    marker = line_marker(poses)
    assert marker.header.frame_id == 'platform'
    assert [(p.x, p.y) for p in marker.points] == [(0.0, 0.0), (0.01, 0.0)]


def test_default_pattern_reaches_a_late_subscriber(ros_nodes) -> None:
    """The star published at startup still reaches a subscriber made afterwards (latched)."""
    _, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    msg = received[-1]
    assert msg.header.frame_id == 'platform'
    points = xy(msg)
    np.testing.assert_allclose(points[0], points[-1])  # a closed shape ends where it starts
    assert all(p.position.z == 0.0 for p in msg.poses)


def test_stitches_are_no_farther_apart_than_stitch_length(ros_nodes) -> None:
    """No gap in the published pattern is longer than stitch_length."""
    _, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    gaps = np.linalg.norm(np.diff(xy(received[-1]), axis=0), axis=1)
    assert np.all(gaps <= STITCH_LENGTH + 1e-9)


def test_each_heading_is_the_direction_of_travel(ros_nodes) -> None:
    """Pose i faces from stitch i - 1 to stitch i; the first faces toward the second."""
    _, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    points, headings = xy(received[-1]), yaws(received[-1])
    steps = np.diff(points, axis=0)
    expected = np.arctan2(steps[:, 1], steps[:, 0])
    np.testing.assert_allclose(headings[1:], expected, atol=1e-9)
    assert headings[0] == pytest.approx(expected[0])


def test_select_shape_sets_params_and_republishes(ros_nodes) -> None:
    """Loading a 20 mm square at (30, -10) mm updates the params and the published pattern."""
    node, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    result = select(
        helper,
        executor,
        pattern='square',
        size=0.02,
        center_x=0.03,
        center_y=-0.01,
        rotation_deg=0.0,
    )
    assert result.successful
    assert node.get_parameter('shape').value == 'square'
    assert list(node.get_parameter('center').value) == pytest.approx([0.03, -0.01])
    assert spin_until(executor, lambda: len(received) > 1)
    points = xy(received[-1])[:-1]  # without the repeated start
    np.testing.assert_allclose(points.mean(axis=0), (0.03, -0.01), atol=1e-9)
    np.testing.assert_allclose(np.ptp(points, axis=0), (0.02, 0.02), atol=1e-9)


def test_unknown_pattern_changes_nothing(ros_nodes) -> None:
    """An unknown name is refused, and the params stay as they were."""
    node, helper, executor = ros_nodes
    result = select(helper, executor, pattern='triangle', size=0.03)
    assert not result.successful
    assert 'triangle' in result.reason
    assert node.get_parameter('shape').value == 'star'
    assert node.get_parameter('size').value == pytest.approx(0.05)


def test_pattern_off_the_fabric_is_refused_and_rolled_back(ros_nodes) -> None:
    """A 20 cm star on a 16 cm fabric is refused, the old params come back, nothing is sent."""
    node, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    give_bound(node, helper, executor)
    assert node.bound == pytest.approx((-0.08, 0.08, -0.08, 0.08))
    result = select(helper, executor, pattern='star', size=0.2)
    assert not result.successful
    assert 'leaves the fabric' in result.reason
    assert node.get_parameter('size').value == pytest.approx(0.05)
    spin_until(executor, lambda: len(received) > 1, timeout=0.5)
    assert len(received) == 1


def test_pattern_inside_the_margin_is_accepted(ros_nodes) -> None:
    """A 50 mm star in the middle of the 16 cm fabric is accepted with a bound present."""
    node, helper, executor = ros_nodes
    give_bound(node, helper, executor)
    assert select(helper, executor, pattern='star', size=0.05).successful


def test_fabric_bound_in_another_frame_is_ignored(ros_nodes) -> None:
    """A fabric_bound that is not in the platform frame is not used."""
    node, helper, executor = ros_nodes
    give_bound(node, helper, executor, frame='world')
    assert node.bound is None


def mouse_circle(radius: float = 0.02, count: int = 40) -> tuple[list[float], list[float]]:
    """Return an ordered mouse sketch going once around a circle (ends 3 mm apart)."""
    angles = np.linspace(0.0, 2 * np.pi * (1 - 0.003 / (2 * np.pi * radius)), count)
    return (list(radius * np.cos(angles)), list(radius * np.sin(angles)))


def test_mouse_sketch_with_meeting_ends_is_a_loop(ros_nodes) -> None:
    """A sketch whose ends nearly meet is stitched as a closed loop."""
    _, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    mouse_x, mouse_y = mouse_circle()
    assert select(helper, executor, pattern='mouse', mouse_x=mouse_x, mouse_y=mouse_y).successful
    assert spin_until(executor, lambda: len(received) > 1)
    points = xy(received[-1])
    np.testing.assert_allclose(points[0], points[-1])
    assert np.all(np.linalg.norm(np.diff(points, axis=0), axis=1) <= STITCH_LENGTH + 1e-9)


def test_bad_mouse_sketch_keeps_the_previous_one(ros_nodes) -> None:
    """A one-point sketch is refused and the stored sketch is the previous one."""
    node, helper, executor = ros_nodes
    mouse_x, mouse_y = mouse_circle()
    assert select(helper, executor, pattern='mouse', mouse_x=mouse_x, mouse_y=mouse_y).successful
    before = list(node.mouse)
    result = select(helper, executor, pattern='mouse', mouse_x=[0.0], mouse_y=[0.0])
    assert not result.successful
    assert node.mouse == before


def test_drawing_without_the_cv_node_is_refused(ros_nodes) -> None:
    """With no get_skeleton server running, loading a drawing says so."""
    _, helper, executor = ros_nodes
    result = select(helper, executor, pattern='drawing')
    assert not result.successful
    assert 'not available' in result.reason


def skeleton_server(helper: Node, approved: bool) -> None:
    """Serve get_skeleton with a shuffled 40 mm line along x, like edge_extraction's pixels."""
    line = np.column_stack((np.linspace(-0.02, 0.02, 81), np.zeros(81)))
    shuffled = line[np.random.default_rng(0).permutation(len(line))]

    def reply(
        _request: GetSkeleton.Request, response: GetSkeleton.Response
    ) -> GetSkeleton.Response:
        response.success = approved
        response.message = 'approved' if approved else 'rejected'
        if approved:
            response.poses.header.frame_id = 'platform'
            response.poses.poses = [to_pose(x, y, 0.0) for x, y in shuffled]
        return response

    helper.create_service(GetSkeleton, 'get_skeleton', reply)


def test_drawing_from_get_skeleton_is_ordered_and_stitched(ros_nodes) -> None:
    """Unordered skeleton pts become one open stroke from one end of the line to the other."""
    node, helper, executor = ros_nodes
    received = listen(helper)
    assert spin_until(executor, lambda: len(received) > 0)
    skeleton_server(helper, approved=True)
    assert spin_until(executor, node.get_skeleton_poses_cli.service_is_ready)
    assert select(helper, executor, pattern='drawing').successful
    assert spin_until(executor, lambda: len(received) > 1)
    points = xy(received[-1])
    assert sorted(abs(points[[0, -1], 0])) == pytest.approx([0.02, 0.02])
    assert np.all(np.abs(points[:, 1]) < 1e-9)
    assert np.all(np.linalg.norm(np.diff(points, axis=0), axis=1) <= STITCH_LENGTH + 1e-9)


def test_rejected_drawing_changes_nothing(ros_nodes) -> None:
    """If the drawing is rejected in the camera window, the shape stays the same."""
    node, helper, executor = ros_nodes
    skeleton_server(helper, approved=False)
    assert spin_until(executor, node.get_skeleton_poses_cli.service_is_ready)
    result = select(helper, executor, pattern='drawing')
    assert not result.successful
    assert 'not approved' in result.reason
    assert node.get_parameter('shape').value == 'star'


# END CITATION
