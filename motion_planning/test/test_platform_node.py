"""Unit and ROS-node tests for motion_planning/platform_node.py."""

# BEGIN_CITATION [7b]
import math
from typing import Any

from builtin_interfaces.msg import Time as TimeMsg
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PolygonStamped
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import TransformStamped
from motion_planning.platform_node import PlatformNode
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image


def _make_camera_info(width: int = 640, height: int = 480, fx: float = 600.0) -> CameraInfo:
    """Build a distortion-free pinhole CameraInfo message."""
    cx = width / 2.0
    cy = height / 2.0
    info = CameraInfo()
    info.width = width
    info.height = height
    info.k = [fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0]
    info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    return info


def _draw_apriltag(
    canvas: np.ndarray,
    K: np.ndarray,
    T_cam_base: np.ndarray,
    tag_id: int,
    center_base: np.ndarray,
    tag_size: float = 0.040,
) -> None:
    """Render an AprilTag 36h11 marker on z=center_base[2] into canvas."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # Generate a 100x100 marker with a white border so the detector finds outer contrast
    marker_px = 100
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, marker_px)
    bordered = cv2.copyMakeBorder(marker, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    bordered_bgr = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)

    # Outer border spans [-0.5 - 20/100, +0.5 + 20/100] * tag_size = +-0.7 * tag_size
    half_outer = 0.7 * tag_size
    pts_base = np.array(
        [
            [center_base[0] - half_outer, center_base[1] + half_outer, center_base[2]],
            [center_base[0] + half_outer, center_base[1] + half_outer, center_base[2]],
            [center_base[0] + half_outer, center_base[1] - half_outer, center_base[2]],
            [center_base[0] - half_outer, center_base[1] - half_outer, center_base[2]],
        ]
    )
    pts_cam = (T_cam_base[:3, :3] @ pts_base.T).T + T_cam_base[:3, 3]
    uv = (K @ pts_cam.T).T
    dst = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)

    h, w = bordered.shape
    src = np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        bordered_bgr, H, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR
    )
    mask = cv2.warpPerspective(
        np.full((h, w), 255, dtype=np.uint8),
        H,
        (canvas.shape[1], canvas.shape[0]),
        flags=cv2.INTER_NEAREST,
    )
    canvas[mask > 0] = warped[mask > 0]


@pytest.fixture
def ros_nodes():
    """Create a PlatformNode and a helper listener node sharing a single executor."""
    rclpy.init()
    node = PlatformNode()
    listener = rclpy.create_node('test_platform_listener')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(listener)

    received: dict[str, list[Any]] = {'pose': [], 'bound': [], 'topdown': []}
    listener.create_subscription(PoseStamped, 'platform_pose', received['pose'].append, 10)
    listener.create_subscription(PolygonStamped, 'fabric_bound', received['bound'].append, 10)
    listener.create_subscription(Image, 'fabric_topdown', received['topdown'].append, 10)

    try:
        yield node, executor, received
    finally:
        executor.shutdown()
        listener.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


def _spin_briefly(executor: SingleThreadedExecutor, cycles: int = 5) -> None:
    """Pump pending intra-process / DDS callbacks."""
    for _ in range(cycles):
        executor.spin_once(timeout_sec=0.05)


def test_bound_msg_matches_fabric_side(ros_nodes) -> None:
    """Static fabric_bound polygon matches fabric_side centered at platform origin."""
    node, _, _ = ros_nodes
    assert node.bound_msg.header.frame_id == 'platform'
    pts = [(p.x, p.y, p.z) for p in node.bound_msg.polygon.points]
    assert pts == pytest.approx(
        [
            (-0.08, -0.08, 0.0),
            (0.08, -0.08, 0.0),
            (0.08, 0.08, 0.0),
            (-0.08, 0.08, 0.0),
        ]
    )


def test_timer_skips_missing_or_duplicate_frames(ros_nodes) -> None:
    """timer_cb is a no-op until both image and CameraInfo arrive, and deduplicates stamps."""
    node, executor, received = ros_nodes
    bridge = CvBridge()

    node.timer_cb()
    _spin_briefly(executor)
    assert not received['pose']

    blank = np.full((480, 640, 3), 255, dtype=np.uint8)
    img_msg = bridge.cv2_to_imgmsg(blank, 'bgr8')
    img_msg.header.stamp = TimeMsg(sec=10, nanosec=100)
    img_msg.header.frame_id = 'camera2_color_optical_frame'

    node.image_cb(img_msg)
    node.timer_cb()  # no CameraInfo yet
    assert node.last_stamp is None

    node.info_cb(_make_camera_info())
    node.timer_cb()  # blank image -> stamps recorded, nothing published
    _spin_briefly(executor)
    assert node.last_stamp == img_msg.header.stamp
    assert not received['pose']

    # Calling timer_cb again with same stamp returns early
    node.timer_cb()
    assert node.last_stamp == img_msg.header.stamp


def test_timer_skips_when_only_one_tag_visible(ros_nodes) -> None:
    """Seeing only tag 2 without tag 3 must skip gracefully without raising KeyError."""
    node, executor, received = ros_nodes
    bridge = CvBridge()
    info = _make_camera_info()
    K = np.asarray(info.k).reshape(3, 3)

    T_cam_base = np.eye(4)
    T_cam_base[:3, :3] = Rotation.from_euler('x', math.pi).as_matrix()
    T_cam_base[:3, 3] = [0.0, 0.0, 0.6]

    canvas = np.full((480, 640, 3), 220, dtype=np.uint8)
    _draw_apriltag(canvas, K, T_cam_base, 2, np.array([0.0, 0.0, 0.0]))

    img_msg = bridge.cv2_to_imgmsg(canvas, 'bgr8')
    img_msg.header.stamp = TimeMsg(sec=20, nanosec=0)
    img_msg.header.frame_id = 'camera2_color_optical_frame'

    node.info_cb(info)
    node.image_cb(img_msg)
    node.timer_cb()
    _spin_briefly(executor)
    assert not received['pose']
    assert not received['topdown']


def test_timer_skips_when_tf_unavailable(ros_nodes) -> None:
    """Detecting both tags without base_link -> camera TF must skip without crashing."""
    node, executor, received = ros_nodes
    bridge = CvBridge()
    info = _make_camera_info()
    K = np.asarray(info.k).reshape(3, 3)

    T_cam_base = np.eye(4)
    T_cam_base[:3, :3] = Rotation.from_euler('x', math.pi).as_matrix()
    T_cam_base[:3, 3] = [0.0, 0.0, 0.6]

    canvas = np.full((480, 640, 3), 220, dtype=np.uint8)
    _draw_apriltag(canvas, K, T_cam_base, 2, np.array([-0.10, 0.0, 0.0]))
    _draw_apriltag(canvas, K, T_cam_base, 3, np.array([0.10, 0.0, 0.0]))

    img_msg = bridge.cv2_to_imgmsg(canvas, 'bgr8')
    img_msg.header.stamp = TimeMsg(sec=30, nanosec=0)
    img_msg.header.frame_id = 'camera2_color_optical_frame'

    node.info_cb(info)
    node.image_cb(img_msg)
    node.timer_cb()
    _spin_briefly(executor)
    assert not received['pose']
    assert not received['topdown']


def test_detects_tags_and_publishes_pose_bound_and_topdown(ros_nodes) -> None:
    """End-to-end callback test with synthetic AprilTags 2 and 3 and static TF."""
    node, executor, received = ros_nodes
    bridge = CvBridge()
    info = _make_camera_info()
    K = np.asarray(info.k).reshape(3, 3)

    # Platform truth in base_link: centered at (0.50, 0.20, 0.19), rotated yaw = 0.35 rad
    center_true = np.array([0.50, 0.20, 0.19])
    yaw_true = 0.35
    d_tag = 0.10
    axis = np.array([math.cos(yaw_true), math.sin(yaw_true), 0.0])
    p2 = center_true - d_tag * axis
    p3 = center_true + d_tag * axis

    # Place overhead camera directly above center_true looking straight down (-Z in base_link)
    T_base_cam = np.eye(4)
    T_base_cam[:3, :3] = Rotation.from_euler('x', math.pi).as_matrix()
    T_base_cam[:3, 3] = [center_true[0], center_true[1], 0.70]
    T_cam_base = np.linalg.inv(T_base_cam)

    canvas = np.full((480, 640, 3), 220, dtype=np.uint8)
    _draw_apriltag(canvas, K, T_cam_base, 2, p2)
    _draw_apriltag(canvas, K, T_cam_base, 3, p3)
    # Paint a bright green spot directly under the camera (center of platform)
    cv2.circle(canvas, (320, 240), 12, (0, 255, 0), -1)

    tf_msg = TransformStamped()
    tf_msg.header.stamp = TimeMsg(sec=40, nanosec=0)
    tf_msg.header.frame_id = 'base_link'
    tf_msg.child_frame_id = 'camera2_color_optical_frame'
    tx, ty, tz = T_base_cam[:3, 3]
    tf_msg.transform.translation.x = float(tx)
    tf_msg.transform.translation.y = float(ty)
    tf_msg.transform.translation.z = float(tz)
    q = Rotation.from_matrix(T_base_cam[:3, :3]).as_quat()
    tf_msg.transform.rotation.x = float(q[0])
    tf_msg.transform.rotation.y = float(q[1])
    tf_msg.transform.rotation.z = float(q[2])
    tf_msg.transform.rotation.w = float(q[3])
    node.buffer.set_transform_static(tf_msg, 'test')

    img_msg = bridge.cv2_to_imgmsg(canvas, 'bgr8')
    img_msg.header.stamp = TimeMsg(sec=40, nanosec=123456)
    img_msg.header.frame_id = 'camera2_color_optical_frame'

    node.info_cb(info)
    node.image_cb(img_msg)
    node.timer_cb()
    _spin_briefly(executor, cycles=10)

    assert len(received['pose']) == 1
    assert len(received['bound']) == 1
    assert len(received['topdown']) == 1

    pose = received['pose'][0]
    assert pose.header.frame_id == 'base_link'
    assert pose.header.stamp == img_msg.header.stamp
    pos = np.array([pose.pose.position.x, pose.pose.position.y, pose.pose.position.z])
    assert np.allclose(pos, center_true, atol=0.005)
    yaw_est = 2.0 * math.atan2(pose.pose.orientation.z, pose.pose.orientation.w)
    assert yaw_est == pytest.approx(yaw_true, abs=0.03)

    top_msg = received['topdown'][0]
    assert top_msg.header.frame_id == 'platform'
    assert top_msg.header.stamp == img_msg.header.stamp
    top = bridge.imgmsg_to_cv2(top_msg, 'bgr8')
    assert top.shape == (160, 160, 3)
    # Green spot at platform center lands at topdown image center (80, 80)
    assert top[80, 80, 1] > 200
    assert top[80, 80, 0] < 50


# END_CITATION
