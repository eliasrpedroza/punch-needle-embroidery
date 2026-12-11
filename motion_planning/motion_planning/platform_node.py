"""
Localize the sewing platform from scene-camera AprilTags and publish top-down fabric imagery.

Detects AprilTags 2 and 3 (36h11) in the scene camera stream, transforms their centers into
``base_link`` via TF, broadcasts the ``platform`` frame, and warps the fabric region into a
metric top-down image.

PUBLISHERS:
    platform_pose (geometry_msgs/msg/PoseStamped): Platform center pose in ``base_link``.
    fabric_bound (geometry_msgs/msg/PolygonStamped): Fabric square corners in ``platform``.
    fabric_topdown (sensor_msgs/msg/Image): Top-down ``bgr8`` image of the fabric plane.

SUBSCRIBERS:
    /camera/camera2/color/image_raw (sensor_msgs/msg/Image): Scene camera color images.
    /camera/camera2/color/camera_info (sensor_msgs/msg/CameraInfo): Camera intrinsics.

ROS PARAMETERS:
    platform_frequency (double): Localization timer rate in Hz (default 10.0).
    fabric_side (double): Square fabric edge length in meters (default 0.16).
    topdown_res (double): Top-down image resolution in meters/pixel (default 0.001).
"""

import math

from builtin_interfaces.msg import Time as TimeMsg
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Point32
from geometry_msgs.msg import PolygonStamped
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy
from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image
from tf2_ros import Buffer
from tf2_ros import TransformBroadcaster
from tf2_ros import TransformException
from tf2_ros import TransformListener


class PlatformNode(Node):
    """
    Publish the pose of the platform and boundary of a fabric plane.

    Also publishes an inverse-projected top-down image of the fabric plane.
    """

    def __init__(self) -> None:
        """Subscribe to registered color images and their camera intrinsics."""
        super().__init__('platform_node')

        self.declare_parameter('platform_frequency', 10.0)
        self.declare_parameter('fabric_side', 0.16)  # square edge length in meters
        self.declare_parameter('topdown_res', 0.001)  # m per pixel, 1 mm
        # use cam2 only for now
        CAMERA = '/camera/camera2/color'

        # Aruco detector init
        self.bridge = CvBridge()
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

        # QoS policy
        latest = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        # TF buffer init
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.platform_publisher = self.create_publisher(PoseStamped, 'platform_pose', 1)
        # four points of the boundary, in platform frame
        self.bound_plane_publisher = self.create_publisher(PolygonStamped, 'fabric_bound', 10)
        self.topdown_publisher = self.create_publisher(Image, 'fabric_topdown', 1)

        # Sync camera stream
        self.lastest_image: Image | None = None
        self.camera_matrix: np.ndarray | None = None
        self.distortion: np.ndarray | None = None
        self.last_stamp: TimeMsg | None = None

        self.create_subscription(Image, f'{CAMERA}/image_raw', self.image_cb, latest)
        self.create_subscription(CameraInfo, f'{CAMERA}/camera_info', self.info_cb, latest)
        # Timer
        self.frequency = self.get_parameter('platform_frequency').value
        self.timer = self.create_timer(1.0 / self.frequency, self.timer_cb)

        # Bound is static, so assemble the msg
        self.bound_msg = PolygonStamped()
        self.bound_msg.header.frame_id = 'platform'
        h = self.get_parameter('fabric_side').value / 2
        points = [
            Point32(x=-h, y=-h, z=0.0),
            Point32(x=h, y=-h, z=0.0),
            Point32(x=h, y=h, z=0.0),
            Point32(x=-h, y=h, z=0.0),
        ]
        self.bound_msg.polygon.points = points

    def image_cb(self, msg: Image) -> None:
        """Cache the latest incoming color frame."""
        self.lastest_image = msg

    def info_cb(self, msg: CameraInfo) -> None:
        """Cache camera intrinsics and distortion parameters."""
        self.camera_matrix = np.asarray(msg.k).reshape(3, 3)
        self.distortion = np.asarray(msg.d)

    def timer_cb(self) -> None:
        """Publish platform TF, fabric boundary, and top-down fabric image."""
        image = self.lastest_image
        if image is None or self.camera_matrix is None:
            return
        if image.header.stamp == self.last_stamp:
            return  # No new image frame in
        self.last_stamp = image.header.stamp

        # aruco detection
        gray = self.bridge.imgmsg_to_cv2(image, 'mono8')
        corners, ids, _ = self.detector.detectMarkers(gray)
        TAG_IDS = (2, 3)
        L = 0.040
        obj = L / 2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=np.float32)
        if ids is None or not all(t in ids.ravel() for t in TAG_IDS):
            return  # a tag is occluded in this frame: skip it instead of crashing
        detected = dict(zip(ids.ravel(), corners))
        centers = np.array(
            [
                cv2.solvePnP(
                    obj,
                    detected[tag_id].reshape(4, 2),
                    self.camera_matrix,
                    self.distortion,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )[2].ravel()
                for tag_id in TAG_IDS
            ]
        )

        try:
            camera = self.buffer.lookup_transform(
                'base_link',
                image.header.frame_id,
                Time.from_msg(image.header.stamp),
            ).transform
        except TransformException as error:
            self.get_logger().warning(str(error), throttle_duration_sec=5.0)
            return

        # Transformation cam -> base_link
        rotation = camera.rotation
        translation = camera.translation
        centers_in_world = Rotation.from_quat(
            [rotation.x, rotation.y, rotation.z, rotation.w],
        ).apply(centers) + [translation.x, translation.y, translation.z]
        center = centers_in_world.mean(axis=0)  # (tag2 + tag3) / 2 -> position
        x_dir = centers_in_world[1] - centers_in_world[0]  # tag2 -> tag3 -> yaw
        yaw = math.atan2(x_dir[1], x_dir[0])  # platform yaw in base_link

        # Pose msg for platform expressed in base frame
        pose = PoseStamped()
        pose.header.stamp = image.header.stamp
        pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = center
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.platform_publisher.publish(pose)

        # TF msg for platform frame
        transform = TransformStamped(header=pose.header, child_frame_id='platform')
        transform.transform.translation.x = pose.pose.position.x
        transform.transform.translation.y = pose.pose.position.y
        transform.transform.translation.z = pose.pose.position.z
        transform.transform.rotation = pose.pose.orientation
        self.broadcaster.sendTransform(transform)
        self.bound_plane_publisher.publish(self.bound_msg)

        # Inverse projection
        # BEGIN_CITATION [2b]
        # camera <- platform, for the warp
        T_base_cam = np.eye(4)
        T_base_cam[:3, :3] = Rotation.from_quat(
            [rotation.x, rotation.y, rotation.z, rotation.w]
        ).as_matrix()
        T_base_cam[:3, 3] = [translation.x, translation.y, translation.z]
        T_base_platform = np.eye(4)
        T_base_platform[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
        T_base_platform[:3, 3] = center
        T_cam_platform = np.linalg.inv(T_base_cam) @ T_base_platform

        # Fabric plane 7 mm below the AprilTag plane (laser rangefinder measurement)
        fabric_offset = -0.007
        side = self.get_parameter('fabric_side').value
        res = self.get_parameter('topdown_res').value
        Rm, t = T_cam_platform[:3, :3], T_cam_platform[:3, 3]
        G = self.camera_matrix @ np.column_stack(
            [Rm[:, 0], Rm[:, 1], Rm[:, 2] * fabric_offset + t]
        )
        S = np.array([[res, 0, -side / 2], [0, -res, side / 2], [0, 0, 1]])
        n = int(round(side / res))
        color = self.bridge.imgmsg_to_cv2(image, 'bgr8')
        top = cv2.warpPerspective(color, G @ S, (n, n), flags=cv2.WARP_INVERSE_MAP)
        top_msg = self.bridge.cv2_to_imgmsg(top, 'bgr8')
        top_msg.header.stamp = image.header.stamp
        top_msg.header.frame_id = 'platform'
        self.topdown_publisher.publish(top_msg)
        # END_CITATION


def main(args=None) -> None:
    """Run the camera-based platform localizer."""
    try:
        with rclpy.init(args=args):
            rclpy.spin(PlatformNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
