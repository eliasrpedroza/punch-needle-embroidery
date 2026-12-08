"""Track the stitching platform from the AprilTags on its side rails."""
# Citation [8]: this whole file was written by OpenAI Codex (gpt-6.2-sol).

import math

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from message_filters import Subscriber, TimeSynchronizer
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

CAMERA = '/camera/camera2/color'
WORLD = 'world'
PLATFORM = 'stitch_platform'
TAG_IDS = (2, 3)
TAG_WIDTH = 0.040
TAG_CORNERS = TAG_WIDTH / 2 * np.array([
    [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
])


def tag_center(image_corners, camera_matrix, distortion):
    """Estimate the tag center in the camera optical frame, in meters."""
    points = image_corners.reshape(4, 2)
    found, rotation, translation = cv2.solvePnP(
        TAG_CORNERS, points, camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not found or not np.all(np.isfinite(translation)) or translation[2, 0] <= 0:
        return None
    projected, _ = cv2.projectPoints(
        TAG_CORNERS, rotation, translation, camera_matrix, distortion,
    )
    rms_error = np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - points) ** 2, axis=1)))
    if not np.isfinite(rms_error) or rms_error > 2.0:
        return None
    return translation.ravel()


class PlatformLocalizer(Node):
    """Publish the tag midpoint and heading of the platform in world coordinates."""

    def __init__(self):
        """Subscribe to registered color images and their camera intrinsics."""
        super().__init__('platform_localizer')
        self.bridge = CvBridge()
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.publisher = self.create_publisher(PoseStamped, 'platform_pose', 1)
        self.sync = TimeSynchronizer([
            Subscriber(self, Image, f'{CAMERA}/image_raw', qos_profile=qos_profile_sensor_data),
            Subscriber(self, CameraInfo, f'{CAMERA}/camera_info',
                       qos_profile=qos_profile_sensor_data),
        ], 5)
        self.sync.registerCallback(self.on_image)

    def on_image(self, image, info):
        """Publish a fresh pose only when both platform tags are localized."""
        gray = self.bridge.imgmsg_to_cv2(image, 'mono8')
        corners, ids, _ = self.detector.detectMarkers(gray)
        detected = {} if ids is None else dict(zip(ids.ravel(), corners))
        if not all(tag_id in detected for tag_id in TAG_IDS):
            return

        camera_matrix = np.asarray(info.k).reshape(3, 3)
        distortion = np.asarray(info.d)
        centers = [tag_center(detected[tag_id], camera_matrix, distortion) for tag_id in TAG_IDS]
        if any(center is None for center in centers):
            return
        try:
            camera = self.buffer.lookup_transform(
                WORLD, image.header.frame_id, Time.from_msg(image.header.stamp),
            ).transform
        except TransformException as error:
            self.get_logger().warning(str(error), throttle_duration_sec=5.0)
            return

        rotation = camera.rotation
        translation = camera.translation
        world_centers = Rotation.from_quat(
            [rotation.x, rotation.y, rotation.z, rotation.w],
        ).apply(centers) + [translation.x, translation.y, translation.z]
        baseline = world_centers[1] - world_centers[0]
        if np.linalg.norm(baseline[:2]) > TAG_WIDTH:
            self.publish_pose(image.header.stamp, world_centers.mean(axis=0), baseline)

    def publish_pose(self, stamp, center, baseline):
        """Report the midpoint with +X pointing from tag 2 toward tag 3."""
        half_yaw = math.atan2(baseline[1], baseline[0]) / 2.0
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = WORLD
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, center)
        pose.pose.orientation.z = math.sin(half_yaw)
        pose.pose.orientation.w = math.cos(half_yaw)
        self.publisher.publish(pose)

        transform = TransformStamped(header=pose.header, child_frame_id=PLATFORM)
        transform.transform.translation.x = pose.pose.position.x
        transform.transform.translation.y = pose.pose.position.y
        transform.transform.translation.z = pose.pose.position.z
        transform.transform.rotation = pose.pose.orientation
        self.broadcaster.sendTransform(transform)


def main(args=None):
    """Run the camera-based platform localizer."""
    try:
        with rclpy.init(args=args):
            rclpy.spin(PlatformLocalizer())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
