"""
Publish the calibrated camera TFs, and re-calibrate camera2 from AprilTags on request.

At startup it publishes the .calib files (easy_handeye2 format) in config/calib/ on /tf_static
(``ur7e_wrist_d435i.calib`` for ``tool0 -> camera_link`` and ``ur7e_scene_d435i.calib`` for
``base_link -> camera2_link``). When ``~/calibrate_scene`` is called with the arm at rest and
AprilTags 2 and 3 visible to both cameras, the 8 tag corners measured by the wrist camera (in
``base_link``) and by camera2 (in its optical frame) give ``base_link -> camera2_link`` by a
Kabsch fit; if the residual is small, the new TF is published and written to ``config/calib/``.

PUBLISHERS:
    /tf_static (tf2_msgs/msg/TFMessage): Static transforms ``tool0 -> camera_link`` and
        ``base_link -> camera2_link`` via StaticTransformBroadcaster.

SUBSCRIBERS:
    /camera/camera/color/image_raw (sensor_msgs/msg/Image): Wrist camera color images.
    /camera/camera/color/camera_info (sensor_msgs/msg/CameraInfo): Wrist camera intrinsics.
    /camera/camera2/color/image_raw (sensor_msgs/msg/Image): Scene camera color images.
    /camera/camera2/color/camera_info (sensor_msgs/msg/CameraInfo): Scene camera intrinsics.

SERVICES:
    ~/calibrate_scene (std_srvs/srv/Trigger): Re-fit ``base_link -> camera2_link`` from
        AprilTags 2 and 3, republish ``/tf_static``, and save ``ur7e_scene_d435i.calib``.

ROS PARAMETERS:
    use_wrist_tf (bool): Publish ``tool0 -> camera_link`` on startup (default True).
    use_scene_tf (bool): Publish ``base_link -> camera2_link`` on startup (default True).
"""

# BEGIN_CITATION [1b]
from pathlib import Path
import threading
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger
from tf2_ros import Buffer
from tf2_ros import StaticTransformBroadcaster
from tf2_ros import TransformException
from tf2_ros import TransformListener
import yaml

PACKAGE = 'motion_planning'
WRIST, SCENE = 'ur7e_wrist_d435i', 'ur7e_scene_d435i'
CAMERAS = {'wrist': '/camera/camera/color', 'scene': '/camera/camera2/color'}
TAG_IDS = (2, 3)
TAG_SIZE = 0.040  # m, black square edge
FRAMES = 30  # image pairs averaged per calibration
TIMEOUT = 30.0  # s
MAX_RESIDUAL_MM = 2.0  # mean corner residual above which the result is rejected


def to_matrix(tf):
    """Return the 4x4 matrix of a geometry_msgs Transform."""
    T = np.eye(4)
    r, t = tf.rotation, tf.translation
    T[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def kabsch(A, B):
    """Return R, t with B ~ R A + t (least squares, both Nx3)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ S @ U.T
    return R, cb - R @ ca


def source_calib_dir():
    """Return <workspace>/src/.../motion_planning/config/calib, or None if not found."""
    for parent in Path(get_package_share_directory(PACKAGE)).parents:
        if (parent / 'src').is_dir():
            for xml in (parent / 'src').rglob('package.xml'):
                if f'<name>{PACKAGE}</name>' in xml.read_text():
                    return xml.parent / 'config' / 'calib'
            return None
    return None


class CamCalibNode(Node):
    """Static camera TFs from config/calib, plus an AprilTag re-calibration of camera2."""

    def __init__(self):
        super().__init__('cam_calib_node')
        self.declare_parameter('use_wrist_tf', True)
        self.declare_parameter('use_scene_tf', True)

        # Static TFs. All of them go in one latched /tf_static message: always resend the set.
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self.calibs = {}  # name -> .calib dict
        self.static_tfs = {}  # child frame -> TransformStamped
        calib_dir = Path(get_package_share_directory(PACKAGE)) / 'config' / 'calib'
        # Load both files; the use_*_tf flags only decide what is published at startup.
        for name, arg in ((WRIST, 'use_wrist_tf'), (SCENE, 'use_scene_tf')):
            self.calibs[name] = yaml.safe_load((calib_dir / f'{name}.calib').read_text())
            if self.get_parameter(arg).value:
                tf = self.calib_tf(self.calibs[name])
                self.static_tfs[tf.child_frame_id] = tf
        self.static_broadcaster.sendTransform(list(self.static_tfs.values()))
        self.get_logger().info(
            'publishing '
            + ', '.join(
                f'{m.header.frame_id} -> {m.child_frame_id}' for m in self.static_tfs.values()
            )
        )

        # AprilTag detection, as in platform_node
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params
        )
        h = TAG_SIZE / 2
        self.tag_obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
        self.bridge = CvBridge()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

        # The service blocks while it collects frames, so the image callbacks run in another
        # callback group (MultiThreadedExecutor in main).
        self.images, self.intrinsics = {}, {}
        self.new_wrist_image = threading.Event()
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        images = MutuallyExclusiveCallbackGroup()
        for key, topic in CAMERAS.items():
            self.create_subscription(
                Image,
                f'{topic}/image_raw',
                lambda m, k=key: self.image_cb(k, m),
                latest,
                callback_group=images,
            )
            self.create_subscription(
                CameraInfo,
                f'{topic}/camera_info',
                lambda m, k=key: self.intrinsics.update({k: (np.reshape(m.k, (3, 3)), m.d)}),
                latest,
                callback_group=images,
            )
        self.create_service(
            Trigger,
            '~/calibrate_scene',
            self.calibrate_scene_cb,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def calib_tf(self, calib):
        """Return the TF of one .calib dict (parent frame as easy_handeye2 uses it)."""
        p, tf = calib['parameters'], calib['transform']
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = p[
            'robot_effector_frame'
            if p['calibration_type'] == 'eye_in_hand'
            else 'robot_base_frame'
        ]
        msg.child_frame_id = p['tracking_base_frame']
        for axis in 'xyz':
            setattr(msg.transform.translation, axis, float(tf['translation'][axis]))
        for axis in 'xyzw':
            setattr(msg.transform.rotation, axis, float(tf['rotation'][axis]))
        return msg

    def image_cb(self, key, msg):
        """Keep the latest image of each camera."""
        self.images[key] = msg
        if key == 'wrist':
            self.new_wrist_image.set()

    def tag_corners(self, key):
        """Return the 4 corners of each tag in TAG_IDS (8x3) in the camera frame, or None."""
        image = self.images.get(key)
        if image is None or key not in self.intrinsics:
            return None
        K, D = self.intrinsics[key]
        corners, ids, _ = self.detector.detectMarkers(self.bridge.imgmsg_to_cv2(image, 'mono8'))
        if ids is None or not all(i in ids.ravel() for i in TAG_IDS):
            return None
        found = dict(zip(ids.ravel(), corners))
        out = []
        for i in TAG_IDS:
            _, rvec, tvec = cv2.solvePnP(
                self.tag_obj,
                found[i].reshape(4, 2),
                K,
                np.asarray(D),
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            out.append((cv2.Rodrigues(rvec)[0] @ self.tag_obj.T).T + tvec.ravel())
        return np.vstack(out)

    def lookup(self, parent, child):
        """Return the latest parent <- child transform as a 4x4 matrix."""
        return to_matrix(
            self.buffer.lookup_transform(parent, child, Time(), Duration(seconds=1)).transform
        )

    def calibrate_scene_cb(self, request, response):
        """Run the camera2 calibration and report the result."""
        try:
            response.message, response.success = self.calibrate_scene(), True
            self.get_logger().info(response.message)
        except (RuntimeError, TransformException) as e:
            response.message, response.success = str(e), False
            self.get_logger().error(response.message)
        return response

    def calibrate_scene(self):
        """Fit base_link -> camera2_link to the tag corners; return a summary or raise."""
        p = self.calibs[SCENE]['parameters']
        in_base, in_cam2 = [], []
        end = time.monotonic() + TIMEOUT
        while len(in_base) < FRAMES and time.monotonic() < end:
            if not self.new_wrist_image.wait(timeout=1.0):
                continue
            self.new_wrist_image.clear()
            cw, cs = self.tag_corners('wrist'), self.tag_corners('scene')
            if cw is None or cs is None:
                continue
            T = self.lookup(p['robot_base_frame'], self.images['wrist'].header.frame_id)
            in_base.append((T[:3, :3] @ cw.T).T + T[:3, 3])
            in_cam2.append(cs)
        if len(in_base) < 5:
            raise RuntimeError(f'only {len(in_base)} frames with tags {TAG_IDS} in both cameras')

        A, B = np.mean(in_cam2, 0), np.mean(in_base, 0)  # camera2 optical, base_link
        R, t = kabsch(A, B)
        residual = np.linalg.norm((R @ A.T).T + t - B, axis=1) * 1000
        T_base_opt = np.eye(4)
        T_base_opt[:3, :3], T_base_opt[:3, 3] = R, t
        T_link_opt = self.lookup(p['tracking_base_frame'], self.images['scene'].header.frame_id)
        T_new = T_base_opt @ np.linalg.inv(T_link_opt)

        T_old = to_matrix(self.calib_tf(self.calibs[SCENE]).transform)
        turned = Rotation.from_matrix(T_old[:3, :3].T @ T_new[:3, :3]).magnitude()
        summary = (
            f'{len(in_base)} frames, residual {residual.mean():.1f} mean / '
            f'{residual.max():.1f} max mm, camera2 moved '
            f'{np.linalg.norm(T_new[:3, 3] - T_old[:3, 3]) * 1000:.1f} mm, '
            f'{np.degrees(turned):.2f} deg'
        )
        if residual.mean() > MAX_RESIDUAL_MM:
            raise RuntimeError(summary + ': residual too large, NOT applied')

        q = Rotation.from_matrix(T_new[:3, :3]).as_quat()
        calib = {
            'parameters': p,
            'transform': {
                'translation': dict(zip('xyz', map(float, T_new[:3, 3]))),
                'rotation': dict(zip('xyzw', map(float, q))),
            },
        }
        self.calibs[SCENE] = calib
        tf = self.calib_tf(calib)
        self.static_tfs[tf.child_frame_id] = tf
        self.static_broadcaster.sendTransform(list(self.static_tfs.values()))

        text = yaml.safe_dump(calib, sort_keys=False)
        save_dir = source_calib_dir()
        if save_dir is None:
            return f'{summary}; applied (live only), source config/calib not found:\n{text}'
        path = save_dir / f'{SCENE}.calib'
        path.write_text(text)
        return f'{summary}; applied, saved {path} (git diff, commit, rebuild)'


def main(args=None):
    """Run the camera calibration node."""
    try:
        with rclpy.init(args=args):
            executor = MultiThreadedExecutor()
            executor.add_node(CamCalibNode())
            executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


# END_CITATION
