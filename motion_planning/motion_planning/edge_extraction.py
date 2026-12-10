"""ROS node serving the ink-skeleton vision pipeline, with cv2 approval and live tuning."""
from pathlib import Path
import numpy as np

import cv2
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, PolygonStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_srvs.srv import Empty

from motion_planning_msgs.srv import GetSkeleton
from motion_planning.tuning import Tuner, VisionPipeline


class EdgeExtract(Node):
    """Serves the get skeleton and tune sv services, runs cv pipeline."""

    def __init__(self):
        """docstring"""
        super().__init__('edge_extract')

        # Cv bridge to subscribe to realsense topics
        self.bridge = CvBridge()

        # Parameters
        self.declare_parameter('image_topic', 'fabric_topdown')
        self.declare_parameter('box_length', 0.20) # meters
        self.declare_parameter('stitch_length', 0.006) # meters
        self.declare_parameter('pix_per_stitch', 5)
        self.declare_parameter('approval_timeout', 120.0)
        self.declare_parameter('tune_mode', 'process')

        img_topic = self.get_parameter('image_topic').value
        box_side_pix = round(self.get_parameter('box_length').value
                             * self.get_parameter('pix_per_stitch').value
                             / self.get_parameter('stitch_length').value)

        self.approve_timeout = self.get_parameter('approval_timeout').value
        self.mode = self.get_parameter('tune_mode').value

        # Class attributes
        # ai citation
        share_dir = Path(get_package_share_directory('motion_planning'))
        self.config_path = share_dir / 'config' / 'tuning_params.toml'
        # end ai citation
        self.pipe = VisionPipeline(self.config_path, box_side_pix=box_side_pix)
        self.tuner = Tuner(self.pipe, image_path=share_dir / 'jpegs' / 'logo.jpeg', img_dir=share_dir / 'jpegs', should_stop=lambda: not rclpy.ok())
        self._latest_msg = None
        self._tuning = False

        self.mecbg = MutuallyExclusiveCallbackGroup()
        
        # Subscribers
        # adjust this to match the posted projection image file
        self.create_subscription(Image, img_topic, self.image_callback, qos_profile_sensor_data, callback_group=self.mecbg)
        self.create_subscription(PolygonStamped, 'fabric_bound', 10)
        # Publishers

        # Services
        self._tune_cv_srv = self.create_service(Empty, 'tune_cv', self.tune_cv_callback, callback_group=self.mecbg)
        self._get_skeleton_srv = self.create_service(GetSkeleton, 'get_skeleton', self.get_skeleton_callback, callback_group=self.mecbg)

        # Clients?


    def image_callback(self, msg):
        """Keep the newest roi image."""
        self._latest_msg = msg

    def skeleton_to_poses(self, skel, header) -> PoseArray:
        """Convert skeleton to a pose array, order does not matter yet."""
        pose_array = PoseArray()
        pose_array.header = header

        coords = cv2.findNonZero(skel)
        if coords is None:
            return pose_array

        pts = coords.reshape(-1,2)

        for x, y in pts:
            pose = Pose()
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = 0.0
            pose.orientation.w = 1.0
            pose_array.poses.append(pose)

        return pose_array

    def get_skeleton_callback(self, request, response):
        """Run pipeline on newest roi, wait for GUI, then return approved mask."""
        msg = self._latest_msg
        if msg is None:
            response.message = "no image recieved yet"
            return response

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            roi, skel, _ = self.pipe.cv_pipeline(frame)
            if cv2.countNonZero(skel) == 0:
                response.message = 'no path found'
                return response
            status = self.tuner.approve_mask(roi, skel, timeout=self.approve_timeout)
        except Exception as e:
            self.get_logger().error('get skeleton failed')
            response.message = f'error: {e}'
            return response

        response.message = status
        if status == 'approved':
            response.success = True
            response.poses = self.skeleton_to_poses(skel, msg.header)

        return response

    def tune_cv_callback(self, request, response):
        """Start the tuner on the latest frame, return immediately."""
        try:
            msg = self._latest_msg
            if msg is None:
                frame = None
            else:
                frame = self.bridge.cv2_to_imgmsg(msg, 'bgr8')

            if self.mode == 'edge':
                self.tuner.tune_edges(frame)
            else:
                self.tuner.tune_processing(frame)
        except Exception as e:
            self.get_logger().error('tune_cv failed')

        return response


def main(args=None):
    """Spin on background thread and run cv2 in main thread."""
    try:
        with rclpy.init(args=args):
            node = EdgeExtract()
            rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
