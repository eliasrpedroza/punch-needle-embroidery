"""ROS node serving the ink-skeleton vision pipeline, with cv2 approval and live tuning."""
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_srvs.srv import Empty

from motion_planning_msgs.srv import GetSkeleton
from motion_planning.tuning import Tuner, VisionPipeline


# ai citation
@dataclass
class Job:
    """Handoff from service callback (executor thread) to GUI loop (main thread)."""
    kind: str
    frame: object = None
    header: object = None
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    status: str=''
    skeleton: object = None
# end citation


class EdgeExtract(Node):
    """Serves the get skeleton and tune sv services, runs cv pipeline."""

    def __init__(self):
        """docstring"""
        super().__init__('edge_extract')

        # Cv bridge to subscribe to realsense topics
        self.bridge = CvBridge()

        # Parameters
        self.declare_parameter('image_topic', 'roi_image')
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

        # Class attributes
        # ai citation
        share_dir = Path(get_package_share_directory('motion_planning'))
        self.config_path = share_dir / 'config' / 'tuning_params.toml'
        # end ai citation
        self.pipe = VisionPipeline(self.config_path, box_side_pix=box_side_pix)
        self.tuner = Tuner(self.pipe, image_path=share_dir / 'jpegs' / 'logo.jpeg', img_dir=share_dir / 'jpegs')

        # State shared among threads
        self.jobs = queue.Queue()
        self._lock = threading.Lock()
        self._latest_msg = None
        self._tuning = False

        self.mecbg = MutuallyExclusiveCallbackGroup()
        self.recbg = ReentrantCallbackGroup()
        
        # Subscribers
        # adjust this to match the posted projection image file
        self.create_subscription(Image, img_topic, self.image_callback, qos_profile_sensor_data, callback_group=self.mecbg)

        # Publishers

        # Services
        self._tune_cv_srv = self.create_service(Empty, 'tune_cv', self.tune_cv_callback, callback_group=self.recbg)
        self._get_skeleton_srv = self.create_service(GetSkeleton, 'get_skeleton', self.get_skeleton_callback, callback_group=self.recbg)

        # Clients?


    # executor thread callbacks
    # ai help for use of lock
    def image_callback(self, msg):
        """Keep the newest roi image."""
        with self._lock:
            self._latest_msg = msg

    def latest_frame(self):
        """Return the newest roi image in cv2 format using the bridge."""
        with self._lock:
            msg = self._latest_msg
        if msg is None:
            return None, None
        else:
            return self.bridge.imgmsg_to_cv2(msg, 'bgr8'), msg.header
    # end citation

    def get_skeleton_callback(self, request, response):
        """Queue a get skeleton job, wait for GUI thread to finish, then return approved mask."""
        response.success = False

        # handle state machine
        if self._tuning:
            response.message = 'tuning in progress'
            return response

        frame, header = self.latest_frame()
        if frame is None:
            response.message = 'no image recieved from topic yet'
            return response

        # initialize a job object
        job = Job('skeleton', frame, header)
        self.jobs.put(job)

        # timeout if job takes too long
        if not job.done.wait(self.approve_timeout):
            job.cancelled = True
            response.message = 'timed out'
            return response

        response.message = job.status
        if job.status == 'approved':
            response.success = True
            response.mask = self.bridge.cv2_to_imgmsg(job.skeleton, encoding='mono8')
            response.mask.header = job.header

        return response

    def tune_cv_callback(self, request, response):
        """Start the tuner on the latest frame, return immediately."""
        with self._lock:
            if self._tuning:
                self.get_logger().warn('ignoring tune_cv b/c already open')
                return response
            self._tuning = True
        frame, _ = self.latest_frame()
        job = Job('tune', frame)
        self.jobs.put(job)
        return response

    # main thread
    def gui_loop(self):
        """Run jobs in the job queue one at a time."""
        while rclpy.ok():
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if job.cancelled:
                job.done.set()
                continue

            try:
                if job.kind == 'tune':
                    self.run_tune(job)
                else:
                    self.run_skeleton(job)
            except Exception as e:
                self.get_logger().error(f'{job.kind} job failed with {e}')
                job.status = 'error'
            finally:
                if job.kind == 'tune':
                    with self._lock:
                        self._tuning = False
                job.done.set()

    def run_tune(self, job):
        """Open the tuner and save to TOML on 's' and reload on exit."""
        if self.get_parameter('tune_mode').value == 'edges':
            self.tuner.tune_edges(job.frame)
        else:
            self.tuner.tune_processing(job.frame)

    def run_skeleton(self, job):
        """Run the cv pipeline on the job frame, prompt user for approval."""
        roi, skel, _ = self.pipe.cv_pipeline(job.frame)
        job.skeleton = skel

        # confirm a path exists
        if cv2.countNonZero(skel) == 0:
            job.status = 'no stitch path'
            return

        job.status = self.tuner.approve_mask(roi, skel, timeout=self.approve_timeout)

   
    # def declare_int_slider(self, name, default, min, max, description, step=1):
    #     """Helper to create rqt_reconfigure sliders."""
    #     descriptor = ParameterDescriptor(description=description, 
    #                                      integer_range=[IntegerRange(from_value=min, to_value=max, step=step)])
    #     self.declare_parameter(name, default, descriptor)

    # def on_param_change(self, params):
    #     """Helper to update params when slider is moved in rqt_reconfigure."""
    #     overrides = {}
    #     for param in params:
    #         if hasattr(self, param.name):
    #             setattr(self, param.name, param.value)
    #         overrides[param.name] = param.value
    #         self.get_logger().info(f"Updated {param.name} to {param.value}")

    #     # Auto save
    #     if not self.loading_from_yaml:
    #         self.save_to_yaml(updated_overrides=overrides)

    # def load_from_yaml(self):
    #     """Manually loads yaml params."""
    #     # Assume yaml exists and params exist within yaml
    #     with open(self.yaml_path, 'r') as f:
    #         data = yaml.safe_load(f)

    #     ros_params = data.get(self.get_name(), {})

    # def save_to_yaml(self, updated_overrides=None):
    #     """Rewrite yaml with updated parameters."""
    #     # Save the current parameter dict before checking overrides
    #     param_dict = {name: param.value for name, param in self.parameters.items()}

    #     if updated_overrides is not None:
    #         param_dict.update(updated_overrides)

    #     yaml_format = {self.get_name(): {'ros_parameters': param_dict}}

    #     with open(self.yaml_path, 'w') as f:
    #         yaml.safe_dump(yaml_format, f, default_flow_style=False)

def main(args=None):
    """Spin on background thread and run cv2 in main thread."""
    try:
        with rclpy.init(args=args):
            node = EdgeExtract()
            executor = MultiThreadedExecutor(num_threads=4)
            executor.add_node(node)

            # define how it spins
            # ai citation
            def spin():
                try:
                    executor.spin()
                except ExternalShutdownException:
                    pass

            spin_thread = threading.Thread(target=spin, daemon=True)
            spin_thread.start()
            try:
                node.gui_loop()
            finally:
                executor.shutdown()
                spin_thread.join(timeout=2.0)

            # end citation

    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
