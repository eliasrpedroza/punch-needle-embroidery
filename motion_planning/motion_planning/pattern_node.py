"""
Publish the stitch pattern for the punch needle.

Builds a pattern with the pattern library (motion_planning/pattern.py) and
publishes it once, latched, so stitch_node receives it even if it starts
later.

PUBLISHERS:
    pattern (geometry_msgs/PoseArray): stitch pts in frame_id, in the order
        they are stitched. Each pose is one punch at position x, y in meters
        (z = 0), and a yaw equal to the dir of travel. The first pose is the start pt.
        For a closed shape the last pose repeats the first, to close the loop.
    pattern_marker (visualization_msgs/Marker): the pattern as a line, to see on RViz

PARAMETERS:
    shape (string): one of pattern.SHAPE_NAMES
    size (double): shape size in meters (see pattern.make_shape)
    center (double[2]): where the shape's center goes, in meters in frame_id
    rotation_deg (double): CCW rot of the shape, in degs
    stitch_length (double): largest distance between stitches, in meters
    corner_angle_deg (double): turns sharper than this are kept as stitch points
    frame_id (string): frame the pattern is expressed in
    max_gap (double): drawing pts farther apart than this start a new stroke, in meters
    simplify_tolerance (double): RDP tolerance for straightening pixel staircases, in meters
    min_stroke_length (double): drawing strokes shorter than this are dropped, in meters

SUBSCRIBERS:
    drawing_points (geometry_msgs/PoseArray): unordered skeleton pts of a drawing from
        the CV node, in meters in frame_id. Used when shape is 'drawing'.

SERVICES:
    select_pattern (rcl_interfaces/srv/SetParametersAtomically): called by the GUI
        to load a pattern. Takes pattern, size, center_x, center_y and rotation_deg
        (meters / degs), sets the matching params, and republishes the pattern.
"""

import math

from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from motion_planning.pattern import (
    as_stroke, make_shape, place, resample, SHAPE_NAMES, strokes_from_points,
    travel_directions
)
import numpy as np
from motion_planning_interfaces.srv import GetSkeleton
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker


def to_pose(x, y, heading):
    """
    Make a pose at (x, y, 0) whose yaw is the heading.

    :param x: x pos in m
    :param y: y pos in m
    :param heading: dir of travel in rads, from +x toward +y
    :return: geometry_msgs/Pose
    """
    # A pure rot by heading about z is the quaternion (0, 0, sin(h/2), cos(h/2))
    return Pose(
        position=Point(x=float(x), y=float(y), z=0.0),
        orientation=Quaternion(z=math.sin(heading / 2), w=math.cos(heading / 2)),
    )


def line_marker(poses):
    """
    Make an RViz line through the pattern's stitch pts.

    :param poses: geometry_msgs/PoseArray of the pattern
    :return: visualization_msgs/Marker in the same frame
    """
    marker = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, ns='pattern', id=0)
    marker.header = poses.header
    marker.pose.orientation.w = 1.0
    marker.scale.x = 0.001  # line width in meters
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.9, 0.2, 0.5, 1.0
    marker.points = [pose.position for pose in poses.poses]
    return marker


class PatternNode(Node):
    """Build a stitch pattern from parameters and publish it (latched)."""

    def __init__(self):
        """Declare params, create the pubs, pub the first pattern."""
        super().__init__('pattern_node')

        self.declare_parameter('shape', 'star')
        self.declare_parameter('size', 0.05)
        self.declare_parameter('center', [0.0, 0.0])
        self.declare_parameter('rotation_deg', 0.0)
        self.declare_parameter('stitch_length', 0.004)
        self.declare_parameter('corner_angle_deg', 30.0)
        self.declare_parameter('frame_id', 'platform')
        # bigger jumps between pts start a new stroke
        self.declare_parameter('max_gap', 0.004)
        # tolerance for pixel staircases
        self.declare_parameter('simplify_tolerance', 0.001)
        # drop specks shorter than this
        self.declare_parameter('min_stroke_length', 0.005)

        # Latched (transient local) so that late subscribers still get the last pattern.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pattern_pub = self.create_publisher(PoseArray, 'pattern', latched)
        self.marker_pub = self.create_publisher(Marker, 'pattern_marker', latched)
        # Latest drawing from the CV node (unordered pts in frame_id), none until it arrives
        self.drawing = None
        self.drawing_sub = self.create_subscription(
            PoseArray, 'drawing_points', self.drawing_cb, latched
        )
        # The GUI loads a pattern through this srv
        self.select_srv = self.create_service(
            SetParametersAtomically, 'select_pattern', self.select_pattern_cb
        )
        # Client to call the get_skeleton service and grab the poses from the CV pipeline
        self.get_skeleton_poses_cli = self.create_client(GetSkeleton, 'get_skeleton')

        self.publish_pattern()

    def request_skeleton(self):
        """Send request to the get_skeleton service."""
        req = GetSkeleton.Request()
        future = self.get_skeleton_poses_cli.call_async(req)
        future.add_done_callback(self.on_skeleton_response)

    def on_skeleton_response(self, future):
        """Handle the response from the service when gui approval complete."""
        try:
            res = future.result()
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')
            return

        if not res.success:
            self.get_logger().warn(f'Skeleton unsuccessful: {res.message}')
            return

        poses = res.poses.poses
        self.get_logger().info(f'Got {len(poses)} poses from skeleton.')
        self.drawing = poses

    def publish_pattern(self):
        """
        Build the pattern from the current parameters and publish it.

        :return: True if a pattern was published, False if the params were invalid
        """
        shape = self.get_parameter('shape').value
        size = self.get_parameter('size').value
        frame_id = self.get_parameter('frame_id').value

        try:
            if shape == 'drawing':
                points, closed = self.drawing_stitches()
            else:
                stroke, closed = make_shape(shape, size)
                stroke = place(
                    stroke,
                    center=self.get_parameter('center').value,
                    rotation_deg=self.get_parameter('rotation_deg').value,
                )
                points = resample(
                    as_stroke(stroke),
                    self.get_parameter('stitch_length').value,
                    corner_angle_deg=self.get_parameter('corner_angle_deg').value,
                    closed=closed,
                )
        except ValueError as error:
            self.get_logger().error(f'Pattern not published: {error}')
            return False
        if closed:
            # resample leaves out the loop's return to the start; add it back as the
            # last stitch, so the needle re-enters the first hole and closes the shape
            points = np.vstack((points, points[:1]))
        headings = travel_directions(points)

        poses = PoseArray()
        poses.header.frame_id = frame_id
        poses.header.stamp = self.get_clock().now().to_msg()
        poses.poses = [to_pose(x, y, h) for (x, y), h in zip(points, headings)]
        self.pattern_pub.publish(poses)
        self.marker_pub.publish(line_marker(poses))

        self.get_logger().info(f'Published {shape}: {len(points)} stitches in {frame_id}')
        return True

    def drawing_cb(self, msg):
        """
        Store the latest drawing pts, and republish if the drawing is selected.

        :param msg: geometry_msgs/PoseArray of unordered skeleton pts, in meters in frame_id
        """
        self.drawing = [(pose.position.x, pose.position.y) for pose in msg.poses]
        self.get_logger().info(f'Got a drawing with {len(self.drawing)} pts')
        if self.get_parameter('shape').value == 'drawing':
            self.publish_pattern()

    def drawing_stitches(self):
        """
        Turn the stored drawing pts into stitches along one continuous stroke.

        :return: (points, closed) of the single stroke
        :raises ValueError: if there is no drawing, nothing long enough to stitch,
            or more than one stroke (the needle can't jump without cutting the thread)
        """
        if not self.drawing:
            raise ValueError('no drawing received yet on drawing_points')
        strokes = strokes_from_points(
            self.drawing,
            self.get_parameter('stitch_length').value,
            self.get_parameter('max_gap').value,
            self.get_parameter('simplify_tolerance').value,
            min_length=self.get_parameter('min_stroke_length').value,
            corner_angle_deg=self.get_parameter('corner_angle_deg').value,
        )
        if not strokes:
            raise ValueError('the drawing has no stroke long enough to stitch')
        if len(strokes) > 1:
            raise ValueError(f'the drawing has {len(strokes)} separate strokes; '
                             'only one continuous stroke can be stitched')
        return strokes[0]

# BEGIN CITATION [4]
    def select_pattern_cb(self, request, response):
        """
        Set the pattern from the GUI's values and republish it.

        The GUI sends pattern, size, center_x, center_y and rotation_deg, with
        lengths already in meters. Any value it leaves out keeps its current value.

        :param request: rcl_interfaces/srv/SetParametersAtomically request
        :param response: rcl_interfaces/srv/SetParametersAtomically response
        :return: the response, with result.successful and result.reason filled in
        """
        # Parameter msgs -> plain python values, keyed by the GUI's names
        gui = {p.name: Parameter.from_parameter_msg(p).value for p in request.parameters}
        center = self.get_parameter('center').value
        rotation = self.get_parameter('rotation_deg').value

        shape = gui.get('pattern', self.get_parameter('shape').value)
        if shape not in SHAPE_NAMES + ('drawing',):
            response.result.successful = False
            response.result.reason = f'pattern_node cannot make "{shape}" yet'
            return response

        # Translate the GUI's names to this node's params, set them all or none
        result = self.set_parameters_atomically([
            Parameter('shape', value=shape),
            Parameter('size', value=float(gui.get('size', self.get_parameter('size').value))),
            Parameter('center', value=[float(gui.get('center_x', center[0])),
                                       float(gui.get('center_y', center[1]))]),
            Parameter('rotation_deg', value=float(gui.get('rotation_deg', rotation))),
        ])
        if result.successful and not self.publish_pattern():
            result.successful = False
            result.reason = 'Parameters set, but the pattern could not be built (see log)'
        response.result = result
        return response
# END CITATION [4]


def main(args=None):
    """Run the pattern node until it is shut down."""
    try:
        with rclpy.init(args=args):
            rclpy.spin(PatternNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
