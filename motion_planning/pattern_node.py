"""
Publish the stitch pattern for the punch needle.

Builds a pattern with the pattern library (motion_planning/pattern.py) and
publishes it once, latched, so stitch_node receives it even if it starts
later. NOTE -> For now the pattern is one of the generated shapes, chosen with
parameters.

PUBLISHERS:
    pattern (geometry_msgs/PoseArray): stitch pts in frame_id, in the order
        they are stitched. Each pose is one punch at position x, y in meters
        (z = 0), and a yaw equal to the dir of travel. The first pose is the start pt.
    pattern_marker (visualization_msgs/Marker): the pattern as a line, to see on RViz

PARAMETERS:
    shape (string): one of pattern.SHAPE_NAMES
    size (double): shape size in meters (see pattern.make_shape)
    center (double[2]): where the shape's center goes, in meters in frame_id
    rotation_deg (double): CCW rot of the shape, in degs
    stitch_length (double): largest distance between stitches, in meters
    corner_angle_deg (double): turns sharper than this are kept as stitch points
    frame_id (string): frame the pattern is expressed in
"""

import math

from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from motion_planning.pattern import as_stroke, make_shape, place, resample, travel_directions
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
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


def line_marker(poses, closed=False):
    """
    Make an RViz line through the pattern's stitch pts.

    :param poses: geometry_msgs/PoseArray of the pattern
    :param closed: True if the pattern is a loop so that the line is drawn back to start
    :return: visualization_msgs/Marker in the same frame
    """
    marker = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, ns='pattern', id=0)
    marker.header = poses.header
    marker.pose.orientation.w = 1.0
    marker.scale.x = 0.001  # line width in meters
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.9, 0.2, 0.5, 1.0
    marker.points = [pose.position for pose in poses.poses]
    if closed and marker.points:
        # also draw the closing segment
        marker.points.append(marker.points[0])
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

        # Latched (transient local) so that late subscribers still get the last pattern.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pattern_pub = self.create_publisher(PoseArray, 'pattern', latched)
        self.marker_pub = self.create_publisher(Marker, 'pattern_marker', latched)

        self.publish_pattern()

    def publish_pattern(self):
        """
        Build the pattern from the current parameters and publish it.

        :return: True if a pattern was published, False if the params were invalid
        """
        shape = self.get_parameter('shape').value
        size = self.get_parameter('size').value
        frame_id = self.get_parameter('frame_id').value

        try:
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
        headings = travel_directions(points)

        poses = PoseArray()
        poses.header.frame_id = frame_id
        poses.header.stamp = self.get_clock().now().to_msg()
        poses.poses = [to_pose(x, y, h) for (x, y), h in zip(points, headings)]
        self.pattern_pub.publish(poses)
        self.marker_pub.publish(line_marker(poses, closed))

        self.get_logger().info(f'Published {shape}: {len(points)} stitches in {frame_id}')
        return True


def main(args=None):
    """Run the pattern node until it is shut down."""
    try:
        with rclpy.init(args=args):
            rclpy.spin(PatternNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
