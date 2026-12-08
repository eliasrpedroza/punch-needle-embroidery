"""
Publish a star stitch pattern in the platform frame.

The pattern is a PoseArray in ``stitch_platform``, the frame published by
platform_localizer (origin at the midpoint of AprilTags 2 and 3, +X from tag 2
toward tag 3). Each pose is one needle puncture: position x, y on the fabric
(z = 0) and a pure yaw rotation ``th`` about +Z. The needle itself points down
(roll 180 deg), so stitch_node commands Rotation.from_euler('xyz', [180, 0, th]).

``th`` follows the heading rule from stitch_node: the needle's forward axis
(tool -Y) points along the direction of travel, th = atan2(dy, dx) - 90 deg.
At the first point the outgoing segment is used; at every other point the
segment arriving at it. The last pose repeats the first point to close the star.

PUBLISHERS:
    pattern (geometry_msgs/PoseArray): latched stitch points in stitch_platform
    pattern_marker (visualization_msgs/Marker): latched outline for RViz

PARAMETERS:
    star.center (double[2]): star center in stitch_platform [m]
    star.outer_radius (double): tip radius [m]
    star.inner_radius (double): notch radius [m]
    star.rotation_deg (double): direction of the first tip from the center [deg]
    star.start_vertex (int): corner to start at, 0..9 counted along the path
    star.clockwise (bool): stitching direction
    spacing (double): maximum distance between punctures [m]
"""
# Citation [7]: this whole file was written by Claude Opus 5.5 (Anthropic).

import math

from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker

FRAME = 'stitch_platform'
POINTS = 5


def wrap_deg(angle):
    """Wrap an angle to [-180, 180) degrees."""
    return (angle + 180.0) % 360.0 - 180.0


def star_corners(center, outer, inner, rotation_deg, clockwise):
    """Return the 10 alternating tip and notch corners of a star."""
    step = -180.0 / POINTS if clockwise else 180.0 / POINTS
    corners = []
    for k in range(2 * POINTS):
        angle = math.radians(rotation_deg + k * step)
        radius = outer if k % 2 == 0 else inner
        corners.append(np.asarray(center) + radius * np.array([math.cos(angle), math.sin(angle)]))
    return corners


def densify_closed(corners, spacing):
    """Resample a closed polygon so no gap exceeds spacing; keep every corner."""
    points = []
    for start, end in zip(corners, corners[1:] + corners[:1]):
        count = max(1, math.ceil(np.linalg.norm(end - start) / spacing - 1e-9))
        points.extend(start + (end - start) * i / count for i in range(count))
    points.append(corners[0])
    return points


def needle_yaws(points):
    """Needle yaw th [deg] at each point, aligned with the direction of travel."""
    yaws = []
    for i in range(len(points)):
        start, end = (points[0], points[1]) if i == 0 else (points[i - 1], points[i])
        dx, dy = end - start
        yaws.append(wrap_deg(math.degrees(math.atan2(dy, dx)) - 90.0))
    return yaws


def star_pattern(center, outer, inner, rotation_deg, start_vertex, clockwise, spacing):
    """Return [(x, y, th_deg)] for a closed star starting at the chosen corner."""
    corners = star_corners(center, outer, inner, rotation_deg, clockwise)
    start = start_vertex % len(corners)
    points = densify_closed(corners[start:] + corners[:start], spacing)
    return [(float(p[0]), float(p[1]), th) for p, th in zip(points, needle_yaws(points))]


class PatternNode(Node):
    """Publish the star pattern once, latched, for stitch_node."""

    def __init__(self):
        """Declare the star parameters and publish the pattern."""
        super().__init__('pattern_node')
        # Defaults reproduce the star checked on the real robot on 2026-12-07.
        center = self.declare_parameter('star.center', [-0.02017, -0.00967]).value
        outer = self.declare_parameter('star.outer_radius', 0.0475).value
        inner = self.declare_parameter('star.inner_radius', 0.0195).value
        rotation = self.declare_parameter('star.rotation_deg', 91.27).value
        start = self.declare_parameter('star.start_vertex', 3).value
        clockwise = self.declare_parameter('star.clockwise', True).value
        spacing = self.declare_parameter('spacing', 0.006).value
        if not 0.0 < inner < outer or spacing <= 0.0 or len(center) != 2:
            raise ValueError('Need 0 < inner_radius < outer_radius, spacing > 0, 2D center')

        self.pattern = star_pattern(center, outer, inner, rotation, start, clockwise, spacing)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pattern_pub = self.create_publisher(PoseArray, 'pattern', latched)
        self.marker_pub = self.create_publisher(Marker, 'pattern_marker', latched)
        self.publish()
        self.get_logger().info(
            f'Published a {len(self.pattern) - 1}-point star in {FRAME} '
            f'(start yaw {self.pattern[0][2]:.1f} deg)'
        )

    def publish(self):
        """Publish the pattern poses and an RViz outline."""
        stamp = self.get_clock().now().to_msg()
        poses = PoseArray()
        poses.header.frame_id = FRAME
        poses.header.stamp = stamp
        for x, y, th in self.pattern:
            half = math.radians(th) / 2.0
            poses.poses.append(Pose(
                position=Point(x=x, y=y, z=0.0),
                orientation=Quaternion(z=math.sin(half), w=math.cos(half)),
            ))
        self.pattern_pub.publish(poses)

        marker = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, ns='pattern', id=0)
        marker.header = poses.header
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.002
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.1, 0.3, 1.0, 1.0
        marker.points = [pose.position for pose in poses.poses]
        self.marker_pub.publish(marker)


def main(args=None):
    """Spin the pattern node so the latched pattern stays available."""
    try:
        with rclpy.init(args=args):
            rclpy.spin(PatternNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
