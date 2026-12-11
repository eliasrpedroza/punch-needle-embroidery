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

PARAMS:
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
    edge_margin (double): every stitch must stay this far inside fabric_bound, in meters

SUBSCRIBERS:
    fabric_bound (geometry_msgs/PolygonStamped): the fabric's corners from platform_node.
        A pattern with any stitch outside it (minus edge_margin) is refused.

CLIENTS:
    get_skeleton (motion_planning_interfaces/srv/GetSkeleton): asks the CV node for the
        approved drawing, as unordered skeleton pts in meters. Called when 'drawing' is selected.

SERVICES:
    select_pattern (rcl_interfaces/srv/SetParametersAtomically): called by the GUI
        to load a pattern. Takes pattern, size, center_x, center_y and rotation_deg
        (meters / degs), sets the matching params, and republishes the pattern.
        For pattern 'mouse' it also takes mouse_x and mouse_y (double arrays): the
        pts of a mouse drawing, in order, in meters in frame_id.
        If the new pattern can't be built, the params go back to the old ones.

"""

import math

from geometry_msgs.msg import Point
from geometry_msgs.msg import PolygonStamped
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import Quaternion
from motion_planning.pattern import as_stroke
from motion_planning.pattern import is_closed
from motion_planning.pattern import make_shape
from motion_planning.pattern import place
from motion_planning.pattern import resample
from motion_planning.pattern import SHAPE_NAMES
from motion_planning.pattern import simplify
from motion_planning.pattern import stroke_length
from motion_planning.pattern import strokes_from_points
from motion_planning.pattern import travel_directions
from motion_planning_interfaces.srv import GetSkeleton
import numpy as np
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy
from rclpy.qos import QoSProfile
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
        # keep every stitch this far inside the fabric's edge
        self.declare_parameter('edge_margin', 0.005)

        # Latched (transient local) so that late subscribers still get the last pattern.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pattern_pub = self.create_publisher(PoseArray, 'pattern', latched)
        self.marker_pub = self.create_publisher(Marker, 'pattern_marker', latched)
        # Latest drawing from the CV node (unordered pts in frame_id), none until it arrives
        self.drawing = None
        # Latest mouse drawing from the GUI (ordered pts in frame_id), none until one arrives
        self.mouse = None
        # Fabric box (x_min, x_max, y_min, y_max) from platform_node, none until it arrives
        self.bound = None
        # Why the last pattern could not be built, for the GUI
        self.last_error = ''
        self.bound_sub = self.create_subscription(
            PolygonStamped, 'fabric_bound', self.bound_cb, 10
        )
        # The GUI loads a pattern through this srv
        self.select_srv = self.create_service(
            SetParametersAtomically, 'select_pattern', self.select_pattern_cb
        )
        # Client to call the get_skeleton service and grab the poses from the CV pipeline.
        # Own callback group, so its reply can arrive while select_pattern_cb waits for it.
        self.get_skeleton_poses_cli = self.create_client(
            GetSkeleton, 'get_skeleton', callback_group=MutuallyExclusiveCallbackGroup()
        )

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
            if shape == 'drawing':
                points, closed = self.drawing_stitches()
            elif shape == 'mouse':
                points, closed = self.mouse_stitches()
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
            self.check_inside_fabric(points)
        except ValueError as error:
            self.last_error = str(error)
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

    def bound_cb(self, msg):
        """
        Keep the fabric's box from platform_node.

        :param msg: geometry_msgs/PolygonStamped of the fabric corners
        """
        if msg.header.frame_id != self.get_parameter('frame_id').value:
            self.get_logger().warning(
                f'fabric_bound is in {msg.header.frame_id}, not frame_id: not used', once=True
            )
            return
        xs = [pt.x for pt in msg.polygon.points]
        ys = [pt.y for pt in msg.polygon.points]
        self.bound = (min(xs), max(xs), min(ys), max(ys))

    def check_inside_fabric(self, points):
        """
        Make sure every stitch is on the fabric, kept at atleast edge_margin away from its edge.

        :param points: (M, 2) stitch pts in meters in frame_id
        :raises ValueError: if any stitch is outside, saying by how much
        """
        if self.bound is None:
            self.get_logger().warning(
                'No fabric_bound yet: pattern not checked against the fabric edge', once=True
            )
            return
        margin = self.get_parameter('edge_margin').value
        x_min, x_max, y_min, y_max = self.bound
        lo = np.array([x_min + margin, y_min + margin])
        hi = np.array([x_max - margin, y_max - margin])
        # how far each stitch sticks out past the allowed box (0 if inside)
        out = np.maximum(lo - points, 0.0) + np.maximum(points - hi, 0.0)
        if np.any(out > 1e-9):
            raise ValueError(
                f'pattern leaves the fabric by up to {out.max() * 1000:.1f} mm '
                f'(keep it {margin * 1000:.0f} mm inside the edge): '
                'make it smaller or move it'
            )

    def mouse_stitches(self):
        """
        Turn the stored mouse drawing into stitches (one stroke, already in order).

        :return: (points, closed) of the stroke
        :raises ValueError: if there is no mouse drawing or it is too short to stitch
        """
        if self.mouse is None or len(self.mouse) < 2:
            raise ValueError('no mouse drawing received yet')
        stroke = as_stroke(self.mouse)
        min_length = self.get_parameter('min_stroke_length').value
        if len(stroke) < 2 or stroke_length(stroke) < min_length:
            raise ValueError('the mouse drawing is too short to stitch')
        # Ends closer than max_gap -> treat it as a loop
        closed = is_closed(stroke, self.get_parameter('max_gap').value)
        stroke = simplify(stroke, self.get_parameter('simplify_tolerance').value, closed)
        points = resample(
            stroke,
            self.get_parameter('stitch_length').value,
            corner_angle_deg=self.get_parameter('corner_angle_deg').value,
            closed=closed,
        )
        return points, closed

    def drawing_stitches(self):
        """
        Turn the stored drawing pts into stitches along one continuous stroke.

        :return: (points, closed) of the single stroke
        :raises ValueError: if there is no drawing, nothing long enough to stitch,
            or more than one stroke (the needle can't jump without cutting the thread)
        """
        if not self.drawing:
            raise ValueError('no drawing received yet from get_skeleton')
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
            raise ValueError(
                f'the drawing has {len(strokes)} separate strokes; '
                'only one continuous stroke can be stitched'
            )
        return strokes[0]

    async def fetch_drawing(self):
        """
        Ask the CV node for the approved drawing and store its pts.

        :return: (True, '') if a drawing was stored, else (False, reason)
        """
        if not self.get_skeleton_poses_cli.service_is_ready():
            return False, 'get_skeleton service not available (is edge_extraction running?)'
        res = await self.get_skeleton_poses_cli.call_async(GetSkeleton.Request())
        if not res.success:
            return False, f'drawing not approved: {res.message}'
        old_drawing = self.drawing
        self.drawing = [(pose.position.x, pose.position.y) for pose in res.poses.poses]
        self.get_logger().info(f'Got a drawing with {len(self.drawing)} pts')
        try:
            # check it is stitchable and on the fabric before anything changes
            points, _ = self.drawing_stitches()
            self.check_inside_fabric(points)
        except ValueError as error:
            self.drawing = old_drawing
            return False, str(error)
        return True, ''

    # BEGIN CITATION [2e]
    async def select_pattern_cb(self, request, response):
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
        if shape not in SHAPE_NAMES + ('drawing', 'mouse'):
            response.result.successful = False
            response.result.reason = f'pattern_node cannot make "{shape}" yet'
            return response
        if shape == 'drawing':
            # Get a fresh drawing first, so a failed capture changes nothing
            ok, reason = await self.fetch_drawing()
            if not ok:
                response.result.successful = False
                response.result.reason = reason
                return response
        if shape == 'mouse':
            # Check the new mouse drawing first, so a bad one changes nothing
            old_mouse = self.mouse
            self.mouse = list(zip(gui.get('mouse_x', []), gui.get('mouse_y', [])))
            try:
                points, _ = self.mouse_stitches()
                self.check_inside_fabric(points)
            except ValueError as error:
                self.mouse = old_mouse
                response.result.successful = False
                response.result.reason = str(error)
                return response

        # Current params, to put back if the new pattern can't be built
        old = [
            Parameter('shape', value=self.get_parameter('shape').value),
            Parameter('size', value=float(self.get_parameter('size').value)),
            Parameter('center', value=[float(c) for c in center]),
            Parameter('rotation_deg', value=float(rotation)),
        ]

        # Translate the GUI's names to this node's params, set them all or none
        result = self.set_parameters_atomically(
            [
                Parameter('shape', value=shape),
                Parameter('size', value=float(gui.get('size', self.get_parameter('size').value))),
                Parameter(
                    'center',
                    value=[
                        float(gui.get('center_x', center[0])),
                        float(gui.get('center_y', center[1])),
                    ],
                ),
                Parameter('rotation_deg', value=float(gui.get('rotation_deg', rotation))),
            ]
        )
        if result.successful and not self.publish_pattern():
            # Nothing new was published, so the old pattern is still on /pattern:
            # put the params back to match it
            self.set_parameters_atomically(old)
            result.successful = False
            result.reason = self.last_error
        response.result = result
        return response


# END CITATION


def main(args=None):
    """Run the pattern node until it is shut down."""
    try:
        with rclpy.init(args=args):
            rclpy.spin(PatternNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
