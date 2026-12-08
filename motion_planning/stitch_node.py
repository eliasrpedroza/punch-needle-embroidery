# ChatGPT Reviewed this code [1d]
from collections import deque
import math

from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Quaternion
from motion_planning.motion_planning_interface import MotionPlanningInterface
from moveit_msgs.msg import MoveItErrorCodes
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import Float64
from std_srvs.srv import Empty
import numpy as np
import tf2_ros
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation
from action_msgs.srv import CancelGoal
from ur_msgs.action import FollowJointTrajectoryUntil

UR_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


# Begin Citation [7]
def wrap_deg(angle):
    """Wrap an angle to [-180, 180) degrees."""
    return (angle + 180.0) % 360.0 - 180.0


def needle_quat(th):
    """Needle pointing straight down (roll 180 deg) with yaw th [deg] about world Z."""
    quat = Rotation.from_euler('xyz', [180, 0, th], degrees=True).as_quat()
    return Quaternion(x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3]))


def needle_yaw(T):
    """Yaw th [deg] of a downward needle pose, the inverse of needle_quat."""
    forward = T[:3, :3] @ np.array([0.0, -1.0, 0.0])
    return wrap_deg(math.degrees(math.atan2(forward[1], forward[0])) - 90.0)
# End Citation [7]


class Stitch(Node):
    """Perform stitching node."""

    def __init__(self):
        super().__init__('stitch_node')

        # Subscribers --------------------------------------
        #pattern

        # Services -----------------------------------------
        self.setup_srv = self.create_service(Empty, 'setup', self.setup_cb)
        self.test_srv = self.create_service(Empty, 'test', self.test_cb)
        self.single_stitch_srv = self.create_service(Empty, 'single_stitch', self.single_stitch_cb)
        self.stitch_pattern_srv = self.create_service(Empty, 'stitch_pattern', self.stitch_pattern_cb)
        self.stitch_drawing_srv = self.create_service(Empty, 'stitch_drawing', self.stitch_drawing_cb)
        self.reset_srv = self.create_service(Empty, 'reset', self.reset_cb)
        # Begin Citation [7]
        # Own callback group so it runs while /stitch_drawing is in progress
        self.stop_srv = self.create_service(
            Empty, 'stop', self.stop_cb, callback_group=MutuallyExclusiveCallbackGroup()
        )

        # Pattern (stitch_platform frame) and live platform pose (world) -------
        # Own callback groups: a running service holds the default group until it returns
        self.pattern = None  # [(x, y, th_deg)] in stitch_platform
        self.platform_samples = deque(maxlen=30)  # (time_s, x, y, yaw_deg) in world
        self.platform_used = None  # np.array([x, y, yaw_deg]) used for the last stitch
        self.next_index = None  # next pattern point for /stitch_drawing
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            PoseArray, 'pattern', self.pattern_cb, latched,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        self.create_subscription(
            PoseStamped, 'platform_pose', self.platform_cb, 10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        # Manual fabric height that works during a run (parameter services are
        # blocked while a stitching service is running)
        self.create_subscription(
            Float64, 'fabric_z', self.fabric_z_cb, 10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        # End Citation [7]

        # Clients -----------------------------------------


        # Parameters ---------------------------------------
        self.declare_parameter('needle_offset', [0., 0., 0.113866])
        self.declare_parameter('stitch_depth', 0.034)
        self.declare_parameter('stitch_clearance', 0.005)
        self.declare_parameter('travel_clearance', 0.02)
        self.declare_parameter('stitch_length', 0.006)

        self.declare_parameter('stitch_origin', [0.2, 0.2, 0.0])
        # Begin Citation [8]
        self.probe_origin = self.declare_parameter(
            'probe_origin', [0.032794, 0.363868, 0.184945]
        ).value
        if len(self.probe_origin) != 3 or not np.all(np.isfinite(self.probe_origin)):
            raise ValueError('probe_origin must be three finite world coordinates in meters')
        # End Citation [8]

        self.needle_offset = self.get_parameter('needle_offset').value
        self.stitch_depth = self.get_parameter('stitch_depth').value
        self.stitch_clearance = self.get_parameter('stitch_clearance').value
        self.travel_clearance = self.get_parameter('travel_clearance').value
        self.stitch_length = self.get_parameter('stitch_length').value

        # Begin Citation [7]
        # Pattern mode: /setup probes and pierces the first pattern point,
        # /stitch_drawing stitches the rest, re-reading the platform pose each stitch
        self.use_pattern = self.declare_parameter('use_pattern', False).value
        # How far below probe_origin's Z estimate the contact probe may go
        self.probe_max_depth = self.declare_parameter(
            'probe_max_depth', self.stitch_depth / 3
        ).value
        # Manual fabric height in world [m]. 0 = measure it with the contact probe.
        # When set, /setup skips the probe; changing it applies to the next move.
        self.fabric_z_override = self.declare_parameter('fabric_z', 0.0).value
        self.add_on_set_parameters_callback(self.on_set_parameters)
        self.platform_max_age = self.declare_parameter('platform.max_age', 1.0).value
        self.platform_min_samples = self.declare_parameter('platform.min_samples', 3).value
        # Larger changes between two stitches are treated as a bad detection
        self.platform_max_jump = self.declare_parameter('platform.max_jump', 0.02).value
        self.platform_max_jump_deg = self.declare_parameter('platform.max_jump_deg', 10.0).value
        # Needle turns: split into steps, lift the needle first for large turns
        self.turn_step = self.declare_parameter('turn.step_deg', 8.0).value
        self.turn_lift_angle = self.declare_parameter('turn.lift_angle_deg', 99.0).value
        # 0: turn at hover height. Lifting high pulls finished stitches out with the yarn
        self.turn_lift = self.declare_parameter('turn.lift', 0.0).value
        # End Citation [7]

        self.stitch_origin = self.get_parameter('stitch_origin').value

        group = self.declare_parameter('group_name', 'ur_manipulator').value
        frame = self.declare_parameter('base_frame', 'base_link').value

        self.mpi = MotionPlanningInterface(self, group, frame, use_planning_scene=False)
        self.planner = self.mpi.planner
        self.gripper = self.mpi.gripper

        # Allows us to use different tools as EE frames for planning motion
        self.planner.tool_offsets['needle'] = self.needle_offset

        self.pattern_traj = None
        self.fabric_calibrated = False
        self.stop_requested = False

        # Start and end pose: UR's test_configuration rounded to 90 deg, elbow up, tool down
        positions = self.declare_parameter(
            'ready_joints', [1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
        ).value
        self.ready = dict(zip(UR_JOINTS, positions))

        # TF -----------------------------------------------
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

        self.T_world_frameedge = None
        self.T_world_stitchorigin = None

        self.T_gripper_needle = np.array([
            [1, 0, 0, self.needle_offset[0]],
            [0, 1, 0, self.needle_offset[1]],
            [0, 0, 1, self.needle_offset[2]],
            [0, 0, 0, 1]
        ])

        self.T_frameedge_stitchorigin = np.array([
            [1., 0., 0., self.stitch_origin[0]],
            [0., 1., 0., self.stitch_origin[1]],
            [0., 0., 1., self.stitch_origin[2]],
            [0., 0., 0., 1.]
        ])

    # TF Helper Functions -----------------------------

    # Begin Citation [1a]
    def lookup_T(self, parent, child):
        """Return homogeneous transformation matrix between two frames."""

        try:
            tf = self.buffer.lookup_transform(
                parent, child, rclpy.time.Time()
            ).transform

        except tf2_ros.TransformException as e:
            self.get_logger().error(
                f'TF lookup failed: {parent} to {child}: {e}'
            )
            raise

        T = np.eye(4)

        T[:3, 3] = [
            tf.translation.x,
            tf.translation.y,
            tf.translation.z
        ]

        T[:3, :3] = Rotation.from_quat([
            tf.rotation.x,
            tf.rotation.y,
            tf.rotation.z,
            tf.rotation.w
        ]).as_matrix()

        return T
    # End Citation [1a]

    def get_needleTF(self):
        T_world_gripper = self.lookup_T('world', 'gripper_tcp')
        return T_world_gripper @ self.T_gripper_needle

    def get_originTF(self):
        if self.T_world_stitchorigin is None:
            raise RuntimeError('Stitch origin has not been localized')

        return self.T_world_stitchorigin

    # CB and Helpers -----------------------------------------------

    # Begin Citation [7]
    def pattern_cb(self, msg):
        """Store the pattern as [(x, y, th_deg)] in stitch_platform."""
        if msg.header.frame_id != 'stitch_platform':
            self.get_logger().error(f'Ignoring pattern in frame {msg.header.frame_id!r}')
            return
        self.pattern = [
            (p.position.x, p.position.y,
             math.degrees(2.0 * math.atan2(p.orientation.z, p.orientation.w)))
            for p in msg.poses
        ]
        self.get_logger().info(f'Received a pattern with {len(self.pattern)} points')

    def set_fabric_z(self, z):
        """Use z [m] as the fabric height from now on; 0 switches back to probing."""
        if z != 0.0 and not 0.05 < z < 0.5:
            self.get_logger().error(f'Ignoring fabric_z {z} m: expected 0 (probe) or 0.05..0.5 m')
            return False
        self.fabric_z_override = z
        if z == 0.0:
            self.get_logger().info('fabric_z cleared: /setup will probe the fabric')
            return True
        if self.T_world_stitchorigin is not None:
            self.T_world_stitchorigin[2, 3] = z
        self.get_logger().info(f'Fabric height set to world Z {z * 1000:.1f} mm')
        return True

    def on_set_parameters(self, params):
        """Apply `ros2 param set /stitch_node fabric_z <m>` (works while the node is idle)."""
        for param in params:
            if param.name == 'fabric_z' and not self.set_fabric_z(float(param.value)):
                return SetParametersResult(successful=False, reason='fabric_z out of range')
        return SetParametersResult(successful=True)

    def fabric_z_cb(self, msg):
        """Apply a fabric height published on /fabric_z (works during a run)."""
        self.set_fabric_z(float(msg.data))

    async def lift_needle_clear(self, fabric_z):
        """Lift the needle straight up if it is below fabric_z + travel_clearance."""
        world_needleTF = self.get_needleTF()
        safe_z = fabric_z + self.travel_clearance
        if world_needleTF[2, 3] >= safe_z:
            return
        self.get_logger().info(
            f'Needle tip at Z {world_needleTF[2, 3] * 1000:.1f} mm, '
            f'lifting straight up to {safe_z * 1000:.1f} mm first'
        )
        quat = Rotation.from_matrix(world_needleTF[:3, :3]).as_quat()
        await self.planner.plan_cartesian(
            [Pose(position=Point(x=world_needleTF[0, 3], y=world_needleTF[1, 3], z=safe_z))],
            orientation=Quaternion(x=float(quat[0]), y=float(quat[1]),
                                   z=float(quat[2]), w=float(quat[3])),
            max_velocity_scaling_factor=0.02, max_acceleration_scaling_factor=0.02,
            tool='needle', execute=True,
        )

    def platform_cb(self, msg):
        """Keep recent platform poses from platform_localizer (camera2)."""
        q = msg.pose.orientation
        self.platform_samples.append((
            self.get_clock().now().nanoseconds * 1e-9,
            msg.pose.position.x, msg.pose.position.y,
            math.degrees(2.0 * math.atan2(q.z, q.w)),
        ))

    def platform_pose(self, require_fresh=True):
        """
        Return the platform as np.array([x, y, yaw_deg]) in world.

        Median of the poses received within platform.max_age. When the tags are
        hidden (e.g. by the arm) and require_fresh is False, reuse the last pose.
        """
        now = self.get_clock().now().nanoseconds * 1e-9
        recent = [s for s in self.platform_samples if now - s[0] <= self.platform_max_age]
        if len(recent) < self.platform_min_samples:
            if require_fresh or self.platform_used is None:
                raise RuntimeError(
                    'No fresh platform pose on /platform_pose '
                    '(is platform_localizer running, and can camera2 see tags 2 and 3?)'
                )
            self.get_logger().warning('Platform tags not seen recently, reusing the last pose')
            return self.platform_used
        yaws = np.radians([s[3] for s in recent])
        return np.array([
            np.median([s[1] for s in recent]),
            np.median([s[2] for s in recent]),
            math.degrees(math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws)))),
        ])

    def accept_platform(self, platform):
        """Record the platform pose for this stitch; refuse implausible jumps."""
        if self.platform_used is not None:
            shift = np.linalg.norm(platform[:2] - self.platform_used[:2])
            turn = abs(wrap_deg(platform[2] - self.platform_used[2]))
            if shift > self.platform_max_jump or turn > self.platform_max_jump_deg:
                raise RuntimeError(
                    f'Platform pose jumped {shift * 1000:.1f} mm / {turn:.1f} deg '
                    'since the last stitch'
                )
            if shift > 0.001 or turn > 0.5:
                self.get_logger().info(
                    f'Platform moved {shift * 1000:.1f} mm / {turn:.1f} deg, following it'
                )
        self.platform_used = platform

    def pattern_to_world(self, index, platform):
        """Return (x, y, th_deg) in world for pattern point index on the given platform."""
        px, py, th = self.pattern[index]
        c, s = math.cos(math.radians(platform[2])), math.sin(math.radians(platform[2]))
        return (
            float(platform[0] + c * px - s * py),
            float(platform[1] + s * px + c * py),
            wrap_deg(th + platform[2]),
        )

    async def turn_needle(self, x, y, z, from_yaw, to_yaw):
        """
        Turn the needle about its own vertical axis at (x, y, z).

        Tries the short way first, then the long way: the short way can run
        wrist_3 into its +-180 deg limit. Turns of turn.lift_angle_deg or more
        are made with the needle lifted by turn.lift. The turn is split into
        steps of at most turn.step_deg so the planner keeps the chosen direction.
        """
        short = wrap_deg(to_yaw - from_yaw)
        if abs(short) < 0.5:
            return
        for sweep in (short, short - math.copysign(360.0, short)):
            lift = self.turn_lift if abs(sweep) >= self.turn_lift_angle else 0.0
            count = max(1, math.ceil(abs(sweep) / self.turn_step))
            poses = [
                Pose(position=Point(x=x, y=y, z=z + lift),
                     orientation=needle_quat(from_yaw + sweep * i / count))
                for i in range(0 if lift else 1, count + 1)
            ]
            if lift:
                poses.append(Pose(position=Point(x=x, y=y, z=z), orientation=needle_quat(to_yaw)))
            plan, _ = await self.planner.plan_cartesian(
                poses, max_step=0.004, revolute_jump_threshold=0.25,
                max_velocity_scaling_factor=0.05, max_acceleration_scaling_factor=0.05,
                tool='needle', execute=False,
            )
            if plan.error_code.val == MoveItErrorCodes.SUCCESS and plan.fraction >= 1.0:
                self.get_logger().info(
                    f'Turning needle {sweep:+.1f} deg' + (' (lifted)' if lift else '')
                )
                await self.planner.exec_plan(plan.solution)
                return
            self.get_logger().warning(
                f'Needle turn {sweep:+.1f} deg does not plan (fraction {plan.fraction:.2f})'
            )
        raise RuntimeError(f'Cannot turn the needle from {from_yaw:.1f} to {to_yaw:.1f} deg')
    # End Citation [7]

    async def stitch(self, x, y, th, end=False):
        if self.fabric_calibrated:
            world_stitchoriginTF = self.get_originTF()

            # Get current XY location
            world_needleTF = self.get_needleTF()
            currentx = world_needleTF[0,3]
            currenty = world_needleTF[1,3]

            # Get current orientation
            quat = Rotation.from_matrix(world_needleTF[:3, :3]).as_quat()

            current_orientation = Quaternion(x=float(quat[0]),y=float(quat[1]),z=float(quat[2]),w=float(quat[3]))

            nextx = x
            nexty = y

            self.get_logger().info('entering single stitch')

            # 0. Bring needle above fabric ----------------------------------------
            fabric_stich_pose = Point(
                x=currentx, y=currenty, z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_stich_pose)], orientation=current_orientation, 
                max_velocity_scaling_factor=0.02, max_acceleration_scaling_factor=0.02, tool = "needle", execute=True
            )

            # Begin Citation [7]
            # 1. Reorient needle about its own axis --------------------------------
            new_orientation = needle_quat(th)
            await self.turn_needle(
                currentx, currenty, world_stitchoriginTF[2,3] + self.stitch_clearance,
                needle_yaw(world_needleTF), th,
            )
            # End Citation [7]
            # 2. Move to next XY position ----------------------------------------
            forward_fabric_stich_pose = Point(
                x=nextx, y=nexty, z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=forward_fabric_stich_pose)], orientation=new_orientation, 
                max_velocity_scaling_factor=0.1, max_acceleration_scaling_factor=0.1, tool = "needle", execute=True
            )

            # 3. Pierce ----------------------------------------------------------
            fabric_pierce_pose = Point(
                x=nextx, y=nexty, z=world_stitchoriginTF[2,3] - self.stitch_depth
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_pierce_pose)], orientation=new_orientation, 
                max_velocity_scaling_factor=0.05, max_acceleration_scaling_factor=0.05, tool = "needle", execute=True
            )

            if end:
                fabric_end_pose = Point(
                    x=nextx, y=nexty, z=world_stitchoriginTF[2,3] +self.stitch_clearance
                )
                await self.planner.plan_cartesian(
                    [Pose(position=fabric_end_pose)], orientation=new_orientation, 
                    max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
                )



        return 

    # Begin Citation [7]
    async def fabric_z_calibration(self, x=None, y=None, th=0.0):
        """
        Probe the fabric straight down at (x, y) in world with needle yaw th [deg].

        Defaults to probe_origin's X, Y. probe_origin's Z is the fabric height estimate.
        If the fabric_z parameter is set, that height is used and the probe is skipped.
        """
        manual = self.fabric_z_override > 0.0
        z = float(self.fabric_z_override if manual else self.probe_origin[2])
        if x is None or y is None:
            x, y = map(float, self.probe_origin[:2])

        orientation = needle_quat(th)

        # A needle left in the fabric must come out straight before any other move
        await self.lift_needle_clear(z)

        self.T_world_stitchorigin = np.eye(4)
        self.T_world_stitchorigin[:3, 3] = [x, y, z]
    # End Citation [7]

        # 0. Start from the ready pose --------------------------------------------
        await self.planner.plan_joint_goal(self.ready, execute=True)

        # 1. Move NEEDLE directly above stitch origin (0.1m above) ----------------
        above_fabric_pose = Point(x=x, y=y, z=z + 0.1)

        await self.planner.plan_pose_goal(
            above_fabric_pose, orientation=orientation,
            max_velocity_scaling_factor=0.2, max_acceleration_scaling_factor=0.2,
            tool='needle', execute=True
        )

        # 2. Move NEEDLE down to estimated fabric height + travel clearance -----
        pre_fabric_contact_pose = Point(x=x, y=y, z=z + self.travel_clearance)

        await self.planner.plan_cartesian(
            [Pose(position=pre_fabric_contact_pose)],orientation=orientation,
            max_velocity_scaling_factor=0.05, max_acceleration_scaling_factor=0.05,
            tool='needle', execute=True
        )

        # Begin Citation [7]
        if manual:
            self.get_logger().info(f'Using fabric_z {z * 1000:.1f} mm, skipping the contact probe')
            return True
        # End Citation [7]

        # 3. Move NEEDLE down to estimated fabric height - stitch depth --------
        # Trajectory will stop once needle contacts fabric
        fabric_contact_pose = Point(x=x, y=y, z=z - self.probe_max_depth)  # Citation [7]

        contact_result = await self.planner.plan_until_contact(
            [Pose(position=fabric_contact_pose)], orientation=orientation,
            max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01,
            tool='needle',execute=True
        )

        if contact_result.until_condition_result == FollowJointTrajectoryUntil.Result.TRIGGERED:
            # Get current pose of needle
            world_needleTF = self.get_needleTF()

            # Update fabric height
            self.T_world_stitchorigin[2, 3] = world_needleTF[2, 3]
            return True

        else:
            self.get_logger().error('Fabric contact not detected')
            return False
      

    async def initial_stitch(self, th=0.0):
        self.get_logger().info('entering initial stitch')
        if not self.fabric_calibrated:
            raise RuntimeError('Fabric has not been calibrated')

        world_stitchoriginTF = self.get_originTF()

        # 0. Pierce the fabric CARTESIAN PLANNING --------------------------------
        fabric_pierce_pose = Point(
            x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3] - self.stitch_depth
        )
        await self.planner.plan_cartesian(
            [Pose(position=fabric_pierce_pose)], orientation=needle_quat(th),  # Citation [7]
            max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
        )
        self.get_logger().info('Initial stitch pierced')
        return

    async def test_cb(self, request, response):
        # world_needleTF = self.get_needleTF()

        # x, y, z = map(float, world_needleTF[:3, 3])

        # self.get_logger().info(f'Needle XYZ: {x:.6f}, {y:.6f}, {z:.6f}')

        self.fabric_calibrated = await self.fabric_z_calibration()
        
        if self.fabric_calibrated:
            self.get_logger().info(f'fabric z calibrated')
            await self.initial_stitch()

        return response
    
    async def setup_cb(self, request, response):
        # Begin Citation [7]
        if self.use_pattern:
            try:
                await self.setup_pattern()
            except (RuntimeError, tf2_ros.TransformException) as error:
                self.get_logger().error(f'Pattern setup stopped: {error}')
            return response
        # End Citation [7]

        self.fabric_calibrated = await self.fabric_z_calibration()

        if self.fabric_calibrated:
            await self.initial_stitch()

        return response

    # Begin Citation [7]
    async def setup_pattern(self):
        """Probe the fabric at the first pattern point and pierce it."""
        self.fabric_calibrated = False
        self.next_index = None
        if not self.pattern:
            raise RuntimeError('No pattern received on /pattern (is pattern_node running?)')
        self.platform_used = None
        platform = self.platform_pose(require_fresh=True)
        self.accept_platform(platform)
        x, y, th = self.pattern_to_world(0, platform)
        self.get_logger().info(
            f'Platform at ({platform[0] * 1000:.1f}, {platform[1] * 1000:.1f}) mm, '
            f'yaw {platform[2]:.1f} deg. Probing the first pattern point '
            f'({x * 1000:.1f}, {y * 1000:.1f}) mm, needle yaw {th:.1f} deg'
        )
        self.fabric_calibrated = await self.fabric_z_calibration(x, y, th)
        if not self.fabric_calibrated:
            return
        self.get_logger().info(f'Fabric at world Z {self.T_world_stitchorigin[2, 3] * 1000:.1f} mm')
        await self.initial_stitch(th)
        self.next_index = 1
        self.get_logger().info(
            f'Stitch 1/{len(self.pattern)} done. Pull the thread through, '
            'then call /stitch_drawing'
        )
    # End Citation [7]

        
    async def single_stitch_cb(self, request, response):

        world_stitchoriginTF = self.get_originTF()
        x=world_stitchoriginTF[0,3]
        y=world_stitchoriginTF[1,3]+self.stitch_length
        th=0.0

        await self.stitch(x, y, th, end=True)

        return response
        
    async def stitch_pattern_cb(self, request, response):

        # TODO temporary pattern trajectory until pattern node is made

        #STRAIGHT LINE TEMP PATTERN
        world_stitchoriginTF = self.get_originTF()
        x = world_stitchoriginTF[0,3]
        y = world_stitchoriginTF[1,3]
        th = 0.0
        temp_pattern = []
        for i in range(10):
            temp_pattern.append(y+(self.stitch_length*i))

        # # SPIRAL TEMP PATTERN AI GENERATED
        # world_stitchoriginTF = self.get_originTF()
        # world_needleTF = self.get_needleTF()

        # # Stitch origin
        # x = world_stitchoriginTF[0, 3]
        # y = world_stitchoriginTF[1, 3]

        # # Current forward direction of needle (negative gripper Y)
        # needle_y = -world_needleTF[:3, 1]

        # start_heading = np.arctan2(
        #     needle_y[1], needle_y[0]
        # )

        # # SPIRAL PARAMETERS --------------------------------------
        # radius = 0.040
        # turns = 1.5

        # theta_max = turns * 2 * np.pi
        # theta = np.linspace(0, theta_max, 5000)

        # r = radius * theta / theta_max

        # # Generate dense spiral coordinates
        # spiral_x = x + r * np.cos(theta)
        # spiral_y = y + r * np.sin(theta)

        # # Calculate cumulative distance along spiral
        # dx = np.diff(spiral_x)
        # dy = np.diff(spiral_y)

        # distance = np.concatenate((
        #     [0.0],
        #     np.cumsum(np.sqrt(dx**2 + dy**2))
        # ))

        # # Resample at stitch length intervals
        # stitch_distances = np.arange(
        #     self.stitch_length,
        #     distance[-1],
        #     self.stitch_length
        # )

        # stitch_x = np.interp(stitch_distances, distance, spiral_x)
        # stitch_y = np.interp(stitch_distances, distance, spiral_y)

        # if len(stitch_x) == 0:
        #     self.get_logger().error('Empty stitch pattern')
        #     return response

        # # ALIGN SPIRAL WITH CURRENT NEEDLE HEADING ----------------

        # first_heading = np.arctan2(
        #     stitch_y[0] - y,
        #     stitch_x[0] - x
        # )

        # rotation = start_heading - first_heading

        # dx = stitch_x - x
        # dy = stitch_y - y

        # stitch_x = x + dx * np.cos(rotation) - dy * np.sin(rotation)
        # stitch_y = y + dx * np.sin(rotation) + dy * np.cos(rotation)

        # # GENERATE PATTERN TRAJECTORY -----------------------------

        # temp_pattern = []

        # prevx = x
        # prevy = y

        # for nextx, nexty in zip(stitch_x, stitch_y):

        #     # Direction of movement between consecutive stitches
        #     dx = nextx - prevx
        #     dy = nexty - prevy

        #     # Align needle with direction of travel
        #     th = np.degrees(np.arctan2(dy, dx)) - 90

        #     # Normalize orientation
        #     th = (th + 180) % 360 - 180

        #     temp_pattern.append((
        #         float(nextx),
        #         float(nexty),
        #         float(th)
        #     ))

        #     prevx = nextx
        #     prevy = nexty

                
        self.pattern_traj = temp_pattern

        if self.pattern_traj is not None:
            for pos in self.pattern_traj:
                if pos == self.pattern_traj[-1]:
                    await self.stitch(x = x, y = pos, th=th, end=True)
                else:
                    await self.stitch(x = x, y = pos, th=th, end=False)

        # if self.pattern_traj is not None:
        #     for i, (x, y, th) in enumerate(self.pattern_traj):

        #         end = i == len(self.pattern_traj) - 1

        #         await self.stitch(x=x, y=y, th=th, end=end)

        return response

    # Begin Citation [7]
    async def stitch_drawing_cb(self, request, response):
        """
        Stitch the rest of the pattern after /setup, following the platform.

        The platform pose is re-read before every stitch, so the pattern stays on
        the fabric if the platform moves. /stop halts after the current stitch
        (needle left in the fabric); calling /stitch_drawing again resumes.
        """
        if not (self.use_pattern and self.fabric_calibrated and self.next_index is not None):
            self.get_logger().error('Run /setup with use_pattern:=true first')
            return response
        self.stop_requested = False
        last = len(self.pattern) - 1
        try:
            while self.next_index <= last:
                if self.stop_requested:
                    self.get_logger().warning(
                        f'Stopped before stitch {self.next_index + 1}/{last + 1}. '
                        'Call /stitch_drawing to resume'
                    )
                    return response
                index = self.next_index
                platform = self.platform_pose(require_fresh=False)
                self.accept_platform(platform)
                x, y, th = self.pattern_to_world(index, platform)
                await self.stitch(x, y, th, end=index == last)
                self.next_index = index + 1
                self.get_logger().info(f'Stitch {index + 1}/{last + 1} done')
        except (RuntimeError, tf2_ros.TransformException) as error:
            self.get_logger().error(
                f'Stitching stopped at stitch {self.next_index + 1}/{last + 1}: {error}'
            )
            return response
        self.next_index = None
        self.get_logger().info('Pattern complete')
        return response

    def stop_cb(self, request, response):
        """Ask /stitch_drawing to stop after the stitch in progress."""
        self.stop_requested = True
        self.get_logger().warning('Stop requested: stopping after the current stitch')
        return response
    # End Citation [7]

    async def reset_cb(self, request, response):
        """
        Steps
            1. Pull robot above fabric
            2. Send robot back to starting position
        """
        pass

def main(args=None):
    """Spin node until user interrupt."""
    try:
        with rclpy.init(args=args):
            node = Stitch()
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
