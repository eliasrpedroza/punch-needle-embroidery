# ChatGPT Reviewed this code [4c]
"""Stitch a pattern into fabric with a needle held by the UR arm."""

from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import Quaternion
from moveit_msgs.msg import MoveItErrorCodes
from motion_planning.motion_planning_interface import MotionPlanningInterface
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy
from rclpy.qos import QoSProfile
from rclpy.task import Future
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_srvs.srv import Empty
import tf2_ros
from tf2_ros import Buffer
from tf2_ros import TransformListener
from ur_msgs.action import FollowJointTrajectoryUntil

UR_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


def alternate_turn_midpoint(plan, needle_tf, orientation):
    """Return a waypoint on the longer yaw arc only for a turn toward a wrist limit."""
    if plan.error_code.val != MoveItErrorCodes.SUCCESS or not 0 < plan.fraction < 1:
        return None
    trajectory = plan.solution.joint_trajectory
    if 'wrist_3_joint' not in trajectory.joint_names or len(trajectory.points) < 2:
        return None
    index = trajectory.joint_names.index('wrist_3_joint')
    start = trajectory.points[0].positions[index]
    end = trajectory.points[-1].positions[index]
    if abs(end) < np.deg2rad(345) or abs(end) <= abs(start):
        return None

    # The needle points down. Keep it vertical and split the longer arc into
    # two turns under 180 degrees so MoveIt interpolates in the other direction.
    if needle_tf[2, 2] > -np.cos(np.deg2rad(1)):
        return None
    yaw = np.arctan2(needle_tf[1, 0], needle_tf[0, 0])
    target_yaw = 2 * np.arctan2(orientation.y, orientation.x)
    delta = (target_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
    if abs(delta) < np.deg2rad(30):
        return None
    middle = yaw + delta / 2 - np.copysign(np.pi, delta)
    return Quaternion(x=float(np.cos(middle / 2)), y=float(np.sin(middle / 2)), w=0.0)


class Stitch(Node):
    """Perform stitching node."""

    def __init__(self):
        """Create the subscribers, services, parameters, motion planner and TF listener."""
        super().__init__('stitch_node')
        # Subscribers --------------------------------------
        pattern_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.pattern_sub = self.create_subscription(
            PoseArray, 'pattern', self.pattern_cb, pattern_qos
        )

        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_cb,
            10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        # Services -----------------------------------------
        self.setup_srv = self.create_service(Empty, 'setup', self.setup_cb)
        self.test_srv = self.create_service(Empty, 'test', self.test_cb)
        self.single_stitch_srv = self.create_service(Empty, 'single_stitch', self.single_stitch_cb)
        self.stitch_pattern_srv = self.create_service(
            Empty, 'stitch_pattern', self.stitch_pattern_cb
        )
        self.reset_srv = self.create_service(Empty, 'reset', self.reset_cb)

        # Clients -----------------------------------------

        # Parameters ---------------------------------------
        self.declare_parameter('needle_offset', [0.0, 0.0, 0.113866])
        self.declare_parameter('stitch_depth', 0.034)
        self.declare_parameter('stitch_clearance', 0.003)
        self.declare_parameter('travel_clearance', 0.02)
        self.declare_parameter('stitch_length', 0.004)
        self.declare_parameter('stitch_origin', [0.0, 0.0, -0.02])
        self.declare_parameter('calibration_spacing', 0.02)
        # Wait after each probe touches the fabric, before retracting (s)
        self.declare_parameter('contact_settle_time', 0.5)
        # Shift of the whole pattern from where pattern_node placed it, [dx, dy] in meters in
        # the platform frame. Read at each stitch_pattern call, so it can change without Setup.
        self.declare_parameter('start_offset', [0.0, 0.0])

        self.needle_offset = self.get_parameter('needle_offset').value
        self.stitch_depth = self.get_parameter('stitch_depth').value
        self.stitch_clearance = self.get_parameter('stitch_clearance').value
        self.travel_clearance = self.get_parameter('travel_clearance').value
        self.stitch_length = self.get_parameter('stitch_length').value
        self.stitch_origin = self.get_parameter('stitch_origin').value
        self.calibration_spacing = self.get_parameter('calibration_spacing').value
        self.contact_settle_time = self.get_parameter('contact_settle_time').value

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
        self.fabric_z = None
        self.joint_positions = {}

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

        self.T_gripper_needle = np.array(
            [
                [1, 0, 0, self.needle_offset[0]],
                [0, 1, 0, self.needle_offset[1]],
                [0, 0, 1, self.needle_offset[2]],
                [0, 0, 0, 1],
            ]
        )

        self.T_frameedge_stitchorigin = np.array(
            [
                [1.0, 0.0, 0.0, self.stitch_origin[0]],
                [0.0, 1.0, 0.0, self.stitch_origin[1]],
                [0.0, 0.0, 1.0, self.stitch_origin[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    # TF Helper Functions -----------------------------

    # Begin Citation [1c]
    async def settle(self, seconds):
        """Wait without blocking the executor, so TF and joint states keep updating."""
        done = Future()
        # BEGIN_CITATION [5b]
        # Own callback group: the calling service callback holds the default group until it
        # returns, so a timer in that group would never fire (deadlock).
        timer = self.create_timer(
            seconds,
            lambda: done.done() or done.set_result(None),
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        # END_CITATION
        await done
        self.destroy_timer(timer)

    def lookup_T(self, parent, child):
        """Return homogeneous transformation matrix between two frames."""
        try:
            tf = self.buffer.lookup_transform(parent, child, rclpy.time.Time()).transform

        except tf2_ros.TransformException as e:
            self.get_logger().error(f'TF lookup failed: {parent} to {child}: {e}')
            raise

        T = np.eye(4)

        T[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]

        T[:3, :3] = Rotation.from_quat(
            [tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w]
        ).as_matrix()

        return T

    # End Citation [1c]

    def get_needleTF(self):
        """Return the needle tip pose in the world frame as a 4x4 transform."""
        T_world_gripper = self.lookup_T('world', 'gripper_tcp')
        return T_world_gripper @ self.T_gripper_needle

    def get_originTF(self):
        """
        Return the stitch origin in the world frame as a 4x4 transform.

        :raises RuntimeError: if setup has not localized the stitch origin yet
        """
        if self.T_world_stitchorigin is None:
            raise RuntimeError('Stitch origin has not been localized')

        return self.T_world_stitchorigin

    def start_offset_world(self):
        """Return the start_offset param as an [dx, dy] shift in the world frame."""
        dx, dy = self.get_parameter('start_offset').value
        # start_offset is given in the platform frame; rotate it into world
        R = np.eye(3) if self.T_world_frameedge is None else self.T_world_frameedge[:3, :3]
        return (R @ np.array([dx, dy, 0.0]))[:2]

    # CB and Helpers -----------------------------------------------

    # Begin Citation [6c]
    def joint_state_cb(self, msg):
        """
        Store the latest position of each joint.

        :param msg: JointState message from /joint_states
        """
        self.joint_positions.update(zip(msg.name, msg.position))

    # End Citation [6c]

    def pattern_cb(self, msg):
        """
        Store the latest pattern from pattern_node.

        :param msg: PoseArray of stitch poses in the platform frame
        """
        self.pattern_traj = msg
        # # Begin Citation [8c]
        # T = self.T_world_frameedge
        # trajectory = []

        # for pose in msg.poses:

        #     # Transform position into world coordinates
        #     p_platform = np.array([
        #         pose.position.x,
        #         pose.position.y,
        #         pose.position.z,
        #         1.0
        #     ])

        #     p_world = T @ p_platform

        #     # Transform direction of travel
        #     q = pose.orientation

        #     R_platform = Rotation.from_quat([
        #         q.x, q.y, q.z, q.w
        #     ]).as_matrix()

        #     R_world = T[:3, :3] @ R_platform

        #     # Direction of travel in world coordinates
        #     heading = np.degrees(
        #         np.arctan2(R_world[1, 0], R_world[0, 0])
        #     )

        #     # Convert heading to your needle convention
        #     th = heading - 90
        #     th = (th + 180) % 360 - 180

        #     trajectory.append((
        #         float(p_world[0]),
        #         float(p_world[1]),
        #         float(th)
        #     ))
        # # End citation [8c]

    async def turn_needle(self, position, needle_tf, orientation):
        """Plan the whole turn before moving, trying the other arc at a wrist limit."""
        target = Pose(position=position, orientation=orientation)
        plan, _ = await self.planner.plan_cartesian(
            [target], tool='needle', execute=False,
            max_velocity_scaling_factor=0.75, max_acceleration_scaling_factor=0.75,
        )
        if plan.error_code.val == MoveItErrorCodes.SUCCESS and plan.fraction == 1.0:
            await self.planner.exec_plan(plan.solution)
            return

        midpoint = alternate_turn_midpoint(plan, needle_tf, orientation)
        if midpoint is None:
            raise RuntimeError(
                f'Needle turn failed: code={plan.error_code.val}, fraction={plan.fraction}'
            )

        self.get_logger().warning(
            'Partial turn approached wrist_3 limit. Planning the opposite arc.'
        )
        await self.planner.plan_cartesian(
            [Pose(position=position, orientation=midpoint), target],
            tool='needle', execute=True, min_fraction=1.0,
            max_velocity_scaling_factor=0.75, max_acceleration_scaling_factor=0.75,
        )

    async def stitch(self, x, y, th, end=False):
        """
        Make one stitch at a world XY position.

        Lifts the needle above the fabric, unwinds the wrist if it is near its joint limit,
        turns the needle to heading th, moves to (x, y) and pierces the fabric. Does nothing
        if the fabric has not been calibrated.

        :param x: world x of the stitch in meters
        :param y: world y of the stitch in meters
        :param th: needle heading about world z in degrees
        :param end: if True, lift the needle back above the fabric after piercing
        """
        if self.fabric_calibrated:
            current_xyz = self.get_needleTF()[:3, 3]

            self.get_logger().info(f'Current needle XYZ: {current_xyz}')

            first_pose = self.pattern_traj.poses[0]

            self.get_logger().info(
                f'Pattern start XY: {first_pose.position.x}, {first_pose.position.y}'
            )

            self.get_logger().info(f'Stitch origin XYZ: {self.get_originTF()[:3, 3]}')

            world_stitchoriginTF = self.get_originTF()

            # Get current XY location
            world_needleTF = self.get_needleTF()
            currentx = world_needleTF[0, 3]
            currenty = world_needleTF[1, 3]

            # Get current orientation
            quat = Rotation.from_matrix(world_needleTF[:3, :3]).as_quat()

            current_orientation = Quaternion(
                x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])
            )

            nextx = x
            nexty = y

            self.get_logger().info('entering single stitch')

            # 0. Bring needle above fabric ----------------------------------------
            fabric_stich_pose = Point(
                x=currentx, y=currenty, z=world_stitchoriginTF[2, 3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_stich_pose)],
                orientation=current_orientation,
                max_velocity_scaling_factor=0.5,
                max_acceleration_scaling_factor=0.5,
                tool='needle',
                execute=True,
            )

            # 1. Reorient needle --------------------------------------------------

            # Begin Citation [6c]
            joint_goal = {j: self.joint_positions[j] for j in UR_JOINTS}
            wrist = joint_goal['wrist_3_joint']
            new_wrist = self.wrist_unwinding(wrist)

            if new_wrist != wrist:
                self.get_logger().info('Wrist unwinding required')

                # Retract further for unwinding
                unwind_pose = Point(
                    x=currentx, y=currenty, z=world_stitchoriginTF[2, 3] + self.stitch_clearance
                )

                await self.planner.plan_cartesian(
                    [Pose(position=unwind_pose)],
                    orientation=current_orientation,
                    max_velocity_scaling_factor=0.75,
                    max_acceleration_scaling_factor=0.75,
                    tool='needle',
                    execute=True,
                )

                # Get updated joint positions after retracting
                joint_goal = {j: self.joint_positions[j] for j in UR_JOINTS}
                joint_goal['wrist_3_joint'] = self.wrist_unwinding(joint_goal['wrist_3_joint'])

                await self.planner.plan_joint_goal(joint_goal, execute=True)
            # End Citatio [6c]

            quat = Rotation.from_euler('xyz', [180, 0, th], degrees=True).as_quat()
            new_orientation = Quaternion(
                x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])
            )

            fabric_orientation_pose = Point(
                x=currentx, y=currenty, z=world_stitchoriginTF[2, 3] + self.stitch_clearance
            )

            await self.turn_needle(fabric_orientation_pose, world_needleTF, new_orientation)

            # 2. Move to next XY position ----------------------------------------
            forward_fabric_stich_pose = Point(
                x=nextx, y=nexty, z=world_stitchoriginTF[2, 3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=forward_fabric_stich_pose)],
                orientation=new_orientation,
                max_velocity_scaling_factor=1.0,
                max_acceleration_scaling_factor=1.0,
                tool='needle',
                execute=True,
            )

            # 3. Pierce ----------------------------------------------------------
            fabric_pierce_pose = Point(
                x=nextx, y=nexty, z=world_stitchoriginTF[2, 3] - self.stitch_depth
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_pierce_pose)],
                orientation=new_orientation,
                max_velocity_scaling_factor=0.75,
                max_acceleration_scaling_factor=0.75,
                tool='needle',
                execute=True,
            )

            if end:
                fabric_end_pose = Point(
                    x=nextx, y=nexty, z=world_stitchoriginTF[2, 3] + self.stitch_clearance
                )
                await self.planner.plan_cartesian(
                    [Pose(position=fabric_end_pose)],
                    orientation=new_orientation,
                    max_velocity_scaling_factor=0.01,
                    max_acceleration_scaling_factor=0.01,
                    tool='needle',
                    execute=True,
                )

        return

    async def fabric_z_calibration(self):  # Citation [5c]
        """
        Measure the fabric height by probing four points around the stitch origin.

        Locates the platform from TF, probes down at the corners of a square of side
        calibration_spacing until the needle touches the fabric, and sets the stitch origin z
        to the highest contact.

        :return: True if at least two probes touched the fabric, otherwise False
        """
        self.fabric_calibrated = False
        self.fabric_z = None

        try:
            self.T_world_frameedge = self.lookup_T('world', 'platform')
        except tf2_ros.TransformException:
            self.get_logger().error('Could not locate fabric frame')
            return False

        self.T_world_stitchorigin = self.T_world_frameedge @ self.T_frameedge_stitchorigin

        x, y, z = map(float, self.T_world_stitchorigin[:3, 3])
        orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

        # Generate four calibration locations
        d = self.calibration_spacing / 2

        calibration_points = [(x - d, y - d), (x + d, y - d), (x + d, y + d), (x - d, y + d)]

        z_measurements = []

        # Common safe travel height
        travel_z = z + self.travel_clearance

        # 0. Move to ready pose
        await self.planner.plan_joint_goal(self.ready, execute=True)

        # 1. Move above first calibration point
        firstx, firsty = calibration_points[0]

        await self.planner.plan_pose_goal(
            Point(x=firstx, y=firsty, z=z + 0.1),
            orientation=orientation,
            max_velocity_scaling_factor=0.2,
            max_acceleration_scaling_factor=0.2,
            tool='needle',
            execute=True,
        )

        # 2. Loop through calibration points
        for i, (px, py) in enumerate(calibration_points):
            self.get_logger().info(f'Calibrating point {i + 1}/4')

            # Move above calibration point
            await self.planner.plan_cartesian(
                [Pose(position=Point(x=px, y=py, z=travel_z))],
                orientation=orientation,
                max_velocity_scaling_factor=0.05,
                max_acceleration_scaling_factor=0.05,
                tool='needle',
                execute=True,
            )

            # Move down until fabric contact
            contact_result = await self.planner.plan_until_contact(
                [Pose(position=Point(x=px, y=py, z=z - self.stitch_depth / 2))],
                orientation=orientation,
                max_velocity_scaling_factor=0.01,
                max_acceleration_scaling_factor=0.01,
                tool='needle',
                execute=True,
            )

            # Record contact height (only if the probe really touched the fabric)
            if (
                contact_result.until_condition_result
                == FollowJointTrajectoryUntil.Result.TRIGGERED
            ):
                world_needleTF = self.get_needleTF()
                measured_z = float(world_needleTF[2, 3])
                z_measurements.append(measured_z)
                self.get_logger().info(f'Measured Z: {measured_z:.6f} m')

            # A contact stop is not instant: let the arm come to rest first, or the
            # retract is planned from a stale state and MoveIt refuses to execute it
            await self.settle(self.contact_settle_time)

            # Retract vertically before any XY movement
            world_needleTF = self.get_needleTF()

            currentx, currenty, currentz = map(float, world_needleTF[:3, 3])

            await self.planner.plan_cartesian(
                [Pose(position=Point(x=currentx, y=currenty, z=travel_z))],
                orientation=orientation,
                max_velocity_scaling_factor=0.05,
                max_acceleration_scaling_factor=0.05,
                tool='needle',
                execute=True,
            )

        # 3. Use the highest valid measurement (need at least 2 valid probes)
        enough = len(z_measurements) >= 2
        self.get_logger().info(
            f'Fabric Z measurements ({len(z_measurements)}/4 valid): {z_measurements}'
        )
        if enough:
            self.fabric_z = float(np.max(z_measurements))
            self.T_world_stitchorigin[2, 3] = self.fabric_z
            self.get_logger().info(f'fabric Z: {self.fabric_z:.6f} m')
            self.get_logger().info(f'Z standard deviation: {np.std(z_measurements) * 1000:.3f} mm')

        # 4. Return above original stitch origin
        await self.planner.plan_cartesian(
            [Pose(position=Point(x=x, y=y, z=travel_z))],
            orientation=orientation,
            max_velocity_scaling_factor=0.05,
            max_acceleration_scaling_factor=0.05,
            tool='needle',
            execute=True,
        )

        if not enough:
            self.get_logger().error(
                f'Fabric calibration failed: only {len(z_measurements)}/4 valid probes (need 2)'
            )
            return False

        return True

    async def initial_stitch(self):
        """
        Pierce the fabric at the stitch origin.

        :raises RuntimeError: if the fabric has not been calibrated
        """
        self.get_logger().info('entering initial stitch')
        if not self.fabric_calibrated:
            raise RuntimeError('Fabric has not been calibrated')

        world_stitchoriginTF = self.get_originTF()

        # 0. Pierce the fabric CARTESIAN PLANNING --------------------------------
        fabric_pierce_pose = Point(
            x=world_stitchoriginTF[0, 3],
            y=world_stitchoriginTF[1, 3],
            z=world_stitchoriginTF[2, 3] - self.stitch_depth,
        )
        await self.planner.plan_cartesian(
            [Pose(position=fabric_pierce_pose)],
            orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),
            max_velocity_scaling_factor=0.01,
            max_acceleration_scaling_factor=0.01,
            tool='needle',
            execute=True,
        )
        self.get_logger().info('Initial stitch pierced')
        return

    async def test_cb(self, request, response):
        """
        Calibrate the fabric height, then make the initial stitch if that worked.

        :param request: Empty request
        :param response: Empty response
        :return: the response
        """
        # world_needleTF = self.get_needleTF()

        # x, y, z = map(float, world_needleTF[:3, 3])

        # self.get_logger().info(f'Needle XYZ: {x:.6f}, {y:.6f}, {z:.6f}')

        self.fabric_calibrated = await self.fabric_z_calibration()

        if self.fabric_calibrated:
            self.get_logger().info('fabric z calibrated')
            await self.initial_stitch()

        return response

    async def setup_cb(self, request, response):
        """
        Calibrate the fabric height before stitching a pattern.

        :param request: Empty request
        :param response: Empty response
        :return: the response
        """
        self.fabric_calibrated = await self.fabric_z_calibration()

        # if self.fabric_calibrated:
        #     await self.initial_stitch()

        return response

    async def single_stitch_cb(self, request, response):
        """
        Make one stitch, stitch_length along world y from the stitch origin.

        :param request: Empty request
        :param response: Empty response
        :return: the response
        """
        world_stitchoriginTF = self.get_originTF()
        x = world_stitchoriginTF[0, 3]
        y = world_stitchoriginTF[1, 3] + self.stitch_length
        th = 0.0

        try:
            await self.stitch(x, y, th, end=True)
        except RuntimeError as error:
            self.get_logger().error(f'Single stitch stopped: {error}')

        return response

    # Begin Citation [6c]
    def wrist_unwinding(self, wrist):
        """
        Return the wrist_3 angle to move to, so the wrist stays inside its joint limits.

        If the angle is within 30 degrees of +-2 pi, return it shifted one full turn back
        toward zero; otherwise return it unchanged.

        :param wrist: current wrist_3_joint angle in radians
        :return: wrist_3_joint angle to move to in radians
        """
        limit = 2 * np.pi
        margin = np.deg2rad(30)

        if wrist >= limit - margin:
            return wrist - 2 * np.pi

        elif wrist <= -limit + margin:
            return wrist + 2 * np.pi

        else:
            return wrist

    # End citation [6c]

    async def stitch_pattern_cb(self, request, response):
        """
        Stitch the latest pattern on the calibrated fabric.

        Rotates each pattern pose by the platform yaw, shifts it to the stitch origin plus the
        start_offset parameter, and stitches it with the needle along the direction of travel.

        :param request: Empty request
        :param response: Empty response
        :return: the response
        """
        if not self.fabric_calibrated:
            self.get_logger().error('Fabric not calibrated')
            return response

        if self.pattern_traj is None or not self.pattern_traj.poses:
            self.get_logger().error('No pattern received')
            return response

        poses = self.pattern_traj.poses

        # Get calibrated stitch origin (the platform origin), shifted by the start_offset param
        offset_world = self.start_offset_world()
        origin = self.get_originTF()[:2, 3] + offset_world

        # Pattern poses are in the platform frame: turn them by the platform's yaw
        # in world, so the pattern follows the fabric's orientation
        R = np.eye(3) if self.T_world_frameedge is None else self.T_world_frameedge[:3, :3]
        platform_yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(platform_yaw), np.sin(platform_yaw)
        xy = np.array(
            [
                [c * p.position.x - s * p.position.y, s * p.position.x + c * p.position.y]
                for p in poses
            ]
        )

        # Keep each pose where pattern_node placed it on the platform: a drawing lands on
        # the drawn line, a shape lands on its center param
        offset = origin
        self.get_logger().info(
            f'First stitch at world XY {xy[0] + offset} (start_offset {offset_world * 1000} mm)'
        )

        for i, pose in enumerate(poses):
            x = float(xy[i, 0] + offset[0])
            y = float(xy[i, 1] + offset[1])

            q = pose.orientation
            heading = np.degrees(2 * np.arctan2(q.z, q.w) + platform_yaw)

            th = heading - 90
            th = (th + 180) % 360 - 180

            end = i == len(poses) - 1

            try:
                await self.stitch(x=x, y=y, th=th, end=end)
            except RuntimeError as error:
                self.get_logger().error(
                    f'Pattern stopped at stitch {i + 1}/{len(poses)}: {error}'
                )
                return response

        return response

    async def reset_cb(self, request, response):
        """
        Reset the robot.

        Steps:
            1. Pull robot above fabric
            2. Send robot back to starting position.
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
