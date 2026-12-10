# ChatGPT Reviewed this code [1d]
from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from geometry_msgs.msg import Quaternion
from motion_planning.motion_planning_interface import MotionPlanningInterface
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.task import Future
from std_srvs.srv import Empty
import numpy as np
import tf2_ros
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation
from action_msgs.srv import CancelGoal
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from ur_msgs.action import FollowJointTrajectoryUntil
from geometry_msgs.msg import PoseArray
from rclpy.qos import DurabilityPolicy, QoSProfile

UR_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


class Stitch(Node):
    """Perform stitching node."""

    def __init__(self):
        super().__init__('stitch_node')
        # Subscribers --------------------------------------
        pattern_qos = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.pattern_sub = self.create_subscription(PoseArray,'pattern',self.pattern_cb,pattern_qos)

        self.joint_sub = self.create_subscription(JointState,'/joint_states',self.joint_state_cb,10,callback_group=MutuallyExclusiveCallbackGroup())

        # Services -----------------------------------------
        self.setup_srv = self.create_service(Empty, 'setup', self.setup_cb)
        self.test_srv = self.create_service(Empty, 'test', self.test_cb)
        self.single_stitch_srv = self.create_service(Empty, 'single_stitch', self.single_stitch_cb)
        self.stitch_pattern_srv = self.create_service(Empty, 'stitch_pattern', self.stitch_pattern_cb)
        self.reset_srv = self.create_service(Empty, 'reset', self.reset_cb)

        # Clients -----------------------------------------


        # Parameters ---------------------------------------
        self.declare_parameter('needle_offset', [0., 0., 0.113866])
        self.declare_parameter('stitch_depth', 0.034)
        self.declare_parameter('stitch_clearance', 0.003)
        self.declare_parameter('travel_clearance', 0.02)
        self.declare_parameter('stitch_length', 0.004)
        self.declare_parameter('stitch_origin', [0.0, 0.0, -0.02])
        self.declare_parameter('calibration_spacing', 0.02)

        self.needle_offset = self.get_parameter('needle_offset').value
        self.stitch_depth = self.get_parameter('stitch_depth').value
        self.stitch_clearance = self.get_parameter('stitch_clearance').value
        self.travel_clearance = self.get_parameter('travel_clearance').value
        self.stitch_length = self.get_parameter('stitch_length').value
        self.stitch_origin = self.get_parameter('stitch_origin').value
        self.calibration_spacing = self.get_parameter('calibration_spacing').value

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
    
    # Begin Citation [1f]
    def joint_state_cb(self, msg):
        self.joint_positions.update(zip(msg.name, msg.position)
    )
    # End Citation [1f]

    def pattern_cb(self, msg):
        self.pattern_traj = msg
        # # Begin Citation [1h]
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
        # # End citation [1h]


    async def stitch(self, x, y, th, end=False):
        if self.fabric_calibrated:

            current_xyz = self.get_needleTF()[:3, 3]

            self.get_logger().info(
                f'Current needle XYZ: {current_xyz}'
            )

            first_pose = self.pattern_traj.poses[0]

            self.get_logger().info(
                f'Pattern start XY: '
                f'{first_pose.position.x}, {first_pose.position.y}'
            )

            self.get_logger().info(
                f'Stitch origin XYZ: {self.get_originTF()[:3, 3]}'
            )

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
                max_velocity_scaling_factor=0.5, max_acceleration_scaling_factor=0.5, tool = "needle", execute=True
            )

            # 1. Reorient needle --------------------------------------------------

            # Begin Citation [1f]
            joint_goal = {j: self.joint_positions[j] for j in UR_JOINTS}
            wrist = joint_goal['wrist_3_joint']
            new_wrist = self.wrist_unwinding(wrist)

            if new_wrist != wrist:
                self.get_logger().info('Wrist unwinding required')

                # Retract further for unwinding
                unwind_pose = Point(x=currentx,y=currenty,z=world_stitchoriginTF[2, 3] + self.stitch_clearance)

                await self.planner.plan_cartesian(
                    [Pose(position=unwind_pose)],orientation=current_orientation,
                    max_velocity_scaling_factor=1.,max_acceleration_scaling_factor=1.,tool='needle',execute=True
                )

                # Get updated joint positions after retracting
                joint_goal = {j: self.joint_positions[j] for j in UR_JOINTS}
                joint_goal['wrist_3_joint'] = self.wrist_unwinding(joint_goal['wrist_3_joint'])

                await self.planner.plan_joint_goal(joint_goal,execute=True)
            #End Citatio [1f]

            quat = Rotation.from_euler('xyz', [180, 0, th], degrees=True).as_quat()
            new_orientation = Quaternion(x=float(quat[0]), y=float(quat[1]),z=float(quat[2]),w=float(quat[3]))
            
            fabric_orientation_pose = Point(
                x=currentx, y=currenty, z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )

            await self.planner.plan_cartesian(
                [Pose(position=fabric_orientation_pose)], orientation=new_orientation, 
                max_velocity_scaling_factor=1., max_acceleration_scaling_factor=1., tool = "needle", execute=True
            )


            # 2. Move to next XY position ----------------------------------------
            forward_fabric_stich_pose = Point(
                x=nextx, y=nexty, z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=forward_fabric_stich_pose)], orientation=new_orientation, 
                max_velocity_scaling_factor=.1, max_acceleration_scaling_factor=.1, tool = "needle", execute=True
            )

            # 3. Pierce ----------------------------------------------------------
            fabric_pierce_pose = Point(
                x=nextx, y=nexty, z=world_stitchoriginTF[2,3] - self.stitch_depth
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_pierce_pose)], orientation=new_orientation, 
                max_velocity_scaling_factor=0.75, max_acceleration_scaling_factor=0.75, tool = "needle", execute=True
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

    async def fabric_z_calibration(self): # Citation [1e]

        self.fabric_calibrated = False
        self.fabric_z = None

        # TODO: Temporary stitch origin until CV is implemented
        self.T_world_stitchorigin = np.array([
            [1., 0., 0., 0.032794],
            [0., 1., 0., 0.363868],
            [0., 0., 1., 0.184945],
            [0., 0., 0., 1.]
        ])

        # try:
        #     self.T_world_frameedge = self.lookup_T('world', 'platform')
        # except tf2_ros.TransformException:
        #     self.get_logger().error('Could not locate fabric frame')
        #     return False

        # self.T_world_stitchorigin = (
        #     self.T_world_frameedge @ self.T_frameedge_stitchorigin
        # )

        x, y, z = map(float, self.T_world_stitchorigin[:3, 3])
        orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

        # Generate four calibration locations
        d = self.calibration_spacing / 2

        calibration_points = [
            (x - d, y - d),
            (x + d, y - d),
            (x + d, y + d),
            (x - d, y + d)
        ]

        z_measurements = []

        # Common safe travel height
        travel_z = z + self.travel_clearance

        # 0. Move to ready pose
        await self.planner.plan_joint_goal(self.ready, execute=True)

        # 1. Move above first calibration point
        firstx, firsty = calibration_points[0]

        await self.planner.plan_pose_goal(Point(x=firstx, y=firsty, z=z + 0.1),orientation=orientation,
            max_velocity_scaling_factor=0.2,max_acceleration_scaling_factor=0.2,tool='needle',execute=True
        )

        # 2. Loop through calibration points
        for i, (px, py) in enumerate(calibration_points):

            self.get_logger().info(f'Calibrating point {i + 1}/4')

            # Move above calibration point
            await self.planner.plan_cartesian(
                [Pose(position=Point(x=px, y=py, z=travel_z))],orientation=orientation,
                max_velocity_scaling_factor=0.05,max_acceleration_scaling_factor=0.05,tool='needle',execute=True
            )

            # Move down until fabric contact
            contact_result = await self.planner.plan_until_contact(
                [Pose(position=Point(x=px,y=py,z=z - self.stitch_depth / 2))],orientation=orientation,
                max_velocity_scaling_factor=0.01,max_acceleration_scaling_factor=0.01,tool='needle',execute=True
            )

            # Record contact height (only if the probe really touched the fabric)
            if contact_result.until_condition_result == FollowJointTrajectoryUntil.Result.TRIGGERED:
                world_needleTF = self.get_needleTF()
                measured_z = float(world_needleTF[2, 3])
                z_measurements.append(measured_z)
                self.get_logger().info(f'Measured Z: {measured_z:.6f} m')

            # Retract vertically before any XY movement
            world_needleTF = self.get_needleTF()

            currentx, currenty, currentz = map(float, world_needleTF[:3, 3])

            await self.planner.plan_cartesian(
                [Pose(position=Point(x=currentx,y=currenty,z=travel_z))],orientation=orientation,
                max_velocity_scaling_factor=0.05,max_acceleration_scaling_factor=0.05,tool='needle',execute=True
            )

        # 3. Average the four measurements
        self.fabric_z = float(np.max(z_measurements))

        self.T_world_stitchorigin[2, 3] = self.fabric_z

        self.get_logger().info(f'Fabric Z measurements: {z_measurements}')
        self.get_logger().info(f'fabric Z: {self.fabric_z:.6f} m')
        self.get_logger().info(f'Z standard deviation: 'f'{np.std(z_measurements) * 1000:.3f} mm')

        # 4. Return above original stitch origin
        await self.planner.plan_cartesian(
            [Pose(position=Point(x=x,y=y,z=travel_z))],orientation=orientation,
            max_velocity_scaling_factor=0.05,max_acceleration_scaling_factor=0.05,tool='needle',execute=True
        )

        if len(z_measurements) != 4:
            self.get_logger().error('Fabric calibration failed')
            return False

        return True


    async def initial_stitch(self):
        self.get_logger().info('entering initial stitch')
        if not self.fabric_calibrated:
            raise RuntimeError('Fabric has not been calibrated')

        world_stitchoriginTF = self.get_originTF()

        # 0. Pierce the fabric CARTESIAN PLANNING --------------------------------
        fabric_pierce_pose = Point(
            x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3] - self.stitch_depth
        )
        await self.planner.plan_cartesian(
            [Pose(position=fabric_pierce_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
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

        self.fabric_calibrated = await self.fabric_z_calibration()

        # if self.fabric_calibrated:
        #     await self.initial_stitch()

        return response

        
    async def single_stitch_cb(self, request, response):

        world_stitchoriginTF = self.get_originTF()
        x=world_stitchoriginTF[0,3]
        y=world_stitchoriginTF[1,3]+self.stitch_length
        th=0.0

        await self.stitch(x, y, th, end=True)

        return response

    # Begin Citation [1f]
    def wrist_unwinding(self, wrist):

        limit = 2 * np.pi
        margin = np.deg2rad(30)

        if wrist >= limit - margin:
            return wrist - 2 * np.pi

        elif wrist <= -limit + margin:
            return wrist + 2 * np.pi

        else:
            return wrist

    # End citation [1f]
        
    # async def stitch_pattern_cb(self, request, response):

    #     # TODO temporary pattern trajectory until pattern node is made

    #     # #STRAIGHT LINE TEMP PATTERN
    #     # world_stitchoriginTF = self.get_originTF()
    #     # x = world_stitchoriginTF[0,3]
    #     # y = world_stitchoriginTF[1,3]
    #     # th = 0.0
    #     # temp_pattern = []
    #     # for i in range(10):
    #     #     temp_pattern.append(y+self.stitch_length+(self.stitch_length*i))

    #     # # SPIRAL TEMP PATTERN AI GENERATED
    #     # world_stitchoriginTF = self.get_originTF()
    #     # world_needleTF = self.get_needleTF()

    #     # # Stitch origin
    #     # x = world_stitchoriginTF[0, 3]
    #     # y = world_stitchoriginTF[1, 3]

    #     # # Current forward direction of needle (negative gripper Y)
    #     # needle_y = -world_needleTF[:3, 1]

    #     # start_heading = np.arctan2(
    #     #     needle_y[1], needle_y[0]
    #     # )

    #     # # SPIRAL PARAMETERS --------------------------------------
    #     # radius = 0.040
    #     # turns = 1.5

    #     # theta_max = turns * 2 * np.pi
    #     # theta = np.linspace(0, theta_max, 5000)

    #     # r = radius * theta / theta_max

    #     # # Generate dense spiral coordinates
    #     # spiral_x = x + r * np.cos(theta)
    #     # spiral_y = y + r * np.sin(theta)

    #     # # Calculate cumulative distance along spiral
    #     # dx = np.diff(spiral_x)
    #     # dy = np.diff(spiral_y)

    #     # distance = np.concatenate((
    #     #     [0.0],
    #     #     np.cumsum(np.sqrt(dx**2 + dy**2))
    #     # ))

    #     # # Resample at stitch length intervals
    #     # stitch_distances = np.arange(
    #     #     self.stitch_length,
    #     #     distance[-1],
    #     #     self.stitch_length
    #     # )

    #     # stitch_x = np.interp(stitch_distances, distance, spiral_x)
    #     # stitch_y = np.interp(stitch_distances, distance, spiral_y)

    #     # if len(stitch_x) == 0:
    #     #     self.get_logger().error('Empty stitch pattern')
    #     #     return response

    #     # # ALIGN SPIRAL WITH CURRENT NEEDLE HEADING ----------------

    #     # first_heading = np.arctan2(
    #     #     stitch_y[0] - y,
    #     #     stitch_x[0] - x
    #     # )

    #     # rotation = start_heading - first_heading

    #     # dx = stitch_x - x
    #     # dy = stitch_y - y

    #     # stitch_x = x + dx * np.cos(rotation) - dy * np.sin(rotation)
    #     # stitch_y = y + dx * np.sin(rotation) + dy * np.cos(rotation)

    #     # # GENERATE PATTERN TRAJECTORY -----------------------------

    #     # temp_pattern = []

    #     # prevx = x
    #     # prevy = y

    #     # for nextx, nexty in zip(stitch_x, stitch_y):

    #     #     # Direction of movement between consecutive stitches
    #     #     dx = nextx - prevx
    #     #     dy = nexty - prevy

    #     #     # Align needle with direction of travel
    #     #     th = np.degrees(np.arctan2(dy, dx)) - 90

    #     #     # Normalize orientation
    #     #     th = (th + 180) % 360 - 180

    #     #     temp_pattern.append((
    #     #         float(nextx),
    #     #         float(nexty),
    #     #         float(th)
    #     #     ))

    #     #     prevx = nextx
    #     #     prevy = nexty

    #     # # Hardcoded continuous fill path, in millimeters.
    #     # # The first point is anchored to the existing initial stitch.
    #     # vertices = np.array([
    #     #     [1.500, 1.500], [16.451, 1.500], [16.451, 4.462],
    #     #     [1.500, 4.462], [1.500, 7.423], [16.451, 7.423],
    #     #     [16.357, 10.385], [1.500, 10.385], [1.500, 13.346],
    #     #     [14.609, 13.346], [12.861, 16.308], [1.500, 16.308],
    #     #     [1.500, 19.269], [11.113, 19.269], [9.365, 22.231],
    #     #     [1.500, 22.231], [1.500, 25.192], [7.617, 25.192],
    #     #     [5.869, 28.154], [1.500, 28.154], [1.500, 31.115],
    #     #     [4.646, 31.115], [4.646, 34.077], [1.500, 34.077],
    #     #     [1.500, 37.038], [4.646, 37.038], [4.646, 40.000],
    #     #     [1.500, 40.000], [1.500, 42.962], [4.646, 42.962],
    #     #     [4.646, 45.923], [1.500, 45.923], [1.500, 48.885],
    #     #     [4.646, 48.885], [4.646, 51.846], [1.500, 51.846],
    #     #     [1.500, 54.808], [4.646, 54.808], [4.646, 57.769],
    #     #     [1.500, 57.769], [1.500, 60.731], [21.983, 60.731],
    #     #     [23.725, 57.769], [5.753, 57.769], [7.498, 54.808],
    #     #     [25.466, 54.808], [27.208, 51.846], [9.243, 51.846],
    #     #     [10.987, 48.885], [28.950, 48.885], [30.692, 45.923],
    #     #     [12.732, 45.923], [14.477, 42.962], [32.433, 42.962],
    #     #     [34.175, 40.000], [16.222, 40.000], [17.967, 37.038],
    #     #     [35.917, 37.038], [37.659, 34.077], [19.712, 34.077],
    #     #     [21.457, 31.115], [39.401, 31.115], [41.142, 28.154],
    #     #     [23.202, 28.154], [24.947, 25.192], [42.884, 25.192],
    #     #     [44.626, 22.231], [26.692, 22.231], [28.437, 19.269],
    #     #     [48.939, 19.269], [48.939, 16.308], [30.181, 16.308],
    #     #     [31.926, 13.346], [48.939, 13.346], [48.939, 10.385],
    #     #     [33.671, 10.385], [35.416, 7.423], [48.939, 7.423],
    #     #     [48.939, 4.462], [37.161, 4.462], [38.906, 1.500],
    #     #     [48.939, 1.500], [48.939, 22.231], [45.793, 22.231],
    #     #     [45.793, 25.192], [48.939, 25.192], [48.939, 28.154],
    #     #     [45.793, 28.154], [45.793, 31.115], [48.939, 31.115],
    #     #     [48.939, 34.077], [45.793, 34.077], [45.793, 37.038],
    #     #     [48.939, 37.038], [48.939, 40.000], [45.793, 40.000],
    #     #     [45.793, 42.962], [48.939, 42.962], [48.939, 45.923],
    #     #     [45.793, 45.923], [45.793, 48.885], [48.939, 48.885],
    #     #     [48.939, 51.846], [44.571, 51.846], [42.822, 54.808],
    #     #     [48.939, 54.808], [48.939, 57.769], [41.074, 57.769],
    #     #     [39.326, 60.731], [48.939, 60.731], [48.939, 63.692],
    #     #     [37.578, 63.692], [35.830, 66.654], [48.939, 66.654],
    #     #     [48.939, 69.615], [34.082, 69.615], [33.988, 72.577],
    #     #     [48.939, 72.577], [48.939, 75.538], [33.988, 75.538],
    #     #     [33.988, 78.500], [48.939, 78.500], [45.793, 20.247],
    #     #     [41.142, 28.154], [37.659, 34.077], [35.917, 37.038],
    #     #     [34.175, 40.000], [30.692, 45.923], [28.950, 48.885],
    #     #     [27.208, 51.846], [25.466, 54.808], [21.983, 60.731],
    #     #     [20.241, 63.692], [1.500, 63.692], [1.500, 66.654],
    #     #     [18.499, 66.654], [16.758, 69.615], [1.500, 69.615],
    #     #     [1.500, 72.577], [15.016, 72.577], [13.274, 75.538],
    #     #     [1.500, 75.538], [1.500, 78.500], [11.532, 78.500],
    #     # ], dtype=float)

    #     # height = 0.080  # Logo height in meters (approximate)
    #     # vertices = (vertices - vertices[0]) * (height / 80.0)
    #     # origin = self.get_originTF()[:2, 3]
    #     # vertices += origin

    #     # # Require the initial stitch to be at the start of the N.
    #     # current_xy = self.get_needleTF()[:2, 3]
    #     # if np.linalg.norm(current_xy - vertices[0]) > 0.001:
    #     #     self.get_logger().error('Needle is not at the pattern start')
    #     #     return response

    #     # # Resample EACH segment so corners are preserved.
    #     # temp_pattern = []
    #     # for start, end in zip(vertices[:-1], vertices[1:]):
    #     #     delta = end - start
    #     #     length = np.linalg.norm(delta)
    #     #     if length < 1e-9:
    #     #         continue
    #     #     count = max(1, int(np.ceil(length / self.stitch_length)))
    #     #     th = np.degrees(np.arctan2(delta[1], delta[0])) - 90
    #     #     th = (th + 180) % 360 - 180
    #     #     for j in range(1, count + 1):
    #     #         x, y = start + delta * (j / count)
    #     #         temp_pattern.append((float(x), float(y), float(th)))

                
    #     # self.pattern_traj = temp_pattern

    #     # if self.pattern_traj is not None:
    #     #     for pos in self.pattern_traj:
    #     #         if pos == self.pattern_traj[-1]:
    #     #             await self.stitch(x = x, y = pos, th=th, end=True)
    #     #         else:
    #     #             await self.stitch(x = x, y = pos, th=th, end=False)

    #     if self.pattern_traj is not None:
    #         for i, (x, y, th) in enumerate(self.pattern_traj):

    #             end = i == len(self.pattern_traj) - 1

    #             await self.stitch(x=x, y=y, th=th, end=end)

    #     return response

    async def stitch_pattern_cb(self, request, response):

        if not self.fabric_calibrated:
            self.get_logger().error('Fabric not calibrated')
            return response

        if self.pattern_traj is None or not self.pattern_traj.poses:
            self.get_logger().error('No pattern received')
            return response

        poses = self.pattern_traj.poses

        # Get calibrated stitch origin
        origin = self.get_originTF()[:2, 3]

        # Get first point of pattern
        start = np.array([
            poses[0].position.x,
            poses[0].position.y
        ])

        # Calculate translation
        offset = origin - start

        for i, pose in enumerate(poses):

            x = float(pose.position.x + offset[0])
            y = float(pose.position.y + offset[1])

            q = pose.orientation
            heading = np.degrees(2 * np.arctan2(q.z, q.w))

            th = heading - 90
            th = (th + 180) % 360 - 180

            end = i == len(poses) - 1

            await self.stitch(x=x, y=y, th=th, end=end)
                # for i, pose in enumerate(poses):

        #     x = pose.position.x
        #     y = pose.position.y

        #     # Convert quaternion to heading in degrees
        #     q = pose.orientation
        #     heading = np.degrees(2 * np.arctan2(q.z, q.w))

        #     # Align needle with direction of travel
        #     th = heading - 90
        #     th = (th + 180) % 360 - 180

        #     end = i == len(poses) - 1

        #     await self.stitch(x=x, y=y, th=th, end=end)

        return response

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