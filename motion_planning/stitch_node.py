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
        #pattern

        # Services -----------------------------------------
        self.setup_srv = self.create_service(Empty, 'setup', self.setup_cb)
        self.test_srv = self.create_service(Empty, 'test', self.test_cb)
        self.single_stitch_srv = self.create_service(Empty, 'single_stitch', self.single_stitch_cb)
        self.stitch_pattern_srv = self.create_service(Empty, 'stitch_pattern', self.stitch_pattern_cb)
        self.stitch_drawing_srv = self.create_service(Empty, 'stitch_drawing', self.stitch_drawing_cb)
        self.reset_srv = self.create_service(Empty, 'reset', self.reset_cb)

        # Parameters ---------------------------------------
        self.declare_parameter('needle_offset', [0., 0., 0.113866])
        self.declare_parameter('stitch_depth', 0.034)
        self.declare_parameter('stitch_clearance', 0.002)
        self.declare_parameter('travel_clearance', 0.02)
        self.declare_parameter('stitch_length', 0.004)

        self.declare_parameter('stitch_origin', [0.2, 0.2, 0.0])

        self.needle_offset = self.get_parameter('needle_offset').value
        self.stitch_depth = self.get_parameter('stitch_depth').value
        self.stitch_clearance = self.get_parameter('stitch_clearance').value
        self.travel_clearance = self.get_parameter('travel_clearance').value
        self.stitch_length = self.get_parameter('stitch_length').value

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

    def pattern_cb(self, msg):
        self.pattern_traj = msg

    # async def stitch(self, x, y, th):
    #     if self.fabric_calibrated:
    #         world_stitchoriginTF = self.get_originTF()

    #         self.get_logger().info('entering single stitch')

    #         # 0. Bring needle above fabric
    #         fabric_stich_pose = Point(
    #             x=x, y=y, z=world_stitchoriginTF[2,3] + self.stitch_clearance
    #         )
    #         await self.planner.plan_cartesian(
    #             [Pose(position=fabric_stich_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
    #             max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
    #         )

    #         # 1. Move to next XY position
    #         forward_fabric_stich_pose = Point(
    #             x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3]+self.stitch_length, z=world_stitchoriginTF[2,3] + self.stitch_clearance
    #         )
    #         await self.planner.plan_cartesian(
    #             [Pose(position=forward_fabric_stich_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
    #             max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
    #         )

    #         # 2. Pierce
    #         fabric_pierce_pose = Point(
    #             x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3]+self.stitch_length, z=world_stitchoriginTF[2,3] - self.stitch_depth
    #         )
    #         await self.planner.plan_cartesian(
    #             [Pose(position=fabric_pierce_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
    #             max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
    #         )

    #         # 3. Bring needle above fabric
    #         fabric_stich_pose2 = Point(
    #             x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3]+self.stitch_length, z=world_stitchoriginTF[2,3] + self.stitch_clearance
    #         )
    #         await self.planner.plan_cartesian(
    #             [Pose(position=fabric_stich_pose2)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
    #             max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
    #         )

    #     return 


    async def fabric_z_calibration(self):

        #self.T_world_stitchorigin = self.lookup_T('world', 'stitch_origin')

        # Temporary stitch origin until CV is implemented
        self.T_world_stitchorigin = np.array([
            [1., 0., 0., -0.158763],
            [0., 1., 0.,  0.382547],
            [0., 0., 1.,  0.158369],
            [0., 0., 0.,  1.      ]
        ])


        x, y, z = map(float, self.T_world_stitchorigin[:3, 3])

        orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

        # 0. Start from the ready pose
        await self.planner.plan_joint_goal(self.ready, execute=True)

        # 1. Move NEEDLE directly above stitch origin (0.1m above)
        above_fabric_pose = Point(x=x, y=y, z=z + 0.1)

        await self.planner.plan_pose_goal(
            above_fabric_pose, orientation=orientation,
            max_velocity_scaling_factor=0.2, max_acceleration_scaling_factor=0.2,
            tool='needle', execute=True
        )

        # 2. Move NEEDLE down to estimated fabric height + travel clearance
        pre_fabric_contact_pose = Point(x=x, y=y, z=z + self.travel_clearance)

        await self.planner.plan_cartesian(
            [Pose(position=pre_fabric_contact_pose)],orientation=orientation,
            max_velocity_scaling_factor=0.05, max_acceleration_scaling_factor=0.05,
            tool='needle', execute=True
        )

        # 3. Move NEEDLE down to estimated fabric height - stitch depth, Trajectory will stop once needle contacts fabric
        fabric_contact_pose = Point(x=x, y=y, z=z - self.stitch_depth/3)

        contact_result = await self.planner.plan_until_contact(
            [Pose(position=fabric_contact_pose)], orientation=orientation,
            max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01,
            tool='needle',execute=True
        )

        if contact_result:
            # Get current pose of needle
            world_needleTF = self.get_needleTF()

            # Update fabric height
            self.T_world_stitchorigin[2, 3] = world_needleTF[2, 3]
            return True

        else:
            self.get_logger().error('Fabric contact not detected')
            return False
      

    async def initial_stitch(self):
        self.get_logger().info('entering initial stitch')
        if not self.fabric_calibrated:
            raise RuntimeError('Fabric has not been calibrated')

        world_stitchoriginTF = self.get_originTF()

        # 0. Pierce the fabric CARTESIAN PLANNING -----------------------------------------------------------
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

        if self.fabric_calibrated:
            await self.initial_stitch()

        return response

        
    async def single_stitch_cb(self, request, response):
        if self.fabric_calibrated:
            world_stitchoriginTF = self.get_originTF()

            self.get_logger().info('entering single stitch')

            # 0. Bring needle above fabric
            fabric_stich_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_stich_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
            )

            # 1. Move to next XY position
            forward_fabric_stich_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3]+self.stitch_length, z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=forward_fabric_stich_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
            )

            # 2. Pierce
            fabric_pierce_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3]+self.stitch_length, z=world_stitchoriginTF[2,3] - self.stitch_depth
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_pierce_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
            )

            # 3. Bring needle above fabric
            fabric_stich_pose2 = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3]+self.stitch_length, z=world_stitchoriginTF[2,3] + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_stich_pose2)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
            )

        return response
        
    async def stitch_pattern_cb(self, request, response):
        if self.fabric_calibrated:
            pass

    async def stitch_drawing_cb(self, request, response):
        if self.fabric_calibrated:
            pass


    async def reset_cb(self, request, response):
        """
        Steps
            1. Pull robot above fabric
            2. Send robot back to starting position
        """
        pass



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