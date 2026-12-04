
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
import numpy as np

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
        self.setup_service = self.create_service(Empty, 'setup', self.setup_cb)
        
        #stitch

        #reset

        #test_pose

        # Parameters ---------------------------------------
        self.declare_parameter('needle_offset', [0., 0., 0.113866])
        self.declare_parameter('handle_offset', [0., -0.0275, 0.024])
        self.declare_parameter('stitch_depth', 0.034)
        self.declare_parameter('stitch_clearance', 0.002)
        self.declare_parameter('travel_clearance', 0.02)

        self.declare_parameter('fabric_surface_offset', 0.2)
        self.declare_parameter('stitch_origin', [0.2, 0.2, 0.0])

        self.needle_offset = self.get_parameter('needle_offset').value
        self.handle_offset = self.get_parameter('handle_offset').value
        self.stitch_depth = self.get_parameter('stitch_depth').value
        self.stitch_clearance = self.get_parameter('stitch_clearance').value
        self.travel_clearance = self.get_parameter('travel_clearance').value

        self.fabric_surface_offset = self.get_parameter('fabric_surface_offset').value
        self.stitch_origin = self.get_parameter('stitch_origin').value

        group = self.declare_parameter('group_name', 'ur_manipulator').value
        frame = self.declare_parameter('base_frame', 'base_link').value

        self.mpi = MotionPlanningInterface(self, group, frame)
        self.planner = self.mpi.planner
        self.gripper = self.mpi.gripper

        # Allows us to use different tools as EE frames for planning motion
        self.planner.tool_offsets['needle'] = self.needle_offset
        self.planner.tool_offsets['handle'] = self.handle_offset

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

        self.T_gripper_needle = np.array([
            [1, 0, 0, self.needle_offset[0]],
            [0, 1, 0, self.needle_offset[1]],
            [0, 0, 1, self.needle_offset[2]],
            [0, 0, 0, 1]
        ])

        self.T_gripper_handle = np.array([
            [1, 0, 0, self.handle_offset[0]],
            [0, 1, 0, self.handle_offset[1]],
            [0, 0, 1, self.handle_offset[2]],
            [0, 0, 0, 1]
        ])

        self.T_frameedge_fabricsurface = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, self.fabric_surface_offset],
            [0, 0, 0, 1]
        ])


        self.T_fabricsurface_stitchorigin = np.array([
            [1, 0, 0, self.stitch_origin[0]],
            [0, 1, 0, self.stitch_origin[1]],
            [0, 0, 1, 0.],
            [0, 0, 0, 1]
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

        def get_handleTF(self):   
            T_world_gripper = self.lookup_T('world', 'gripper_tcp')
            return T_world_gripper@self.T_gripper_handle

        def get_surfaceTF(self):
            T_world_fabric_edge = self.lookup_T('world', 'frame_edge')
            return T_world_fabric_edge@self.T_frameedge_fabricsurface

        def get_originTF(self):
            return get_surfaceTF@self.T_fabricsurface_stitchorigin

        # CB and Helpers -----------------------------------------------

        def pattern_cb(self, msg):
            self.pattern_traj = msg

        async def fabric_z_calibration(self):
            
            world_handleTF = self.get_handleTF()
            world_frameedgeTF = self.lookup_T('world', 'frame_edge')
   
            # 0. Start from the ready pose, so the arm reaches the object elbow up ------------------------------
            await self.planner.plan_joint_goal(self.ready, execute=True)

            # 1. Moves the HANDLE directly above the frame edge starting position (0.2m above) ---------------------
            above_frame_edge = Point(
                x=world_frameedgeTF[0, 3], y=world_frameedgeTF[1, 3],z=world_frameedgeTF[2, 3]+0.2)

            await self.planner.plan_pose_goal(
                above_frame_edge, orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),    
                max_velocity_scaling_factor=0.2, max_acceleration_scaling_factor=0.2,tool='handle', execute=True
            )

            # 2. Moves the HANDLE down until at fabric height + travel clearance CARTESIAN PLANNING ----------------
            pre_frame_contact_pose = Point(
                x=world_frameedgeTF[0, 3],y=world_frameedgeTF[1, 3],z=world_frameedgeTF[2, 3] + self.travel_clearance
            )

            await self.planner.plan_cartesian(
                [Pose(position=pre_frame_contact_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.1, max_acceleration_scaling_factor=0.1, tool='handle', execute=True
            )

            # 3. Moves arm down until tool contacts frame-------------------------------------------------------


            # TODO
            #USE ur_controllers/ToolContactController-----------------------------------------------------------------------------------------------------------------
            #ADD IT TO MOTION_PLANNING FUNCTIONS
            # Then we can call it and the grippers will move down until they make contact

            # Get handle pose at contact of frame edge
            world_handleTF = self.get_handleTF()

            # Update frame edge height using measured handle height
            self.T_world_frameedge[2, 3] = world_handleTF[2, 3]

            return True

        async def initial_stitch(self):
            
            if not self.fabric_calibrated:
                raise RuntimeError('Fabric has not been calibrated')

            world_stitchoriginTF = self.get_originTF()
   
            # 0. Start from the ready pose, so the arm reaches the object elbow up ------------------------------
            await self.planner.plan_joint_goal(self.ready, execute=True)

            # 1. Moves the arm directly above the fabric starting position (0.2m above)  ------------------------
            above_fabric_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3]+ 0.2
            )
            await self.planner.plan_pose_goal(
                above_fabric_pose, orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),    
                max_velocity_scaling_factor=0.2, max_acceleration_scaling_factor=0.2, tool = "needle", execute=True
            )

            # 2. Moves the arm down until at fabric height + travel clearance CARTESIAN PLANNING ----------------
            fabric_start_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3]+self.travel_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_start_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.1, max_acceleration_scaling_factor=0.1, tool = "needle", execute=True
            )

            # 3. Moves the arm down until at fabric height + stitch clearance CARTESIAN PLANNING ----------------
            fabric_start_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3]+ self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_start_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.05, max_acceleration_scaling_factor=0.05, tool = "needle", execute=True
            )

            # 4. Pierce the fabric CARTESIAN PLANNING -----------------------------------------------------------
            fabric_pierce_pose = Point(
                x=world_stitchoriginTF[0,3], y=world_stitchoriginTF[1,3], z=world_stitchoriginTF[2,3] - self.stitch_depth
            )
            await self.planner.plan_cartesian(
                [Pose(position=fabric_pierce_pose)], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                max_velocity_scaling_factor=0.01, max_acceleration_scaling_factor=0.01, tool = "needle", execute=True
            )

            return

        async def setup_cb(self, request, response): 
            """
            Steps:
              1. Read fabric_frame position
              2. Robot moves to XY pos of fabric_frame + fabric_offset
              3. Robot moves down to fabric z = fabric_frame[2] + fabric_offset[2] - needle_offset
              4. Some way to verify that is correct and save in self.fabric_z
            """

            self.fabric_calibrated = await self.fabric_calibration()

            if self.fabric_calibrated:
                await self.initial_stitch()

            return response
            
        async def initial_stitch_cb(self, request, response):
            """
            Steps
              1. Robot moves to starting pos
              2. Robot moves down slowly to fabric_z
              3. Robot moves down stitch depth
              4. Robot stops
            """
            pass

        async def return_to_start_cb(self, request, response):
            """
            Steps
              1. Robot moves up to fabric_z + tolerance
              2. Robot moves back down tolerance/2
              3. Robot Orients needle to self.pattern_traj[2]
              4. Robot moves to xy of self.pattern_traj[0,1]
              5. Robot pushes down stitch_depth
              5. Repeat until pattern finished
            """
            pass

        async def return_to_start_cb(self, request, response):
            """
            Steps
              1. Pull robot above fabric
              2. Send robot back to starting position
            """
            pass
