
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

        # TF -----------------------------------------------
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

        # Services -----------------------------------------
        self.fabric_calibration_service = self.create_service(Empty, 'fabric_calibration', self.fabric_calibration_cb)

        #initial_stitch
        
        #stitch_pattern

        #return_to_start


        # Parameters ---------------------------------------
        self.declare_parameter('needle_offset', 0.05)
        self.declare_parameter('fabric_offset', [0.0, 0.0, 0.0])
        self.declare_parameter('stitch_depth', 0.01)
        self.declare_parameter('stitch_clearance', 0.01)
        self.declare_parameter('travel_clearance', 0.05)

        self.needle_offset = self.get_parameter('needle_offset').value
        self.fabric_offset = self.get_parameter('fabric_offset').value
        self.stitch_depth = self.get_parameter('stitch_depth').value
        self.stitch_clearance = self.get_parameter('stitch_clearance').value
        self.travel_dist = self.get_parameter('travel_clearance').value


        group = self.declare_parameter('group_name', 'ur_manipulator').value
        frame = self.declare_parameter('base_frame', 'base_link').value

        self.mpi = MotionPlanningInterface(self, group, frame)
        self.planner = self.mpi.planner
        self.gripper = self.mpi.gripper

        self.pattern_traj = None
        self.fabric_pos = None
        self.pattern_starting_pos = None

        self.fabric_z = None
        self.tool_z = None

        # Start and end pose: UR's test_configuration rounded to 90 deg, elbow up, tool down
        positions = self.declare_parameter(
            'ready_joints', [1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
        ).value
        self.ready = dict(zip(UR_JOINTS, positions))

        # CB -----------------------------------------------

        def pattern_cb(self, msg):
            self.pattern_traj = msg

        FABRIC_FRAME_TF function


        async def fabric_calibration_cb(self, request, response): # MIGHT NOT NEED
            """
            Steps:
              1. Read fabric_frame position
              2. Robot moves to XY pos of fabric_frame + fabric_offset
              3. Robot moves down to fabric z = fabric_frame[2] + fabric_offset[2] - needle_offset
              4. Some way to verify that is correct and save in self.fabric_z
            """

            try:
                world_fabric = self.buffer.lookup_transform('world', 'fabric_frame', rclpy.time.Time())
            except tf2_ros.LookupException as e:
                self.get_logger().info(f'Lookup exception: {e}')
                return
            except tf2_ros.ConnectivityException as e:
                self.get_logger().info(f'Connectivity exception: {e}')
                return

            # Store Fabric Frame TF
            self.fabric_pos = [world_fabric.transform.translation.x,
                               world_fabric.transform.translation.y,
                               world_fabric.transform.translation.z]

            # Add in offsets from frame to fabric and tool to gripper to get fabric_z and tool_z
            self.fabric_pos += np.array(self.fabric_offset)
            self.fabric_z = self.fabric_pos[2]
            self.tool_z = self.fabric_z + self.needle_offset 
            
            # 0. Start from the ready pose, so the arm reaches the object elbow up ------------------------------
            await self.planner.plan_joint_goal(self.ready, execute=True)
    
            # 1. Moves the arm directly above the fabric frame (0.5m above) CARTESIAN PLANNING ------------------
            above_fabric_pose = Point(
                x=self.fabric_pos[0], y=self.fabric_pos[1], z=self.toolz + 0.5
            )
            await self.planner.plan_cartesian(
                [above_fabric_pose], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),    
                velocity_scaling=0.2, acceleration_scaling=0.2, execute=True
            )

            # 2. Moves the arm down until at fabric height + travel clearance CARTESIAN PLANNING ----------------
            fabric_start_pose = Point(
                x=self.fabric_pos[0], y=self.fabric_pos[1], z=self.toolz + self.travel_clearance
            )
            await self.planner.plan_cartesian(
                [fabric_start_pose], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                    velocity_scaling=0.1, acceleration_scaling=0.1, execute=True
            )

            # 3. Moves the arm down until at fabric height + stitch clearance CARTESIAN PLANNING ----------------
            fabric_start_pose = Point(
                x=self.fabric_pos[0], y=self.fabric_pos[1], z=self.toolz + self.stitch_clearance
            )
            await self.planner.plan_cartesian(
                [fabric_start_pose], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                velocity_scaling=0.05, acceleration_scaling=0.05, execute=True
            )

            # 4. Pierce the fabric CARTESIAN PLANNING -----------------------------------------------------------
            fabric_pierce_pose = Point(
                x=self.fabric_pos[0], y=self.fabric_pos[1], z=self.toolz - self.stitch_depth
            )
            await self.planner.plan_cartesian(
                [fabric_pierce_pose], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), 
                velocity_scaling=0.01, acceleration_scaling=0.01, execute=True
            )

            return
            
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
