"""Sample task node that uses MotionPlanningInterface."""

from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from geometry_msgs.msg import Quaternion
from motion_planning.motion_planning_interface import MotionPlanningInterface
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_srvs.srv import Empty
from rclpy.task import Future
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from moveit_msgs.msg import RobotState as RobotStateMsg
from sensor_msgs.msg import JointState

class PickNode(Node):
    """Sample task node."""

    def __init__(self):
        super().__init__('pick_node')
        group = self.declare_parameter('group_name', 'fer_manipulator').value
        frame = self.declare_parameter('base_frame', 'fer_link0').value
        self.declare_parameter('obstacle.position', [0.6, -0.2, 0.2])
        self.declare_parameter('obstacle.size', [0.2, 0.2, 0.4])
        self.declare_parameter('object.position', [0.4, 0.4, 0.05])
        self.declare_parameter('object.size', [0.05, 0.05, 0.1])
        self.declare_parameter('table.position', [0.0, 0.0, 0.0])
        self.declare_parameter('table.size', [1.0, 0.6, 0.1])
        self.mpi = MotionPlanningInterface(self, group, frame)

        self.object_pos = self.get_parameter('object.position').value
        self.object_size = self.get_parameter('object.size').value
        # create pick service
        self.pick_service = self.create_service(Empty, 'pick', self.pick_cb)

    # BEGIN_CITATION [5]
    async def sleep(self, seconds: float):
        """Wait without blocking the executor."""
        done = Future()
        timer = self.create_timer(seconds, lambda: done.set_result(None),
                                    callback_group=MutuallyExclusiveCallbackGroup())
        await done
        self.destroy_timer(timer)

    def finger_start_state(self) -> RobotStateMsg:
        """
        Return the current finger state clamped into the joint limits [0, 0.04].

        The real gripper can read slightly below 0 (e.g. -1e-7) when fully closed, which
        MoveIt rejects as a start state out of bounds, so plan the hand from a clamped state.
        """
        js = self.mpi.robot_state.get_joint_state()
        f = js.position[list(js.name).index('fer_finger_joint1')]
        f = min(max(f, 0.0), 0.04)
        return RobotStateMsg(
            is_diff=True,  # only override the fingers, arm joints stay current
            joint_state=JointState(
                name=['fer_finger_joint1', 'fer_finger_joint2'], position=[f, f]
            ),
        )
    # END_CITATION

    async def pick_cb(self, request, response):
        # Load table, object, and obstacle into MoveIt before any motion is planned
        loaded = await self.mpi.scene.load_scene()
        if not loaded:
            self.get_logger().warning('Scene (table, object, and obstacle) not loaded!')

        planner = self.mpi.planner
        hand = self.mpi.hand

        # 1. Moves the arm directly above the object
        await self.sleep(0.5)
        pregrasp_pose_high = Point(x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2] + 0.4)
        await planner.plan_pose_goal(pregrasp_pose_high, 
                                     orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),
                                     execute=True)

        # 2. Opens the gripper
        await self.sleep(0.5)
        await hand.plan_joint_goal({'fer_finger_joint1': 0.034}, execute=True, tolerance=1e-4,
                                   start_state=self.finger_start_state())

        # 3. Moves directly downwards until the object is between the grippers
        await self.sleep(0.5)
        pregrasp_pose_low = Pose(position=Point(x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2]))
        await planner.plan_cartesian([pregrasp_pose_low], execute=True,
                                     orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0))

        # 4. Closes the gripper
        await self.sleep(0.5)
        await hand.plan_joint_goal({'fer_finger_joint1': 0.02}, execute=True, tolerance=1e-4,
                                   start_state=self.finger_start_state())

        # 5. Lifts the object slightly off the table, Attaches a rectangle (roughly corresponding to the size of the object) to the end-effector
        await self.sleep(0.5)
        await self.mpi.scene.attach_collision_object("object")
        postgrasp_pose_low = Pose(position=Point(x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2] + 0.2))
        await planner.plan_cartesian([postgrasp_pose_low], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True)

        # 7. Moves the object to the other side of the obstacle
        await self.sleep(0.5)
        postgrasp_pose_other_side = Point(
            x=self.object_pos[0],
            y=-self.object_pos[1],
            z=self.object_pos[2],
        )
        await planner.plan_pose_goal(postgrasp_pose_other_side, orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True)

        # 8. Releases the object and detaches the rectangle
        await self.sleep(0.5)
        # open first while the object is still attached (fingers are touch_links), then detach;
        # detaching first makes the object a world obstacle between the fingers
        await hand.plan_joint_goal({'fer_finger_joint1': 0.034}, execute=True, tolerance=1e-4,
                                   start_state=self.finger_start_state())
        await self.mpi.scene.detach_object("object")

        # retreat straight up before planning elsewhere, the open fingers still surround the object
        retreat = Pose(
            position=Point(x=self.object_pos[0], y=-self.object_pos[1], z=self.object_pos[2] + 0.1)
        )
        await planner.plan_cartesian(
            [retreat], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 9. Go back to ready pose
        await self.sleep(0.5)
        await planner.plan_named_goal('ready', execute=True)

        await self.sleep(0.5)
        # close to 0.001 instead of 0 so the real gripper does not read a negative width
        await hand.plan_joint_goal({'fer_finger_joint1': 0.001}, execute=True, tolerance=1e-4,
                                   start_state=self.finger_start_state())
        # await planner.plan_pose_goal(
        #     position=Point(x=0.4, y=0.0, z=0.4),
        #     orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),
        #     execute=True,
        # )
        
        return response




def main(args=None):
    """Spin node until user interrupt."""
    try:
        with rclpy.init(args=args):
            node = PickNode()
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
