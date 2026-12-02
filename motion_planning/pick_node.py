"""Sample task node that uses MotionPlanningInterface."""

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
        self.obstacle_pos = self.get_parameter('obstacle.position').value
        self.obstacle_size = self.get_parameter('obstacle.size').value
        self.grasp_width = self.declare_parameter('grasp_width', self.object_size[1]).value
        self.grasp_force = self.declare_parameter('grasp_force', 20.0).value
        # create pick service
        self.pick_service = self.create_service(Empty, 'pick', self.pick_cb)

    # BEGIN_CITATION [5]
    async def sleep(self, seconds: float):
        """Wait without blocking the executor."""
        done = Future()
        timer = self.create_timer(
            seconds, lambda: done.set_result(None), callback_group=MutuallyExclusiveCallbackGroup()
        )
        await done
        self.destroy_timer(timer)

    async def pick_cb(self, request, response):
        # Load table, object, and obstacle into MoveIt before any motion is planned
        loaded = await self.mpi.scene.load_scene()
        if not loaded:
            self.get_logger().warning('Scene (table, object, and obstacle) not loaded!')

        planner = self.mpi.planner
        hand = self.mpi.hand

        # 1. Moves the arm directly above the object
        await self.sleep(0.5)
        pregrasp_pose_high = Point(
            x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2] + 0.4
        )
        await planner.plan_pose_goal(
            pregrasp_pose_high, orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 2. Opens the gripper
        await self.sleep(0.5)
        await hand.plan_joint_goal(
            {'fer_finger_joint1': 0.034},
            tolerance=0.0001,
            execute=True,
            grasp_force=self.grasp_force,
            max_velocity_scaling_factor=0.01,
            max_acceleration_scaling_factor=0.01,
        )

        await self.mpi.scene.allow_finger_contact()

        # 3. Moves directly downwards until the object is between the grippers
        await self.sleep(0.5)
        pregrasp_pose_low = Pose(
            position=Point(x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2])
        )
        await planner.plan_cartesian(
            [pregrasp_pose_low], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 4. Closes the gripper
        await self.sleep(0.5)
        await hand.plan_joint_goal(
            # The driver doubles the finger position to obtain the expected object width.
            {'fer_finger_joint1': self.grasp_width / 2.0},
            tolerance=0.0001,
            execute=True,
            grasp_force=self.grasp_force,
            # Continue on timeout as requested; this does not confirm a successful grasp.
            allow_timeout=True,
            # Lengthen the planned duration to give the real gripper more execution time.
            max_velocity_scaling_factor=0.01,
            max_acceleration_scaling_factor=0.01,
        )

        # 5. Lifts the object slightly off the table, Attaches a rectangle to the end-effector
        await self.sleep(0.5)
        await self.mpi.scene.attach_collision_object('object')
        postgrasp_pose_low = Pose(
            position=Point(x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2] + 0.2)
        )
        await planner.plan_cartesian(
            [postgrasp_pose_low], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 7. Moves the object to the other side of the obstacle
        await self.sleep(0.5)
        postgrasp_pose_other_side = Point(
            x=self.object_pos[0],
            y=-self.object_pos[1],
            z=self.object_pos[2],
        )
        await planner.plan_pose_goal(
            postgrasp_pose_other_side,
            orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),
            execute=True,
        )

        # 8. Releases the object and detaches the rectangle
        await self.sleep(0.5)
        # open first while the object is still attached (fingers are touch_links), then detach;
        # detaching first makes the object a world obstacle between the fingers
        await hand.plan_joint_goal(
            {'fer_finger_joint1': 0.034},
            tolerance=0.0001,
            execute=True,
            grasp_force=self.grasp_force,
            max_velocity_scaling_factor=0.01,
            max_acceleration_scaling_factor=0.01,
        )
        await self.mpi.scene.detach_object('object')

        # retreat straight up to above the obstacle, so the path back to ready passes over it
        # instead of grazing its side
        retreat_z = self.obstacle_pos[2] + self.obstacle_size[2] / 2.0 + 0.1
        retreat = Pose(
            position=Point(x=self.object_pos[0], y=-self.object_pos[1], z=retreat_z)
        )
        await planner.plan_cartesian(
            [retreat], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 9. Go back to ready pose
        await self.sleep(0.5)
        await self.mpi.scene.allow_finger_contact(False)
        await planner.plan_named_goal('ready', execute=True)

        self.get_logger().info('Pick and place completed successfully')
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
