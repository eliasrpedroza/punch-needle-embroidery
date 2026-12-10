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

UR_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


class PickNode(Node):
    """Sample task node."""

    def __init__(self):
        super().__init__('pick_node')
        group = self.declare_parameter('group_name', 'ur_manipulator').value
        frame = self.declare_parameter('base_frame', 'base_link').value
        # Scene in base_frame, defaults as in config/scene_setting.yaml
        self.declare_parameter('obstacle.position', [0.0, 0.40, 0.099])
        self.declare_parameter('obstacle.size', [0.1, 0.1, 0.2])
        self.declare_parameter('object.position', [-0.20, 0.40, 0.0245])
        self.declare_parameter('object.size', [0.0502, 0.0502, 0.0509])
        self.declare_parameter('table.position', [0.0, 0.11, -0.016])
        self.declare_parameter('table.size', [0.662, 0.97, 0.03])
        self.declare_parameter('place.position', [0.20, 0.40, 0.035])
        self.mpi = MotionPlanningInterface(self, group, frame)

        self.object_pos = self.get_parameter('object.position').value
        self.place_pos = self.get_parameter('place.position').value
        self.obstacle_pos = self.get_parameter('obstacle.position').value
        self.obstacle_size = self.get_parameter('obstacle.size').value
        self.grasp_force = self.declare_parameter('grasp_force', 20.0).value  # N
        # True: abort the pick if nothing is grasped; False: warn and continue
        self.strict_grasp = self.declare_parameter('strict_grasp', False).value
        # Start and end pose: UR's test_configuration rounded to 90 deg, elbow up, tool down
        positions = self.declare_parameter(
            'ready_joints', [1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
        ).value
        self.ready = dict(zip(UR_JOINTS, positions))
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
        gripper = self.mpi.gripper

        # 0. Start from the ready pose, so the arm reaches the object elbow up
        await planner.plan_joint_goal(self.ready, execute=True)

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
        await gripper.release()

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
        # Close until the fingers meet the object, holding it with grasp_force
        await gripper.grasp(effort=self.grasp_force, strict=self.strict_grasp)

        # Height that clears the obstacle top by 0.1 m, for carrying and retreating
        clear_z = self.obstacle_pos[2] + self.obstacle_size[2] / 2.0 + 0.1

        # 5. Lifts the object above the obstacle height, Attaches a rectangle to the end-effector
        await self.sleep(0.5)
        await self.mpi.scene.attach_collision_object('object')
        postgrasp_pose_low = Pose(
            position=Point(x=self.object_pos[0], y=self.object_pos[1], z=clear_z)
        )
        await planner.plan_cartesian(
            [postgrasp_pose_low], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 6. Moves the object to the place position, on the other side of the obstacle
        await self.sleep(0.5)
        postgrasp_pose_other_side = Point(
            x=self.place_pos[0],
            y=self.place_pos[1],
            z=self.place_pos[2],
        )
        await planner.plan_pose_goal(
            postgrasp_pose_other_side,
            orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0),
            execute=True,
        )

        # 7. Releases the object and detaches the rectangle
        await self.sleep(0.5)
        # open first while the object is still attached (fingers are touch_links), then detach;
        # detaching first makes the object a world obstacle between the fingers
        await gripper.release()
        await self.mpi.scene.detach_object('object')

        # retreat straight up to above the obstacle, so the path back to ready passes over it
        # instead of grazing its side
        retreat = Pose(position=Point(x=self.place_pos[0], y=self.place_pos[1], z=clear_z))
        await planner.plan_cartesian(
            [retreat], orientation=Quaternion(x=1.0, y=0.0, z=0.0, w=0.0), execute=True
        )

        # 8. Go back to ready pose
        await self.sleep(0.5)
        await self.mpi.scene.allow_finger_contact(False)
        await planner.plan_joint_goal(self.ready, execute=True)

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
