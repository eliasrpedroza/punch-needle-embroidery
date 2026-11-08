"""Sample task node that uses MotionPlanningInterface."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from motion_planning.motion_planning_interface import MotionPlanningInterface
from std_srvs.srv import Empty
from geometry_msgs.msg import Point, Quaternion
class PickNode(Node):
    """Sample task node."""

    def __init__(self):
        super().__init__('pick_node')
        group = self.declare_parameter('group_name', 'fer_manipulator').value
        frame = self.declare_parameter('base_frame', 'fer_link0').value
        self.mpi = MotionPlanningInterface(self, group, frame)

        # create pick service
        self.pick_service = self.create_service(Empty, 'pick', self.pick_cb, 10)


    async def pick_cb(self, request, response):
        planner = self.mpi.planner

        await planner.plan_joint_goal({'fer_joint1':0.5}, execute=True)

        await planner.plan_named_goal('ready', execute=True)

        await planner.plan_pose_goal(
            position=Point(
                x=0.4,
                y = 0.0,
                z=0.4
            ),
            orientation=Quaternion(
                x=1.0,
                y=0.0,
                z=0.0,
                w=0.0
            ),
            execute=True
        )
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
