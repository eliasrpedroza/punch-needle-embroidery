"""Sample task node that uses MotionPlanningInterface."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from motion_planning_interface import MotionPlanningInterface

class PickNode(Node):
    """Sample task node."""

    def __init__(self):
        super().__init__('pick_node')
        group = self.declare_parameter('group_name', 'fer_manipulator').value
        frame = self.declare_parameter('base_frame', 'fer_link0').value
        self.mpi = MotionPlanningInterface(self, group, frame)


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
