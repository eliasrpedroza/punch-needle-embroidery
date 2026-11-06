"""Sample task node that uses MotionPlanningInterface."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class PickNode(Node):
    """Sample task node."""

    def __init__(self):
        super().__init__('pick_node')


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
