import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class EdgeExtract(Node):
    pass


def main(args=None):
    """Spin node until user interrupt."""
    try:
        with rclpy.init(args=args):
            node = EdgeExtract()
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
