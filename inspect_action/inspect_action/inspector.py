from rclpy.executors import ExternalShutdownException
import rclpy

class Inspector(Node):
    """"""
    def __init__(self):
        """"""

def main(args=None):
    """Spin node until user interrupt."""
    try:
        with rclpy.init(args=args):
            node = Inspector()
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main(sys.argv)
