"""Run edge extraction on cv color images to copy a drawn path."""
# citation for https://cvexplained.wordpress.com/2020/06/01/edge-detection/
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from cv_bridge import CvBridge
import cv2


# basic processing pipeline helpers
RESIZE = (256, 256)

def load_test_jpeg(dir, resize, img_size=RESIZE):
    """Load jpeg from file directory and return image read by cv2."""
    
    img = cv2.imread(str(dir), 1)
    if img is None:
        raise
    if resize:
        img = cv2.resize(img, img_size)

    return img




class EdgeExtract(Node):
    """docstring"""

    def __init__(self):
        """docstring"""
        super().__init__('edge_extract')

        # Cv bridge to subscribe to realsense topics
        self.bridge = CvBridge()

        # Parameters

        # Class attributes

        # Subscribers

        # Publishers

        # Services

        # Clients?

    def line_path(self):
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
