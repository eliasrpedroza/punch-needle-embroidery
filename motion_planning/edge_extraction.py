"""Run edge extraction on cv color images to copy a drawn path."""
# citation for https://cvexplained.wordpress.com/2020/06/01/edge-detection/
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from cv_bridge import CvBridge
import cv2
import argparse
import yaml
from rclpy.parameter import Parameter
from rcl_interfaces.msg import ParameterDescriptor, IntegerRange, SetParametersResult
from dataclasses import dataclass, asdict
import tomlkit
from std_srvs.srv import Empty
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from tuning import Config, VisionPipeline


class EdgeExtract(Node):
    """docstring"""

    def __init__(self):
        """docstring"""
        super().__init__('edge_extract')

        # Cv bridge to subscribe to realsense topics
        self.bridge = CvBridge()

        # Class attributes
        # ai citation
        share_dir = Path(get_package_share_directory('motion_planning'))
        self.config_path = share_dir / 'config' / 'tuning_params.toml'
        # end ai citation
        self.pipe = VisionPipeline(config_path=self.config_path)
        self.cfg = Config.from_toml(self.config_path)

        # Subscribers
        self._tune_cv_srv = self.create_service(Empty, 'tune_cv', self.tune_cv_callback)

        # Publishers

        # Services

        # Clients?



   
    # def declare_int_slider(self, name, default, min, max, description, step=1):
    #     """Helper to create rqt_reconfigure sliders."""
    #     descriptor = ParameterDescriptor(description=description, 
    #                                      integer_range=[IntegerRange(from_value=min, to_value=max, step=step)])
    #     self.declare_parameter(name, default, descriptor)

    # def on_param_change(self, params):
    #     """Helper to update params when slider is moved in rqt_reconfigure."""
    #     overrides = {}
    #     for param in params:
    #         if hasattr(self, param.name):
    #             setattr(self, param.name, param.value)
    #         overrides[param.name] = param.value
    #         self.get_logger().info(f"Updated {param.name} to {param.value}")

    #     # Auto save
    #     if not self.loading_from_yaml:
    #         self.save_to_yaml(updated_overrides=overrides)

    # def load_from_yaml(self):
    #     """Manually loads yaml params."""
    #     # Assume yaml exists and params exist within yaml
    #     with open(self.yaml_path, 'r') as f:
    #         data = yaml.safe_load(f)

    #     ros_params = data.get(self.get_name(), {})

    # def save_to_yaml(self, updated_overrides=None):
    #     """Rewrite yaml with updated parameters."""
    #     # Save the current parameter dict before checking overrides
    #     param_dict = {name: param.value for name, param in self.parameters.items()}

    #     if updated_overrides is not None:
    #         param_dict.update(updated_overrides)

    #     yaml_format = {self.get_name(): {'ros_parameters': param_dict}}

    #     with open(self.yaml_path, 'w') as f:
    #         yaml.safe_dump(yaml_format, f, default_flow_style=False)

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
