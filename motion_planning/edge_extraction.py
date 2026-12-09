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




# basic processing pipeline helpers
parser = argparse.ArgumentParser(description='Interactive Hysterisis Tuning')
RESIZE = (256, 256)
params = {
    'Low T': [0, 800],
    'High T': [0, 800]
}
window_threshold_name = 'Threshold Tuner'

def load_test_jpeg(dir, resize, img_size=RESIZE):
    """Load jpeg from file directory and return image read by cv2 (resize to stich res)."""
    
    img = cv2.imread(str(dir), 1)
    if img is None:
        raise
    if resize:
        img = cv2.resize(img, img_size)

    return img

def make_callback(name):
    """Create a trackbar callback that keeps low < high."""
    is_low = name.startswith('Low')
    partner = name.replace('Low', 'High') if is_low else name.replace('High', 'Low')

    def callback(val):
        if is_low:
            val = min(val, params[partner][0] - 1)
        else:
            val = max(val, params[partner][0] + 1)
        val = max(0, min(val, params[name][1]))
        params[name][0] = val
        cv2.setTrackbarPos(name, window_threshold_name, val)
    return callback

def tune_edges():
    apertures = [3,5,7]
    cv2.namedWindow(window_threshold_name, cv2.WINDOW_NORMAL)
    for name, (val, max) in params.items():
        cv2.createTrackbar(name, window_threshold_name, val, max, make_callback(name))

    frame = load_test_jpeg(dir='/jpegs/logo.jpeg', resize=False)

    while True:
        cfg.lower = (params['Low Y'][0],  params['Low Cr'][0],  params['Low Cb'][0])
        cfg.upper = (params['High Y'][0], params['High Cr'][0], params['High Cb'][0])

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        elif key == ord('s'):
            cfg.save_toml(args.config)
            print("Saved:", cfg)




class EdgeExtract(Node):
    """docstring"""

    def __init__(self):
        """docstring"""
        super().__init__('edge_extract')

        # Cv bridge to subscribe to realsense topics
        self.bridge = CvBridge()

        # Parameters
        self.declare_int_slider('T_min', 0, 0, 800, 'Minimum Hysterisis Threshold')
        self.declare_int_slider('T_max', 800, 0, 800, 'Maximum Hysterisis Threshold')
        
        # Class attributes
        self.T_min = self.get_parameter('T_min').value
        self.T_max = self.get_parameter('T_max').value

        # Load saved vals from YAML when starting node
        self.load_from_yaml()

        # Callback to update local vars and autosave when sliders move
        self.add_on_set_parameters_callback(self.on_parameter_change)

        # Subscribers

        # Publishers

        # Services

        # Clients?


    def declare_int_slider(self, name, default, min, max, description, step=1):
        """Helper to create rqt_reconfigure sliders."""
        descriptor = ParameterDescriptor(description=description, 
                                         integer_range=[IntegerRange(from_value=min, to_value=max, step=step)])
        self.declare_parameter(name, default, descriptor)

    def on_param_change(self, params):
        """Helper to update params when slider is moved in rqt_reconfigure."""
        overrides = {}
        for param in params:
            if hasattr(self, param.name):
                setattr(self, param.name, param.value)
            overrides[param.name] = param.value
            self.get_logger().info(f"Updated {param.name} to {param.value}")

        # Auto save
        if not self.loading_from_yaml:
            self.save_to_yaml(updated_overrides=overrides)

    def load_from_yaml(self):
        """Manually loads yaml params."""
        # Assume yaml exists and params exist within yaml
        with open(self.yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        ros_params = data.get(self.get_name(), {})

    def save_to_yaml(self, updated_overrides=None):
        """Rewrite yaml with updated parameters."""
        # Save the current parameter dict before checking overrides
        param_dict = {name: param.value for name, param in self.parameters.items()}

        if updated_overrides is not None:
            param_dict.update(updated_overrides)

        yaml_format = {self.get_name(): {'ros_parameters': param_dict}}

        with open(self.yaml_path, 'w') as f:
            yaml.safe_dump(yaml_format, f, default_flow_style=False)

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
