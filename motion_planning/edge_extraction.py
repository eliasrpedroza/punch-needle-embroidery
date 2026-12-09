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


@dataclass
class Config:
    """Data class to load from TOML file"""
    # Default instance values. Adding resolution params here could be helpful
    T_low: int = 100
    T_high: int = 200
    aperture_idx: int = 0
    gaussian_blurring: int = 5

    @classmethod
    def from_toml(cls, path):
        """Read a TOML file into a Config (assumes integers)."""
        data = tomlkit.parse(Path(path).read_text()).unwrap()
        return cls(**{k: int(v) for k, v in data.items()})

    def save_toml(self, path):
        """Write the Config to a TOML file."""
        p = Path(path)
        doc = tomlkit.parse(p.read_text()) if p.exists() else tomlkit.document()
        doc.update({k: int(v) for k, v in asdict(self).items()})
        p.write_text(tomlkit.dumps(doc))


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
        # ai citation
        share_dir = Path(get_package_share_directory('motion_planning'))
        self.config_path = share_dir / 'config' / 'tuning_params.toml'
        self.image_path = share_dir / 'jpegs' / 'logo.jpeg'
        # end ai citation
        self.cfg = Config.from_toml(self.config_path)
        self.T_min = self.get_parameter('T_min').value
        self.T_max = self.get_parameter('T_max').value
        self.parser = argparse.ArgumentParser(description='Interactive Hysterisis Tuning')
        self.resize = (256, 256)
        self.params = {
            'T Low': [self.cfg.T_low, 800],
            'T High': [self.cfg.T_high, 800],
            'aperture_idx': [0,2],
            'gaussian_blurring': [0,12]
        }
        self.window_threshold_name = 'Threshold Tuner'

        # Load saved vals from YAML when starting node
        self.load_from_yaml()

        # Callback to update local vars and autosave when sliders move
        self.add_on_set_parameters_callback(self.on_parameter_change)

        # Subscribers
        self._tune_cv_srv = self.create_service(Empty, 'tune_cv', self.tune_cv_callback)

        # Publishers

        # Services

        # Clients?



    def load_test_jpeg(self, dir, do_resize=True):
        """Load jpeg from file directory and return image read by cv2 (resize to stich res)."""
        img = cv2.imread(str(dir), 1)
        if img is None:
            raise FileNotFoundError(f"Could not read {dir}")
        if do_resize:
            img = cv2.resize(img, self.resize)

        return img

    def make_callback(self, name):
        """Create a trackbar callback that keeps low < high."""
        is_low = 'Low' in name
        is_pair = is_low or 'High' in name
        partner = name.replace('Low', 'High') if is_low else name.replace('High', 'Low')

        def callback(val):
            if is_pair:
                if is_low:
                    val = min(val, self.params[partner][0] - 1)
                else:
                    val = max(val, self.params[partner][0] + 1)
            val = max(0, min(val, self.params[name][1]))
            self.params[name][0] = val
            cv2.setTrackbarPos(name, self.window_threshold_name, val)
        return callback

    def tune_edges(self):
        """Open tuning windows and sliders, save tuned params to TOML file."""
        apertures = [3,5,7]
        cv2.namedWindow(self.window_threshold_name, cv2.WINDOW_NORMAL)
        for name, (val, max) in self.params.items():
            cv2.createTrackbar(name, self.window_threshold_name, val, max, self.make_callback(name))

        frame = self.load_test_jpeg(dir=self.image_path, do_resize=False)
        print(f"Keys: q = quit (without saving), s = save to config file")

        while True:
            self.cfg.T_low = self.params['T Low'][0]
            self.cfg.T_high = self.params['T High'][0]
            self.cfg.aperture_idx = self.params['aperture_idx']
            self.cfg.gaussian_blurring = self.params['gaussian_blurring'][0]
        
            # Run edge detection pipeline, ensure gaussian blurring kernal is odd
            k = self.cfg.gaussian_blurring
            if k > 0:
                blurred = cv2.GaussianBlur(frame, (2 * k + 1, 2 * k + 1), 0)
            else:
                blurred = frame

            apertureSize = apertures[self.cfg.aperture_idx]                
            edges = cv2.Canny(blurred, self.cfg.T_low, self.cfg.T_high, apertureSize=apertureSize)   
            cv2.imshow(self.window_threshold_name, edges)

            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                break
            elif key == ord('s'):
                self.cfg.save_toml(self.config_path)
                print("Saved:", self.cfg)

        cv2.destroyAllWindows

    def edge_cv_pipeline(self, frame):
        pass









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
