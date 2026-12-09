"""Run edge extraction on cv color images to copy a drawn path."""
# citation for https://cvexplained.wordpress.com/2020/06/01/edge-detection/
import numpy as np
import cv2
import argparse
from dataclasses import dataclass, asdict
import tomlkit
from pathlib import Path
from ament_index_python.packages import get_package_share_directory


WINDOW_NAME = "Threshold Tuner"
APERTURES = [3, 5, 7]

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


def load_test_jpeg(self, dir, do_resize=True):
    """Load jpeg from file directory and return image read by cv2 (resize to stich res)."""
    img = cv2.imread(str(dir), 1)
    if img is None:
        raise FileNotFoundError(f"Could not read {dir}")
    if do_resize:
        img = cv2.resize(img, self.resize)
    return img


class Tuner:
    """docstring"""

    def __init__(self, image_path, config_path):
        """Load the saved config and the test image."""
        self.config_path = Path(config_path)
        self.image_path = Path(image_path)
        self.resize = (256, 256)
        self.cfg = Config.from_toml(self.config_path)
        self.params = {
            'T Low': [self.cfg.T_low, 800],
            'T High': [self.cfg.T_high, 800],
            'aperture_idx': [self.cfg.aperture_idx, len(APERTURES) - 1],
            'gaussian_blurring': [self.cfg.gaussian_blurring, 12],
        }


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
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        for name, (val, max) in self.params.items():
            cv2.createTrackbar(name, WINDOW_NAME, val, max, self.make_callback(name))

        frame = self.load_test_jpeg(dir=self.image_path, do_resize=False)
        print(f"Keys: ESC = quit (without saving), s = save to config file")

        while True:
            self.cfg.T_low = self.params['T Low'][0]
            self.cfg.T_high = self.params['T High'][0]
            self.cfg.aperture_idx = self.params['aperture_idx'][0]
            self.cfg.gaussian_blurring = self.params['gaussian_blurring'][0]
        
            # Run edge detection pipeline, ensure gaussian blurring kernal is odd
            k = self.cfg.gaussian_blurring
            if k > 0:
                blurred = cv2.GaussianBlur(frame, (2 * k + 1, 2 * k + 1), 0)
            else:
                blurred = frame

            apertureSize = APERTURES[self.cfg.aperture_idx]                
            edges = cv2.Canny(blurred, self.cfg.T_low, self.cfg.T_high, apertureSize=apertureSize)   
            cv2.imshow(WINDOW_NAME, edges)

            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                break
            elif key == ord('s'):
                self.cfg.save_toml(self.config_path)
                print("Saved:", self.cfg)

        cv2.destroyAllWindows

    

def main(args=None):
    """Parse arguments and run the tuner."""
    share_dir = Path(get_package_share_directory('motion_planning'))
    parser = argparse.ArgumentParser(description='Interactive hysteresis parameter tuning')
    parser.add_argument('--image', type=Path, default=share_dir / 'jpegs' / 'logo.jpeg', help='image to tune on')
    parser.add_argument('--config', type=Path, default=share_dir / 'config' / 'tuning_params.toml', help='TOML file to load from and save to')

    parsed, _ = parser.parse_known_args(args)

    Tuner(parsed.image, parsed.config).tune_edges()


if __name__ == '__main__':
    main()
