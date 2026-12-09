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
PIX_PER_STITCH = 5
STITCH_LENGTH = 0.006 # m
PIX_PER_M = PIX_PER_STITCH / STITCH_LENGTH
BOX_LENGTH = 0.20 # m
BOX_SIDE_PIX = round(BOX_LENGTH * PIX_PER_M)


@dataclass
class Config:
    """Data class to load from TOML file"""
    # Edge detection params
    T_low: int = 100
    T_high: int = 200
    aperture_idx: int = 0
    gaussian_blurring: int = 5
    # Masking params
    median_idx: int = 3
    block_idx: int = 14
    C: int = 10
    morph_k: int = 3
    min_area: int = 50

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

def center_square(img):
    """Crop rect img to be square."""
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]

# ai citation
def make_montage(stages, tile=300, cols=4):
    """Tile every stage image into one labeled BGR image (small images are upscaled with no smoothing)."""
    tiles = []
    for name, img in stages.items():
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        scale = tile / max(h, w)
        interp = cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)

        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[:img.shape[0], :img.shape[1]] = img
        cv2.putText(canvas, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    while len(tiles) % cols:  # pad the last row with black
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)
# end citation

def load_test_jpeg(dir, do_resize=True, size=(256, 256)):
    """Load jpeg from file directory and return image read by cv2 (resize to stich res)."""
    img = cv2.imread(str(dir), 1)
    if img is None:
        raise FileNotFoundError(f"Could not read {dir}")
    if do_resize:
        img = cv2.resize(img, size)
    return img


class Tuner:
    """Interactive OpenCV parameter tuning for edge extraction and ink detection."""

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
        # seperated by edge detect and ink extract params
        self.proc_params = {
            'median_idx': [self.cfg.median_idx, 8],
            'block_idx': [self.cfg.block_idx, 30],
            'C': [self.cfg.C, 30],
            'morph_k': [self.cfg.morph_k, 7],
            'min_area': [self.cfg.min_area, 500],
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
            cv2.setTrackbarPos(name, WINDOW_NAME, val)
        return callback

    def extract_ink(self, bgr_roi, median_k=7, block=31, C=10, k_size=3, min_area=50):
        """Return dictionary of binary masks showing processing stages."""
        stages = {}
        stages["1_resized"] = bgr_roi.copy()

        # Blurring to reduce noise from fabric
        gray = cv2.medianBlur(cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY), median_k)
        stages[f"2_medianBlur k={median_k}"] = gray.copy()

        # mask with adaptive threshold
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, C)
        stages[f"3_adaptiveThreshold b={block} C={C}"] = mask.copy()

        # apply morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        stages[f"4_morphOpen k={k_size}"] = mask.copy()

        # remove contours below threshold
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return stages, None

        true_cnts = []
        for c in cnts:
            if cv2.contourArea(c) >= min_area:
                true_cnts.append(c)
            else:
                cv2.drawContours(mask, [c], -1, 0, thickness=cv2.FILLED)

        stages[f"5_cleaned min_area={min_area}"] = mask.copy()

        # show true contours
        overlay = bgr_roi.copy()
        cv2.drawContours(overlay, true_cnts, -1, (0, 255, 0), 1)
        stages[f"6_overlay n={len(true_cnts)}"] = overlay

        return stages, mask, true_cnts

    def extract_edge(self, roi, k, ap_idx, T_high, T_low):
        """Exctract edges from roi with Canny extraction."""
        k = self.cfg.gaussian_blurring
        if k > 0:
            blurred = cv2.GaussianBlur(roi, (2 * k + 1, 2 * k + 1), 0)
        else:
            blurred = roi

        apertureSize = APERTURES[ap_idx]                
        edges = cv2.Canny(blurred, T_low, T_high, apertureSize=apertureSize)   
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        return edges, edges_bgr


    def run_ink(self, roi):
        """Run the extract_ink with sliders from config."""
        return self.extract_ink(roi,
                                median_k=2 * self.cfg.median_idx + 1,
                                block=2 * self.cfg.block_idx + 3,
                                C=self.cfg.C,
                                morph_k=max(1, self.cfg.morph_k),
                                min_area=self.cfg.min_area)

    def run_edge(self, roi):
        """Run edge detection on processed image or roi."""
        # Run edge detection pipeline, ensure gaussian blurring kernal is odd
        return self.extract_edge(roi,
                                 k = self.cfg.gaussian_blurring,
                                 ap_idx = self.cfg.aperture_idx,
                                 T_high = self.cfg.T_high,
                                 T_low = self.cfg.T_low)

    def get_roi(self, frame):
        """Crop and resize frame to return roi."""
        square = center_square(frame)
        roi = cv2.resize(square, (BOX_SIDE_PIX, BOX_SIDE_PIX), interpolation=cv2.INTER_AREA)
        return square, roi

    def cv_pipeline(self, frame, width=800, blur=3, block=33, C=10, min_area=50):
        """Perform full pipeline on one frame, return roi, mask, contours."""
        _, roi = self.to_roi(frame)
        _, mask, cnts = self.run_ink(roi)
        return roi, mask, cnts

    def tune_processing(self):   
        """Open processing tuning windows and sliders, save tuned params to TOML file."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        for name, (val, max) in self.params.items():
            cv2.createTrackbar(name, WINDOW_NAME, val, max, self.make_callback(name, self.proc_params))

        frame = load_test_jpeg(dir=self.image_path, do_resize=False)
        square, roi = self.get_roi(frame)
        raw = cv2.resize(square, (600, 600), interpolation=cv2.INTER_AREA)
        print(f"Keys: ESC = quit (without saving), s = save to config file")

        while True:
            for name, (val, _) in self.proc_params.items():
                setattr(self.cfg, name, val)

            stages, _, _ = self.run_ink(roi)
            cv2.imshow(WINDOW_NAME, make_montage({"0_raw": raw, **stages}))

            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                break
            elif key == ord('s'):
                self.cfg.save_toml(self.config_path)
                print("Saved:", self.cfg)

        cv2.destroyAllWindows() 

    def tune_edges(self):
        """Open edge tuning windows and sliders, save tuned params to TOML file."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        for name, (val, max) in self.params.items():
            cv2.createTrackbar(name, WINDOW_NAME, val, max, self.make_callback(name))

        frame = load_test_jpeg(dir=self.image_path, do_resize=False)
        square, roi = self.get_roi(frame)
        print(f"Keys: ESC = quit (without saving), s = save to config file")

        while True:
            for name, (val, _) in self.params.items():
                            setattr(self.cfg, name, val)

            edges, edges_bgr = self.run_edge(roi)
            cv2.imshow(WINDOW_NAME, edges)

            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                break
            elif key == ord('s'):
                self.cfg.save_toml(self.config_path)
                print("Saved:", self.cfg)

        cv2.destroyAllWindows()

    

def main(args=None):
    """Parse arguments and run the tuner."""
    share_dir = Path(get_package_share_directory('motion_planning'))
    parser = argparse.ArgumentParser(description='Interactive hysteresis parameter tuning')
    parser.add_argument('--image', type=Path, default=share_dir / 'jpegs' / 'logo.jpeg', help='image to tune on')
    parser.add_argument('--config', type=Path, default=share_dir / 'config' / 'tuning_params.toml', help='TOML file to load from and save to')
    parser.add_argument('--mode', choices=['process', 'edges'], help='process: ink extraction, edges: canny extraction, else: both')

    parsed, _ = parser.parse_known_args(args)

    tuner = Tuner(parsed.image, parsed.config)
    if parsed.mode.strip().lower() == 'edges':
        tuner.tune_edges()
    elif parsed.mode.strip().lower() == 'process':
        tuner.tune_processing()
    else:
        tuner.tune_processing()
        tuner.tune_both()


if __name__ == '__main__':
    main()
