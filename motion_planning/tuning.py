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
APERTURES = [1, 3, 5, 7]
PIX_PER_STITCH = 5
STITCH_LENGTH = 0.006 # m
PIX_PER_M = PIX_PER_STITCH / STITCH_LENGTH
BOX_LENGTH = 0.20 # m
BOX_SIDE_PIX = round(BOX_LENGTH * PIX_PER_M)


@dataclass
class Config:
    """Data class to load from TOML file"""
    # Edge detection params
    T_low: int = 200
    T_high: int = 600
    aperture_idx: int = 0
    gaussian_blurring: int = 6
    # Masking params
    median_idx: int = 3
    norm_sigma: int = 25
    block_idx: int = 14
    C: int = 18
    close_k: int = 2
    open_k: int = 1
    min_area: int = 15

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


class VisionPipeline:
    """Interactive OpenCV parameter tuning for edge extraction and ink detection."""

    def __init__(self, config_path, dir_path=None, image_path=None):
        """Load the saved config and the test image."""
        self.img_dir = Path(dir_path)
        self.config_path = Path(config_path)
        self.image_path = Path(image_path)
        self.resize = (256, 256)
        self.cfg = Config.from_toml(self.config_path)

        # load imgs from directory
        # ai citation
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        search_dir = self.img_dir if self.img_dir.is_dir() else self.image_path.parent
        self.batch_rois = {}
        for p in sorted(search_dir.iterdir()):
            if p.suffix.lower() in exts:
                frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if frame is not None:
                    _, roi = self.get_roi(frame)
                    self.batch_rois[p.name] = roi
        # end citation

        self.edge_params = {
            'T Low': [self.cfg.T_low, 800],
            'T High': [self.cfg.T_high, 800],
            'aperture_idx': [self.cfg.aperture_idx, len(APERTURES) - 1],
            'gaussian_blurring': [self.cfg.gaussian_blurring, 12],
        }
        # seperated by edge detect and ink extract params
        self.proc_params = {
            'median_idx': [self.cfg.median_idx, 7],
            'norm_sigma': [self.cfg.norm_sigma, 50],
            'block_idx': [self.cfg.block_idx, 30],
            'C': [self.cfg.C, 50],
            'close_k': [self.cfg.close_k, 5],
            'open_k': [self.cfg.open_k, 5],
            'min_area': [self.cfg.min_area, 100],
        }

    # citation for https://felix.abecassis.me/2011/09/opencv-morphological-skeleton/
    def skeletonize(self, bin_mask):
        """Collapse the binary mask into 1px wide centerline path."""
        if hasattr(cv2, "ximgproc"):
            return cv2.ximgproc.thinning(bin_mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)

        img = bin_mask.copy()
        skel = np.zeros_like(img)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while True:
            eroded = cv2.erode(img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, temp)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded.copy()
            if cv2.countNonZero(img) == 0:
                break

        return skel

    def make_callback(self, name, params):
        """Create a trackbar callback that keeps low < high."""
        is_low = 'Low' in name
        is_pair = is_low or 'High' in name
        partner = name.replace('Low', 'High') if is_low else name.replace('High', 'Low')

        def callback(val):
            if is_pair:
                if is_low:
                    val = min(val, params[partner][0] - 1)
                else:
                    val = max(val, params[partner][0] + 1)
            val = max(0, min(val, params[name][1]))
            params[name][0] = val
            cv2.setTrackbarPos(name, WINDOW_NAME, val)
        return callback

    def render_all_overlays(self, tile=220, cols=4):
        """Build montage of all overlays."""
        overlays = {}
        for name, roi in self.batch_rois.items():
            _, skeleton, cnts = self.run_ink(roi)
            overlay = roi.copy()
            overlay[skeleton > 0] = (0, 255, 0)
            overlays[f"{name} (n={len(cnts)})"] = overlay

        if overlays:
            return make_montage(overlays, tile=tile, cols=cols)
        else:
            return None

    def extract_ink(self, bgr_roi, median_k=3, norm_sigma=25, block=27, C=18, close_k=2, open_k=1, min_area=15):
        """Return dictionary of binary masks showing processing stages."""
        stages = {}
        stages["1_resized"] = bgr_roi.copy()

        # Blurring to reduce noise from fabric
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        if median_k > 1:
            gray = cv2.medianBlur(gray, median_k)

        if norm_sigma > 0:
            gblur = cv2.GaussianBlur(gray, (0,0), sigmaX=norm_sigma)
            norm = cv2.divide(gray, gblur, scale=255)
        else:
            norm = gray
        stages[f"2_Blur k={median_k} s={norm_sigma}"] = norm.copy()

        # mask with adaptive threshold
        mask = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, C)
        stages[f"3_adaptiveThreshold b={block} C={C}"] = mask.copy()

        # apply morphology
        # close
        if close_k > 1:
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        if open_k > 1:
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))    
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        stages[f"4_morph c={close_k} o={open_k}"] = mask.copy()

        # remove contours below threshold and touching walls
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        h, w = mask.shape
        margin = 2  # pixels from the borders
        clean_mask = np.zeros_like(mask)
        kept = 0

        # ai citation
        for label_id in range(1, num_labels):  # skip 0 (background)
            x = stats[label_id, cv2.CC_STAT_LEFT]
            y = stats[label_id, cv2.CC_STAT_TOP]
            cw = stats[label_id, cv2.CC_STAT_WIDTH]
            ch = stats[label_id, cv2.CC_STAT_HEIGHT]
            area = stats[label_id, cv2.CC_STAT_AREA]
        # end citation

            touches_border = (x <= margin or y <= margin or (x + cw) >= w - margin or (y + ch) >= h - margin)
            if not touches_border and area >= min_area:
                clean_mask[labels == label_id] = 255
                kept += 1

        stages[f"5_cleaned a>={min_area} (n={kept})"] = clean_mask.copy()

        # Skeletonize into 1px centerline binary image
        skeleton = self.skeletonize(clean_mask)
        stages["6_skeleton"] = skeleton.copy()

        # show true contours
        overlay = bgr_roi.copy()
        overlay[skeleton > 0] = (0, 255, 0)
        stages[f"7_overlay n={kept}"] = overlay

        cnts, _ = cv2.findContours(clean_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        return stages, skeleton, cnts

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
                                norm_sigma=self.cfg.norm_sigma,
                                block=2 * self.cfg.block_idx + 3,
                                C=self.cfg.C,
                                close_k=self.cfg.close_k,
                                open_k=self.cfg.open_k,
                                min_area=self.cfg.min_area,)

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

    def cv_pipeline(self, frame):
        """Perform full pipeline on one frame, return roi, mask, contours."""
        _, roi = self.get_roi(frame)
        _, skel_path, cnts = self.run_ink(roi)
        return roi, skel_path, cnts

    def tune_processing(self):   
        """Open processing tuning windows and sliders, save tuned params to TOML file."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        for name, (val, max) in self.proc_params.items():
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

            # show montage of all imgs
            batch_montage = self.render_all_overlays(tile=220, cols=4)
            if batch_montage is not None:
                cv2.imshow("All Skeletons", batch_montage)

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
        for name, (val, max) in self.edge_params.items():
            cv2.createTrackbar(name, WINDOW_NAME, val, max, self.make_callback(name, self.edge_params))

        frame = load_test_jpeg(dir=self.image_path, do_resize=False)
        square, roi = self.get_roi(frame)
        print(f"Keys: ESC = quit (without saving), s = save to config file")

        while True:
            for name, (val, _) in self.edge_params.items():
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

    def preview_all_skeletons(self, image_source, tile=300, cols=4, window_name="Image Skeletons"):
        """Show generated skeletons for all images in jpeg directory."""
        exts = {".jpg", ".jpeg", ".png"}
        source_path = Path(image_source)

        # ai citation
        if isinstance(image_source, (list, tuple)):
            image_paths = [Path(p) for p in image_source]
        elif source_path.is_dir():
            image_paths = sorted(p for p in source_path.iterdir() if p.suffix.lower() in exts)
        else:
            image_paths = sorted(p for p in source_path.parent.iterdir() if p.suffix.lower() in exts)
        # end citation

        # reuse the dict structure to use montage helper
        overlays = {}
        for img_path in image_paths:
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            _, roi = self.get_roi(frame)
            _, skeleton, cnts = self.run_ink(roi)

            overlay = roi.copy()
            overlay[skeleton > 0] = (0, 255, 0)
            overlays[f"{img_path.name} (n={len(cnts)})"] = overlay

        montage = make_montage(overlays, tile=tile, cols=cols)
        cv2.imshow(window_name, montage)
        cv2.waitKey(0)

        cv2.destroyWindow(window_name)
        return montage    

def main(args=None):
    """Parse arguments and run the tuner."""
    share_dir = Path(get_package_share_directory('motion_planning'))
    img_dir = share_dir / 'jpegs'
    parser = argparse.ArgumentParser(description='Interactive hysteresis parameter tuning')
    parser.add_argument('--image', type=Path, default=share_dir / 'jpegs' / 'logo.jpeg', help='image to tune on')
    parser.add_argument('--config', type=Path, default=share_dir / 'config' / 'tuning_params.toml', help='TOML file to load from and save to')
    parser.add_argument('--mode', choices=['process', 'edges'], help='process: ink extraction, edges: canny extraction, else: show skeleton preview')

    parsed, _ = parser.parse_known_args(args)

    # set the paths for the

    tuner = VisionPipeline(parsed.config, img_dir, parsed.image)
    if parsed.mode == 'edges':
        tuner.tune_edges()
    elif parsed.mode == 'process':
        tuner.tune_processing()
    else:
        tuner.preview_all_skeletons(img_dir, tile=300, cols=4)


if __name__ == '__main__':
    main()
