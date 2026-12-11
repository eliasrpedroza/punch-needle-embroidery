"""Run edge extraction on cv color images to copy a drawn path."""

# citation for https://cvexplained.wordpress.com/2020/06/01/edge-detection/
import argparse
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import tomlkit

WINDOW_NAME = 'Threshold Tuner'
APPROVE_WINDOW = 'Approve Skeleton'
APERTURES = [3, 5, 7]
PIX_PER_STITCH = 5
STITCH_LENGTH = 0.006  # m
PIX_PER_M = PIX_PER_STITCH / STITCH_LENGTH
BOX_LENGTH = 0.20  # m
BOX_SIDE_PIX = round(BOX_LENGTH * PIX_PER_M)
# ai citation
FIELD_NAMES = {'T Low': 'T_low', 'T High': 'T_high'}
# end citation


@dataclass
class Config:
    """Data class to load from TOML file."""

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
    y1, x1 = y0 + s, x0 + s
    return img[y0:y1, x0:x1]


# ai citation
def make_montage(stages, tile=300, cols=4):
    """
    Tile every stage image into one labeled BGR image.

    Small images are upscaled with no smoothing.
    """
    tiles = []
    for name, img in stages.items():
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        scale = tile / max(h, w)
        interp = cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA
        img = cv2.resize(
            img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp
        )

        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[: img.shape[0], : img.shape[1]] = img
        cv2.putText(
            canvas, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            canvas, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(canvas)

    while len(tiles) % cols:  # pad the last row with black
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:][:cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


# end citation


def load_test_jpeg(path, do_resize=True, size=(256, 256)):
    """Load jpeg from file directory and return image read by cv2 (resize to stich res)."""
    img = cv2.imread(str(path), 1)
    if img is None:
        raise FileNotFoundError(f'Could not read {path}')
    if do_resize:
        img = cv2.resize(img, size)
    return img


class VisionPipeline:
    """Interactive OpenCV parameter tuning for edge extraction and ink detection."""

    def __init__(self, config_path, box_side_pix=BOX_SIDE_PIX):
        """Load the saved config."""
        self.config_path = Path(config_path)
        self.box_side_pix = box_side_pix
        # self.resize = (256, 256)
        self.cfg = Config.from_toml(self.config_path)

    def reload_config(self):
        """Discard memory changes and reload the TOML file."""
        self.cfg = Config.from_toml(self.config_path)

    # citation for https://felix.abecassis.me/2011/09/opencv-morphological-skeleton/
    def skeletonize(self, bin_mask):
        """Collapse the binary mask into 1px wide centerline path."""
        if hasattr(cv2, 'ximgproc'):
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

    def extract_ink(
        self, bgr_roi, median_k=3, norm_sigma=25, block=27, C=18, close_k=2, open_k=1, min_area=15
    ):
        """Return dictionary of binary masks showing processing stages."""
        stages = {}
        stages['1_resized'] = bgr_roi.copy()

        # Blurring to reduce noise from fabric
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        if median_k > 1:
            gray = cv2.medianBlur(gray, median_k)

        if norm_sigma > 0:
            gblur = cv2.GaussianBlur(gray, (0, 0), sigmaX=norm_sigma)
            norm = cv2.divide(gray, gblur, scale=255)
        else:
            norm = gray
        stages[f'2_Blur k={median_k} s={norm_sigma}'] = norm.copy()

        # mask with adaptive threshold
        mask = cv2.adaptiveThreshold(
            norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, C
        )
        stages[f'3_adaptiveThreshold b={block} C={C}'] = mask.copy()

        # apply morphology
        # close
        if close_k > 1:
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        if open_k > 1:
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        stages[f'4_morph c={close_k} o={open_k}'] = mask.copy()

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

            touches_border = (
                x <= margin or y <= margin or (x + cw) >= w - margin or (y + ch) >= h - margin
            )
            if not touches_border and area >= min_area:
                clean_mask[labels == label_id] = 255
                kept += 1

        stages[f'5_cleaned a>={min_area} (n={kept})'] = clean_mask.copy()

        # Skeletonize into 1px centerline binary image
        skeleton = self.skeletonize(clean_mask)
        stages['6_skeleton'] = skeleton.copy()

        # show true contours
        overlay = bgr_roi.copy()
        overlay[skeleton > 0] = (0, 255, 0)
        stages[f'7_overlay n={kept}'] = overlay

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
        return self.extract_ink(
            roi,
            median_k=2 * self.cfg.median_idx + 1,
            norm_sigma=self.cfg.norm_sigma,
            block=2 * self.cfg.block_idx + 3,
            C=self.cfg.C,
            close_k=self.cfg.close_k,
            open_k=self.cfg.open_k,
            min_area=self.cfg.min_area,
        )

    def run_edge(self, roi):
        """Run edge detection on processed image or roi."""
        # Run edge detection pipeline, ensure gaussian blurring kernal is odd
        return self.extract_edge(
            roi,
            k=self.cfg.gaussian_blurring,
            ap_idx=self.cfg.aperture_idx,
            T_high=self.cfg.T_high,
            T_low=self.cfg.T_low,
        )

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

    def take_capture(self, skel):
        """Save a skeleton as the datatype expected by ros node for integration testing."""


class Tuner:
    """Open tuning windows and save config parameters for VisionPipeline."""

    def __init__(self, pipe, image_path=None, img_dir=None, should_stop=None):
        """Wrap a pipeline instance; image_path is the default image, img_dir is the batch."""
        self.pipe = pipe
        # Returns True when waiting windows should give up (e.g. ROS is shutting down)
        self.should_stop = should_stop or (lambda: False)
        self.pipe = pipe
        self.image_path = Path(image_path) if image_path else None
        self.img_dir = Path(img_dir) if img_dir else None
        self.batch_rois = {}
        self.edge_params = {}
        self.proc_params = {}

    # ai citation
    @property
    def cfg(self):
        """Handle the pipeline's live config."""
        return self.pipe.cfg

    # end citation

    def build_params(self):
        """Pull params from the current config."""
        c = self.cfg
        self.edge_params = {
            'T Low': [c.T_low, 800],
            'T High': [c.T_high, 800],
            'aperture_idx': [c.aperture_idx, len(APERTURES) - 1],
            'gaussian_blurring': [c.gaussian_blurring, 12],
        }
        self.proc_params = {
            'median_idx': [c.median_idx, 7],
            'norm_sigma': [c.norm_sigma, 50],
            'block_idx': [c.block_idx, 30],
            'C': [c.C, 50],
            'close_k': [c.close_k, 5],
            'open_k': [c.open_k, 5],
            'min_area': [c.min_area, 100],
        }

    def sync_cfg(self, params):
        """Save slider values into the cfg."""
        for name, (val, _) in params.items():
            setattr(self.cfg, FIELD_NAMES.get(name, name), val)

    def load_batch(self):
        """Load all images from the img_dir as roi's for preview."""
        self.batch_rois = {}
        if self.img_dir is None or not self.img_dir.is_dir():
            return
        exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        for p in sorted(self.img_dir.iterdir()):
            if p.suffix.lower() in exts:
                frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if frame is not None:
                    self.batch_rois[p.name] = self.pipe.get_roi(frame)[1]

    def get_frame(self, frame=None):
        """Return frame if given, otherwise load the default test image."""
        if frame is not None:
            return frame
        if self.image_path is None:
            raise ValueError('No frame given and no image_path set')
        return load_test_jpeg(path=self.image_path, do_resize=False)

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
            _, skeleton, cnts = self.pipe.run_ink(roi)
            overlay = roi.copy()
            overlay[skeleton > 0] = (0, 255, 0)
            overlays[f'{name} (n={len(cnts)})'] = overlay

        if overlays:
            return make_montage(overlays, tile=tile, cols=cols)
        else:
            return None

    def run_sliders(self, params, render):
        """Shared slider loop, s saves to the TOML file."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        for name, (val, max_val) in params.items():
            cv2.createTrackbar(name, WINDOW_NAME, val, max_val, self.make_callback(name, params))
        print('Keys: ESC = quit (without saving), s = save to config file')

        while True:
            self.sync_cfg(params)
            render()

            key = cv2.waitKey(30) & 0xFF
            if key == 27 or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord('s'):
                self.sync_cfg(params)  # pick up a slider moved during this waitKey
                self.cfg.save_toml(self.pipe.config_path)
                print('Saved:', self.cfg)

        cv2.destroyAllWindows()
        self.pipe.reload_config()

    def tune_processing(self, frame=None):
        """Open processing tuning windows and sliders, save tuned params to TOML file."""
        frame = self.get_frame(frame)
        square, roi = self.pipe.get_roi(frame)
        raw = cv2.resize(square, (600, 600), interpolation=cv2.INTER_AREA)
        self.load_batch()
        self.build_params()

        # internal render for tuning
        def render():
            stages, _, _ = self.pipe.run_ink(roi)
            cv2.imshow(WINDOW_NAME, make_montage({'0_raw': raw, **stages}))
            batch_montage = self.render_all_overlays(tile=220, cols=4)
            if batch_montage is not None:
                cv2.imshow('All Skeletons', batch_montage)

        self.run_sliders(self.proc_params, render)

    def tune_edges(self, frame=None):
        """Open edge tuning windows and sliders, save tuned params to TOML file."""
        frame = self.get_frame(frame)
        _, roi = self.pipe.get_roi(frame)
        self.build_params()

        def render():
            edges, _ = self.pipe.run_edge(roi)
            cv2.imshow(WINDOW_NAME, edges)

        self.run_sliders(self.edge_params, render)

    def approve_mask(self, roi, skeleton, timeout=None):
        """Show roi skeleton overlay, returns a status string after approval."""
        overlay = roi.copy()
        overlay[skeleton > 0] = (0, 255, 0)
        view = make_montage(
            {'roi': roi, 'skeleton': skeleton, 'overlay (a=approve r=reject)': overlay},
            tile=400,
            cols=3,
        )
        cv2.namedWindow(APPROVE_WINDOW, cv2.WINDOW_NORMAL)
        cv2.imshow(APPROVE_WINDOW, view)

        # Wait for a key: a = approve, r / Esc / closing the window = reject.
        # Gives up after timeout seconds, or when should_stop() says so.
        status = 'rejected'
        start = time.monotonic()
        while not self.should_stop():
            key = cv2.waitKey(50) & 0xFF
            if key == ord('a'):
                status = 'approved'
                break
            if (
                key in (ord('r'), 27)
                or cv2.getWindowProperty(APPROVE_WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
            if timeout is not None and time.monotonic() - start > timeout:
                status = 'timed out'
                break

        cv2.destroyWindow(APPROVE_WINDOW)
        cv2.waitKey(1)
        return status

    def preview_all_skeletons(self, image_source, tile=300, cols=4, window_name='Image Skeletons'):
        """Show generated skeletons for all images in jpeg directory."""
        exts = {'.jpg', '.jpeg', '.png'}
        source_path = Path(image_source)

        # ai citation
        if isinstance(image_source, (list, tuple)):
            image_paths = [Path(p) for p in image_source]
        elif source_path.is_dir():
            image_paths = sorted(p for p in source_path.iterdir() if p.suffix.lower() in exts)
        else:
            image_paths = sorted(
                p for p in source_path.parent.iterdir() if p.suffix.lower() in exts
            )
        # end citation

        # reuse the dict structure to use montage helper
        overlays = {}
        for img_path in image_paths:
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            _, roi = self.pipe.get_roi(frame)
            _, skeleton, cnts = self.pipe.run_ink(roi)

            overlay = roi.copy()
            overlay[skeleton > 0] = (0, 255, 0)
            overlays[f'{img_path.name} (n={len(cnts)})'] = overlay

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
    parser.add_argument(
        '--image', type=Path, default=share_dir / 'jpegs' / 'logo.jpeg', help='image to tune on'
    )
    parser.add_argument(
        '--config',
        type=Path,
        default=share_dir / 'config' / 'tuning_params.toml',
        help='TOML file to load from and save to',
    )
    parser.add_argument(
        '--mode',
        choices=['process', 'edges'],
        help='process: ink extraction, edges: canny extraction, else: show skeleton preview',
    )

    parsed, _ = parser.parse_known_args(args)

    # set the paths for the

    tuner = Tuner(VisionPipeline(parsed.config), parsed.image, img_dir)
    if parsed.mode == 'edges':
        tuner.tune_edges()
    elif parsed.mode == 'process':
        tuner.tune_processing()
    else:
        tuner.preview_all_skeletons(img_dir, tile=300, cols=4)


if __name__ == '__main__':
    main()
