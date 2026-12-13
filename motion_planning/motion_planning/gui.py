# ChatGPT made this GUI [9c]
"""
Operator window that runs stitch.launch.xml and drives the stitching nodes.

Starts and stops ``ros2 launch motion_planning stitch.launch.xml`` as a child
process, calls stitch_node's setup and stitch_pattern services, and loads
patterns into pattern_node. Closing the window also stops the launch, so no nodes are left
running in the background.

After Launch it also activates tool_contact_controller (the same as
``ros2 control switch_controllers --activate tool_contact_controller``), which
stitch_node needs to stop moves on fabric contact.

The fabric view on the right shows the platform frame in mm: the fabric, the margin a pattern
must stay inside, a live preview of the shape being set up (red if it leaves the margin), the
pattern pattern_node published, and every pattern stitched since the last Stop. In Mouse sketch
mode you draw on it with the mouse, or replay a sketch saved as a CSV file (Open sketch). In
Image mode you pick a picture: the outline of its biggest shape (or, with Fill inside, the
outline and rows filling it) is placed like a shape (size, rotation, center) and sent to
pattern_node as a mouse sketch.

CLIENTS:
    setup (std_srvs/srv/Empty): stitch_node calibrates the fabric height
    stitch_pattern (std_srvs/srv/Empty): stitch_node stitches the loaded pattern
    select_pattern (rcl_interfaces/srv/SetParametersAtomically): pattern_node builds and
        publishes a pattern: a shape (with size, center and rotation), the camera drawing,
        or a mouse sketch (Image mode sends its outline as one)
    /controller_manager/list_controllers (controller_manager_msgs/srv/ListControllers)
    /controller_manager/switch_controller (controller_manager_msgs/srv/SwitchController)

SUBSCRIBERS:
    pattern (geometry_msgs/PoseArray): the pattern pattern_node published, to draw it
    fabric_bound (geometry_msgs/PolygonStamped): the fabric's corners, to draw the fabric

This window is not an emergency stop. Use the robot's physical safety controls.
"""

import os
import queue
import signal
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog
from tkinter import font as tkfont
from tkinter import messagebox
from tkinter import scrolledtext
from tkinter import ttk

from controller_manager_msgs.srv import ListControllers
from controller_manager_msgs.srv import SwitchController
import cv2
from geometry_msgs.msg import PolygonStamped
from geometry_msgs.msg import PoseArray
from motion_planning.pattern import as_stroke
from motion_planning.pattern import contour_from_image
from motion_planning.pattern import fill_from_image
from motion_planning.pattern import make_shape
from motion_planning.pattern import place
from motion_planning.pattern import resample
from motion_planning.pattern import SHAPE_NAMES
from motion_planning.pattern import simplify
import numpy as np
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy
from rclpy.qos import QoSProfile
from std_srvs.srv import Empty

LAUNCH_CMD = ['ros2', 'launch', 'motion_planning', 'stitch.launch.xml']
STOP_TIMEOUT_S = 15.0  # how long launch gets to shut down cleanly before it is killed
LOG_LINES = 500  # launch output lines kept in the window
CONTACT_CONTROLLER = 'tool_contact_controller'

# Fabric view. These match the defaults of platform_node (fabric_side) and pattern_node
# (edge_margin, stitch_length, corner_angle_deg); the fabric size updates from fabric_bound.
DEFAULT_FABRIC_SIDE = 0.16  # m
EDGE_MARGIN = 0.005  # m
STITCH_LENGTH = 0.003  # m, only for the preview (stitch_length in stitching.yaml)
CORNER_ANGLE_DEG = 30.0
SKETCH_STEP = 0.0005  # m, smallest mouse move that adds a sketch point

# Cream page, borderless white cards, soft purple for the action to take next, and accents
# that are easy to tell apart on the fabric preview
COLORS = {
    'bg': '#f3f2ee',  # cream page
    'panel': '#ffffff',  # cards
    'cream': '#f3f2ee',  # buttons and fields on the white cards
    'hover': '#eae8e2',
    'pressed': '#e0ddd6',
    'track': '#efede8',  # behind the mode toggle
    'line': '#e4e1da',
    'line_dark': '#cbc6bd',  # checkbox and fabric outlines
    'off': '#f7f6f3',  # disabled buttons
    'off_text': '#bbb6ad',  # disabled text
    'log': '#f8f7f4',  # launch output background
    'ink': '#1a1a1a',  # text
    'purple': '#7a5bd8',  # checked boxes
    'purple_dark': '#5a3cc0',  # text on the soft purple
    'purple_soft': '#ece7fb',  # the next step: its chip, its button, the chosen mode
    'purple_hover': '#e1d9f8',
    'purple_pressed': '#d6ccf4',
    'muted': '#85817a',  # secondary text
    'blue': '#5b6ef0',  # loaded pattern, focused field
    'pink': '#e5679f',  # stitched history
    'orange': '#f08447',  # shape preview
    'green': '#2fae6f',  # start of the loaded pattern, done steps
    'green_dark': '#1f8752',
    'green_soft': '#e0f3e8',
    'red': '#e0453a',  # off fabric, errors
    'red_dark': '#b3302a',
    'red_soft': '#fde8e5',  # Stop
    'red_hover': '#fbd7d2',
    'table': '#f3f2ee',  # around the fabric
    'fabric': '#ffffff',
    'weave': '#f6f5f1',
    'grid': '#ebe8e2',
    'axis': '#a29d94',
    'margin': '#aaa59c',  # dotted, neutral, so it never looks like a pattern
    'sketch': '#1a1a1a',
}
# Lato first (sudo apt install fonts-lato); the others are rounded fallbacks Ubuntu may have
UI_FONTS = ('Lato', 'Nunito', 'Ubuntu Sans', 'Ubuntu', 'Cantarell', 'Noto Sans', 'DejaVu Sans')
# small labels, steps and logs (sudo apt install fonts-ibm-plex)
MONO_FONTS = (
    'IBM Plex Mono',
    'JetBrains Mono',
    'Ubuntu Sans Mono',
    'Ubuntu Mono',
    'DejaVu Sans Mono',
)
STEPS = ('Launch', 'Contact sensing', 'Calibrate height', 'Load pattern', 'Stitch')
MODES = (
    ('shape', 'Shape'),
    ('drawing', 'Traced drawing'),
    ('mouse', 'Mouse sketch'),
    ('image', 'Image'),
)
IMAGE_SIMPLIFY = 0.0003  # m, pixel staircases this small are dropped before sending an outline
NODE_SIMPLIFY = 0.001  # m, pattern_node's simplify_tolerance, only for the preview
FILL_SPACING = STITCH_LENGTH  # m, between fill rows (Image mode, Fill inside)
REPLAY_SECONDS = 6.0  # an opened sketch is drawn on the fabric view over this long


def pick_font(root, names):
    """
    Return the first installed font family from names.

    :param root: the Tk root
    :param names: font families in order of preference
    :return: an installed family, or 'TkDefaultFont'
    """
    installed = set(tkfont.families(root))
    return next((name for name in names if name in installed), 'TkDefaultFont')


def outside_by(points, bound, margin):
    """
    Say how far a pattern leaves the fabric's allowed area.

    :param points: (N, 2) pts in meters in the platform frame
    :param bound: (x_min, x_max, y_min, y_max) of the fabric in meters
    :param margin: how far inside the edge every pt must stay, in meters
    :return: the largest distance in meters a pt is outside, 0.0 if all are inside
    """
    if points is None or len(points) == 0:
        return 0.0
    x_min, x_max, y_min, y_max = bound
    lo = np.array([x_min + margin, y_min + margin])
    hi = np.array([x_max - margin, y_max - margin])
    return float(np.max(np.maximum(lo - points, 0.0) + np.maximum(points - hi, 0.0)))


def hex_rgb(color):
    """Return a '#rrggbb' color as a float array [r, g, b]."""
    return np.array([int(color[i:j], 16) for i, j in ((1, 3), (3, 5), (5, 7))], dtype=float)


def rounded_rgb(width, height, radius, fill, border, outer, check=None):
    """
    Draw an antialiased rounded rectangle with a 1 px border into an RGB array.

    :param width: width in px
    :param height: height in px
    :param radius: corner radius in px
    :param fill: inside color '#rrggbb'
    :param border: border color
    :param outer: color outside the corners (the background it sits on)
    :param check: color of a check mark drawn in the middle, or None
    :return: (height, width, 3) float array
    """
    ys, xs = np.mgrid[0:height, 0:width] + 0.5
    qx = np.abs(xs - width / 2) - (width / 2 - radius)
    qy = np.abs(ys - height / 2) - (height / 2 - radius)
    # signed distance to the rounded edge, negative inside
    dist = (
        np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
    )
    shape = np.clip(0.5 - dist, 0, 1)[..., None]
    inside = np.clip(-0.5 - dist, 0, 1)[..., None]
    rgb = hex_rgb(outer) * (1 - shape) + hex_rgb(border) * shape
    rgb = rgb * (1 - inside) + hex_rgb(fill) * inside
    if check:
        ink = np.zeros((height, width))
        corners = np.array([(0.26, 0.52), (0.43, 0.70), (0.75, 0.33)]) * (width, height)
        for a, b in zip(corners[:-1], corners[1:]):
            ab = b - a
            t = np.clip(((xs - a[0]) * ab[0] + (ys - a[1]) * ab[1]) / ab.dot(ab), 0, 1)
            d = np.hypot(xs - a[0] - t * ab[0], ys - a[1] - t * ab[1])
            ink = np.maximum(ink, np.clip(1.4 - d, 0, 1))
        rgb = rgb * (1 - ink[..., None]) + hex_rgb(check) * ink[..., None]
    return rgb


def photo(root, rgb):
    """
    Turn an RGB array into a Tk image.

    :param root: the Tk root
    :param rgb: (height, width, 3) array of 0-255 values
    :return: a tk.PhotoImage (keep a reference, or Tk drops it)
    """
    height, width = rgb.shape[:2]
    image = tk.PhotoImage(master=root, width=width, height=height)
    rows = np.rint(np.clip(rgb, 0, 255)).astype(int)
    image.put(
        ' '.join('{' + ' '.join('#%02x%02x%02x' % tuple(px) for px in row) + '}' for row in rows)
    )
    return image


class LaunchProcess:
    """Run a ros2 launch command in its own process group and collect its output."""

    def __init__(self):
        """Start with nothing running."""
        self.proc = None
        self.lines = queue.Queue()

    def running(self):
        """
        Say whether the launch is still running.

        :return: True while the child process is alive
        """
        return self.proc is not None and self.proc.poll() is None

    def start(self, demo, foxglove=False):
        """
        Start the launch file.

        :param demo: True for mock hardware, False for the real robot
        :param foxglove: True to also start the Foxglove bridge (needs foxglove_bridge)
        """
        if self.running():
            return
        env = dict(os.environ, PYTHONUNBUFFERED='1', RCUTILS_COLORIZED_OUTPUT='0')
        cmd = LAUNCH_CMD + [
            f'demo:={"true" if demo else "false"}',
            f'foxglove:={"true" if foxglove else "false"}',
        ]
        self.lines.put('$ ' + ' '.join(cmd))
        # Own session -> own process group, so stop() reaches every node launch started
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        """Copy the child's output into the line queue until it exits."""
        for line in proc.stdout:
            self.lines.put(line.rstrip('\n'))
        self.lines.put(f'[launch exited with code {proc.wait()}]')

    def stop(self, timeout=STOP_TIMEOUT_S):
        """
        Stop the launch and every node it started.

        Sends SIGINT, which is what Ctrl-C does and lets launch shut its nodes
        down cleanly. Escalates to SIGTERM, then SIGKILL, for the whole process
        group if anything is still alive.

        :param timeout: seconds to wait after SIGINT before escalating
        """
        if self.proc is None:
            return
        pgid = self.proc.pid  # the leader of a new session has pgid == pid
        for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break  # whole group already gone
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
            # launch exited; clear out any node that outlived it
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                break
        self.proc = None


class RosClient:
    """Service clients and subscribers for the stitching nodes. Spun from the Tk loop."""

    def __init__(self):
        """Create the node, its clients and its subscribers."""
        rclpy.init()
        self.node = rclpy.create_node('stitch_gui')
        self.setup = self.node.create_client(Empty, 'setup')
        self.stitch = self.node.create_client(Empty, 'stitch_pattern')
        self.select = self.node.create_client(SetParametersAtomically, 'select_pattern')
        self.list_ctrl = self.node.create_client(
            ListControllers, '/controller_manager/list_controllers'
        )
        self.switch_ctrl = self.node.create_client(
            SwitchController, '/controller_manager/switch_controller'
        )

        self.pattern = None  # (N, 2) pts of the last published pattern, m, platform frame
        self.bound = None  # (x_min, x_max, y_min, y_max) of the fabric, m
        self.version = 0  # goes up whenever pattern or bound changes, so the view redraws
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(PoseArray, 'pattern', self._pattern_cb, latched)
        self.node.create_subscription(PolygonStamped, 'fabric_bound', self._bound_cb, 10)

    def _pattern_cb(self, msg):
        """Keep the published pattern's stitch pts."""
        self.pattern = np.array([(p.position.x, p.position.y) for p in msg.poses])
        self.version += 1

    def _bound_cb(self, msg):
        """Keep the fabric's box (platform_node publishes it continuously)."""
        xs = [p.x for p in msg.polygon.points]
        ys = [p.y for p in msg.polygon.points]
        bound = (min(xs), max(xs), min(ys), max(ys))
        if bound != self.bound:
            self.bound = bound
            self.version += 1

    def controllers_ready(self):
        """
        Say whether the controller manager's services are up.

        :return: True when both list_controllers and switch_controller answer
        """
        return self.list_ctrl.service_is_ready() and self.switch_ctrl.service_is_ready()

    def activate_controller(self, name, done):
        """
        Activate a loaded controller, like ros2 control switch_controllers --activate.

        Lists the controllers first, so an already active controller counts as
        success and a missing one gets a clear message.

        :param name: controller name
        :param done: called as done(ok, message) when finished
        """

        def switched(future):
            if future.exception() is not None:
                done(False, str(future.exception()))
                return
            response = future.result()
            done(
                response.ok,
                f'{name} active'
                if response.ok
                else f'could not activate {name}: {response.message or "switch refused"}',
            )

        def listed(future):
            if future.exception() is not None:
                done(False, str(future.exception()))
                return
            states = {c.name: c.state for c in future.result().controller}
            if name not in states:
                done(
                    False,
                    f'{name} is not loaded in the controller manager '
                    '(is start_robot.launch.py running?)',
                )
                return
            if states[name] == 'active':
                done(True, f'{name} already active')
                return
            request = SwitchController.Request()
            request.activate_controllers = [name]
            request.strictness = SwitchController.Request.STRICT
            request.timeout.sec = 5
            self.switch_ctrl.call_async(request).add_done_callback(switched)

        self.list_ctrl.call_async(ListControllers.Request()).add_done_callback(listed)

    def call_empty(self, client, done):
        """
        Call a std_srvs/Empty service without blocking.

        :param client: the service client to call
        :param done: called as done(ok, message) when the call finishes
        """
        future = client.call_async(Empty.Request())
        future.add_done_callback(lambda f: done(f.exception() is None, str(f.exception() or '')))

    def call_select(self, params, done):
        """
        Ask pattern_node to build and publish a pattern.

        :param params: dict of select_pattern values, e.g. {'pattern': 'star', 'size': 0.05}
        :param done: called as done(ok, message) when the call finishes
        """
        request = SetParametersAtomically.Request()
        request.parameters = [
            Parameter(name, value=value).to_parameter_msg() for name, value in params.items()
        ]

        def finished(future):
            if future.exception() is not None:
                done(False, str(future.exception()))
                return
            result = future.result().result
            done(result.successful, result.reason)

        self.select.call_async(request).add_done_callback(finished)

    def spin(self):
        """Handle whatever ROS work is waiting, without blocking."""
        rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        """Destroy the node and shut ROS down."""
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class FabricView(tk.Canvas):
    """Top view of the fabric in the platform frame: x right, y up, labels in mm."""

    CORNER = 10  # px, rounded corners of the table area

    def __init__(self, parent, on_sketch, on_hover, family):
        """
        Make the view.

        :param parent: parent widget
        :param on_sketch: called with no args when a mouse sketch ends
        :param on_hover: called with (x_mm, y_mm), or None when the pointer leaves
        :param family: font family for the labels
        """
        super().__init__(parent, bg=COLORS['table'], highlightthickness=0, width=520, height=520)
        self.on_sketch, self.on_hover = on_sketch, on_hover
        self.family = family
        # four corner pieces that round off the table against the white card
        r = self.CORNER
        disc = rounded_rgb(2 * r, 2 * r, r, COLORS['table'], COLORS['table'], COLORS['panel'])
        self.corners = [
            photo(self, disc[ys, xs])
            for ys, xs in (
                (slice(0, r), slice(0, r)),
                (slice(0, r), slice(r, None)),
                (slice(r, None), slice(0, r)),
                (slice(r, None), slice(r, None)),
            )
        ]
        self.bound = (
            -DEFAULT_FABRIC_SIDE / 2,
            DEFAULT_FABRIC_SIDE / 2,
            -DEFAULT_FABRIC_SIDE / 2,
            DEFAULT_FABRIC_SIDE / 2,
        )
        self.history = []  # stitched patterns, each (N, 2) m
        self.loaded = None  # pattern on /pattern, (N, 2) m
        self.preview = None  # shape being set up, (N, 2) m
        self.sketch = []  # mouse sketch pts, m
        self.sketch_on = False  # True in Mouse sketch mode
        self._drawing = False
        # BEGIN_CITATION [5b]
        self._fr = None  # frame cached during one redraw, so to_px skips the winfo_* calls
        self._bg_key = None  # (width, height, bound) the static layer was drawn for
        # END_CITATION
        self.bind('<Configure>', lambda _e: self.redraw())
        self.bind('<Motion>', self._hover)
        self.bind('<Leave>', lambda _e: self.on_hover(None))
        self.bind('<ButtonPress-1>', self._press)
        self.bind('<B1-Motion>', self._drag)
        self.bind('<ButtonRelease-1>', self._release)

    # ---- coordinates -------------------------------------------------------------------

    def _frame(self):
        """Return (scale px per m, x px of the origin, y px of the origin)."""
        # BEGIN_CITATION [5b]
        if self._fr is not None:
            return self._fr
        # END_CITATION
        x_min, x_max, y_min, y_max = self.bound
        half = max(x_max - x_min, y_max - y_min) / 2 + 0.012  # show a little table around
        size = max(min(self.winfo_width(), self.winfo_height()) - 20, 50)
        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2
        scale = size / (2 * half)
        return scale, self.winfo_width() / 2 - cx * scale, self.winfo_height() / 2 + cy * scale

    def to_px(self, points):
        """
        Convert pts from meters (platform) to canvas pixels.

        :param points: (N, 2) array-like in meters
        :return: flat list x0, y0, x1, y1, ... for Canvas.create_line
        """
        scale, ox, oy = self._frame()
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        flat = np.column_stack((ox + pts[:, 0] * scale, oy - pts[:, 1] * scale))
        return flat.ravel().tolist()

    def to_m(self, px, py):
        """
        Convert a canvas pixel to meters in the platform frame.

        :return: (x, y) in meters
        """
        scale, ox, oy = self._frame()
        return (px - ox) / scale, (oy - py) / scale

    # ---- drawing -----------------------------------------------------------------------

    # BEGIN_CITATION [5b]
    def redraw(self):
        """
        Draw the view again.

        The fabric, weave, grid and axes (a few hundred items) only change with the window size
        or the fabric bound, so they are rebuilt only then; otherwise just the patterns are.
        """
        width, height = self.winfo_width(), self.winfo_height()
        if width < 10:
            self.delete('all')
            self._bg_key = None
            return
        self._fr = None
        self._fr = self._frame()
        try:
            key = (width, height, tuple(self.bound))
            if key != self._bg_key:
                self.delete('all')
                self._draw_background()
                self._bg_key = key
            else:
                self.delete('dyn')
            self._draw_patterns()
            self.tag_raise('corner')
        finally:
            self._fr = None

    def _draw_background(self):
        """Draw the static layer: fabric, weave, grid, axes, margin and the rounded corners."""
        x_min, x_max, y_min, y_max = self.bound

        # fabric with a light weave every 2 mm
        fx0, fy0, fx1, fy1 = self.to_px([(x_min, y_max), (x_max, y_min)])
        self.create_rectangle(
            fx0, fy0, fx1, fy1, fill=COLORS['fabric'], outline=COLORS['line_dark'], width=1
        )
        for k in np.arange(x_min, x_max, 0.002):
            self.create_line(*self.to_px([(k, y_min), (k, y_max)]), fill=COLORS['weave'])
        for k in np.arange(y_min, y_max, 0.002):
            self.create_line(*self.to_px([(x_min, k), (x_max, k)]), fill=COLORS['weave'])

        # grid every 10 mm, labels every 20 mm, axes through the platform origin
        for mm in range(-200, 201, 10):
            m = mm / 1000
            if x_min <= m <= x_max:
                self.create_line(*self.to_px([(m, y_min), (m, y_max)]), fill=COLORS['grid'])
                if mm % 20 == 0:
                    x, y = self.to_px([(m, y_min)])
                    self.create_text(
                        x, y + 9, text=str(mm), fill=COLORS['muted'], font=(self.family, 8)
                    )
            if y_min <= m <= y_max:
                self.create_line(*self.to_px([(x_min, m), (x_max, m)]), fill=COLORS['grid'])
                if mm % 20 == 0:
                    x, y = self.to_px([(x_min, m)])
                    self.create_text(
                        x - 6,
                        y,
                        text=str(mm),
                        anchor='e',
                        fill=COLORS['muted'],
                        font=(self.family, 8),
                    )
        self.create_line(
            *self.to_px([(x_min, 0), (x_max, 0)]),
            fill=COLORS['axis'],
            width=1,
            arrow='last',
            arrowshape=(7, 8, 3),
        )
        self.create_line(
            *self.to_px([(0, y_min), (0, y_max)]),
            fill=COLORS['axis'],
            width=1,
            arrow='last',
            arrowshape=(7, 8, 3),
        )
        x, y = self.to_px([(x_max, 0)])
        self.create_text(
            x - 4,
            y - 9,
            text='x mm',
            anchor='e',
            fill=COLORS['axis'],
            font=(self.family, 8, 'bold'),
        )
        x, y = self.to_px([(0, y_max)])
        self.create_text(
            x + 6,
            y + 6,
            text='y mm',
            anchor='nw',
            fill=COLORS['axis'],
            font=(self.family, 8, 'bold'),
        )

        # the area every stitch must stay inside
        m = EDGE_MARGIN
        self.create_rectangle(
            *self.to_px([(x_min + m, y_max - m), (x_max - m, y_min + m)]),
            outline=COLORS['margin'],
            dash=(2, 4),
        )
        w, h, r = self.winfo_width(), self.winfo_height(), self.CORNER
        for image, (x, y) in zip(self.corners, ((0, 0), (w - r, 0), (0, h - r), (w - r, h - r))):
            self.create_image(x, y, image=image, anchor='nw', tags='corner')

    def _draw_patterns(self):
        """Draw the dynamic layer (tag 'dyn'): stitched, loaded, preview and sketch."""
        scale = self._frame()[0]
        for done in self.history:
            self._stitches(done, COLORS['pink'], scale)
        if self.loaded is not None and len(self.loaded) >= 2:
            self._stitches(self.loaded, COLORS['blue'], scale)
            x, y = self.to_px(self.loaded[:1])
            self.create_oval(
                x - 6, y - 6, x + 6, y + 6, outline=COLORS['green'], width=2, tags='dyn'
            )
            self.create_text(
                x + 9,
                y - 7,
                text='start',
                anchor='sw',
                fill=COLORS['green'],
                font=(self.family, 8, 'bold'),
                tags='dyn',
            )
        if self.preview is not None and len(self.preview) >= 2:
            bad = outside_by(self.preview, self.bound, EDGE_MARGIN) > 0
            self.create_line(
                *self.to_px(self.preview),
                fill=COLORS['red' if bad else 'orange'],
                width=2,
                dash=(6, 4),
                tags='dyn',
            )
        if len(self.sketch) >= 2:
            self.create_line(
                *self.to_px(self.sketch),
                fill=self._sketch_color(),
                width=2,
                smooth=True,
                tags=('dyn', 'sketch'),
            )
        if self.sketch_on and not self.sketch:
            self.create_text(
                self.winfo_width() / 2,
                14,
                fill=COLORS['ink'],
                text='Click and drag on the fabric to sketch one continuous line',
                font=(self.family, 9, 'italic'),
                tags='dyn',
            )

    def _sketch_color(self):
        bad = outside_by(np.array(self.sketch), self.bound, EDGE_MARGIN) > 0
        return COLORS['red' if bad else 'sketch']

    # END_CITATION

    def _stitches(self, points, color, scale):
        """Draw a pattern as its thread line with a small dot at every needle hole."""
        xy = self.to_px(points)
        self.create_line(*xy, fill=color, width=1.5, joinstyle='round', tags='dyn')
        r = min(max(1.5, 0.0006 * scale), 3.0)
        for x, y in np.asarray(xy).reshape(-1, 2):
            self.create_oval(
                x - r, y - r, x + r, y + r, fill=color, outline=COLORS['fabric'], tags='dyn'
            )

    # ---- mouse -------------------------------------------------------------------------

    def _hover(self, event):
        x, y = self.to_m(event.x, event.y)
        self.on_hover((x * 1000, y * 1000))
        if self._drawing:
            self._drag(event)

    def _press(self, event):
        if not self.sketch_on:
            return
        self._drawing = True
        self.sketch = [self.to_m(event.x, event.y)]  # one continuous stroke: start over
        self.redraw()

    def _drag(self, event):
        if not (self.sketch_on and self._drawing):
            return
        point = self.to_m(event.x, event.y)
        last = self.sketch[-1]
        if np.hypot(point[0] - last[0], point[1] - last[1]) >= SKETCH_STEP:
            self.sketch.append(point)
            # BEGIN_CITATION [5b]
            line = self.find_withtag('sketch')
            if line:  # just move the existing line: a full redraw per mouse event lags
                self.coords(line[0], *self.to_px(self.sketch))
                self.itemconfigure(line[0], fill=self._sketch_color())
            else:
                self.redraw()
            # END_CITATION

    def _release(self, _event):
        if self._drawing:
            self._drawing = False
            self.on_sketch()


class StitchPanel:
    """The operator window."""

    def __init__(self, root):
        """Build the window and start polling ROS and the launch output."""
        self.root = root
        self.launch = LaunchProcess()
        self.ros = RosClient()
        self.busy = None  # name of the service call in flight, if any
        self.loaded = None  # pattern pattern_node last confirmed ('star', 'drawing', ...)
        self.calibrated = False  # Setup finished since the last Launch
        self.stitched = False  # Stitch pattern returned since the last load
        self.contact = None  # None: not tried yet, True/False: last activation result
        self.contact_text = tk.StringVar(value=f'{CONTACT_CONTROLLER}: not active')
        self.demo = tk.BooleanVar(value=False)
        self.foxglove = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Press Launch to start the stitching nodes.')
        self.services = tk.StringVar()
        self.cursor = tk.StringVar(value='')
        self.mode = tk.StringVar(value='shape')
        self.shape = tk.StringVar(value=SHAPE_NAMES[0])
        self.shape_label = tk.StringVar()
        self.size_mm = tk.StringVar(value='40')
        self.rot_deg = tk.StringVar(value='0')
        self.cx_mm = tk.StringVar(value='0')
        self.cy_mm = tk.StringVar(value='0')
        self.preview_note = tk.StringVar(value='')
        self._seen_version = -1
        self.image_outline = None  # outline of the picked picture at size 1 m, (N, 2)
        self.image_name = tk.StringVar(value='No image chosen.')
        self.image_picture = None  # the picked picture, kept to plan a fill at any size
        self.image_fill = tk.BooleanVar(value=False)  # Image mode: fill the inside too
        self._fill_cache = (None, None)  # (size, fill stroke at the origin)
        self._replay_job = None  # pending step of an opened sketch being drawn
        self._preview_job = None  # pending debounced update_preview
        self._packed_mode = None  # mode whose panel is packed
        self._refresh_key = None  # inputs refresh() last applied

        self.status_bad = False  # the last service call failed
        header_family = pick_font(root, UI_FONTS)
        self.ui_family = header_family
        self.mono = pick_font(root, MONO_FONTS)
        root.title('Punch Needle | Stitch control')
        root.geometry('1280x900')
        root.minsize(1040, 720)
        root.configure(bg=COLORS['bg'])
        self._style(root)

        main = ttk.Frame(root, padding=(20, 14))
        main.pack(fill='both', expand=True)
        self.steps = self._stepper(main)
        status = ttk.Frame(main, style='Pill.TFrame', padding=(14, 5))
        status.pack(anchor='w', pady=(12, 0))
        self.status_dot = ttk.Label(status, text='●', style='DotIdle.TLabel')
        self.status_dot.pack(side='left')
        ttk.Label(
            status, textvariable=self.status, style='Pill.TLabel', wraplength=1150, justify='left'
        ).pack(side='left', padx=(8, 0))
        # packed before the panes so a short window never hides it
        ttk.Label(
            main,
            style='Warn.TLabel',
            text='Stop ends the software only. It is not an emergency stop: '
            'use the pendant e-stop to halt the arm.',
        ).pack(side='bottom', anchor='w', pady=(6, 0))

        panes = ttk.PanedWindow(main, orient='vertical')
        panes.pack(fill='both', expand=True, pady=(12, 0))
        top = ttk.Frame(panes)
        panes.add(top, weight=4)
        top.columnconfigure(0, weight=0, minsize=480)  # fixed, so modes don't shift it
        top.columnconfigure(1, weight=1)
        top.rowconfigure(0, weight=1)
        left = self._scroll_column(top)
        right = ttk.Frame(top, style='Card.TFrame', padding=(18, 14))
        right.grid(row=0, column=1, sticky='nsew')

        self._robot_card(left, header_family)
        self._pattern_card(left, header_family)
        self._stitch_card(left, header_family)
        self._fabric_card(right, header_family)

        logs = ttk.Frame(panes, style='Card.TFrame', padding=(18, 12))
        panes.add(logs, weight=1)
        ttk.Label(logs, text='LAUNCH OUTPUT', style='Header.TLabel').pack(anchor='w')
        self.log = scrolledtext.ScrolledText(
            logs,
            height=7,
            state='disabled',
            wrap='none',
            font=(self.mono, 9),
            bg=COLORS['log'],
            fg=COLORS['ink'],
            relief='flat',
            padx=8,
            pady=4,
            highlightthickness=0,
        )
        self.log.vbar.configure(
            width=10,
            relief='flat',
            bd=0,
            elementborderwidth=0,
            troughcolor=COLORS['log'],
            bg=COLORS['line'],
            activebackground=COLORS['axis'],
        )
        self.log.pack(fill='both', expand=True, pady=(8, 0))

        for var in (self.shape, self.size_mm, self.rot_deg, self.cx_mm, self.cy_mm, self.mode):
            var.trace_add('write', lambda *_: self._schedule_preview())
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.update_preview()
        self.refresh()
        root.after(20, self.poll_ros)
        root.after(100, self.poll_log)

    # ---- layout --------------------------------------------------------------------------

    def _rounded(self, style, name, outer, looks, radius=7, size=None, padding=0):
        """
        Make a rounded ttk image element that changes look with the widget state.

        :param style: the ttk.Style
        :param name: element name
        :param outer: color of whatever the element sits on
        :param looks: [(states, fill, border), ...], the first one with states () is normal
        :param radius: corner radius in px
        :param size: image side in px, default 2 * (radius + 2) + 64
        :param padding: room kept clear inside the element, in px
        """
        # BEGIN_CITATION [5b]
        # ttk fills the middle by tiling the image's center, so keep that center large: with
        # a 2 px center every repaint of a card or button drew hundreds of tiny tiles
        side = size or 2 * (radius + 2) + 64
        # END_CITATION
        images = []
        for states, fill, border in looks:
            image = photo(self.root, rounded_rgb(side, side, radius, fill, border, outer))
            self._images.append(image)
            images.append((states, image))
        # BEGIN_CITATION [5b]
        style.element_create(
            name,
            'image',
            images[0][1],
            *[(*states, image) for states, image in images[1:]],
            border=radius + 2,
            padding=padding,
            sticky='nsew',
            # min size as before: the large image is only for fast tiling
            width=size or 2 * radius + 6,
            height=size or 2 * radius + 6,
        )
        # END_CITATION

    def _style(self, root):
        """Cream page, white cards, cream buttons, a soft purple one for the next step."""
        style = ttk.Style(root)
        style.theme_use('clam')
        c = COLORS
        f, mono = self.ui_family, self.mono
        self._images = []  # Tk drops images nothing refers to
        style.configure(
            '.',
            background=c['bg'],
            foreground=c['ink'],
            font=(f, 10),
            bordercolor=c['line'],
            lightcolor=c['panel'],
            darkcolor=c['line'],
            focuscolor=c['blue'],
        )
        style.configure('TFrame', background=c['bg'])
        style.configure('Body.TFrame', background=c['panel'], borderwidth=0)
        style.configure('TLabel', background=c['bg'])
        style.configure('Card.TLabel', background=c['panel'])
        style.configure(
            'Header.TLabel', background=c['panel'], foreground=c['muted'], font=(mono, 9)
        )
        style.configure(
            'Legend.TLabel', background=c['panel'], foreground=c['muted'], font=(mono, 9)
        )
        style.configure('Muted.TLabel', background=c['panel'], foreground=c['muted'], font=(f, 9))
        style.configure('Warn.TLabel', foreground=c['red_dark'], font=(f, 9))
        style.configure('TPanedwindow', background=c['bg'])

        def label_layout(element):
            return [
                (
                    element,
                    {
                        'sticky': 'nsew',
                        'children': [
                            (
                                'Label.padding',
                                {
                                    'sticky': 'nsew',
                                    'children': [('Label.label', {'sticky': 'nsew'})],
                                },
                            )
                        ],
                    },
                )
            ]

        def button_layout(element, kind):
            return [
                (
                    element,
                    {
                        'sticky': 'nsew',
                        'children': [
                            (
                                f'{kind}.padding',
                                {
                                    'sticky': 'nsew',
                                    'children': [(f'{kind}.label', {'sticky': 'nsew'})],
                                },
                            )
                        ],
                    },
                )
            ]

        # borderless white cards, and the white status pill with its colored dot
        self._rounded(style, 'Card.round', c['bg'], [((), c['panel'], c['panel'])], radius=14)
        style.layout('Card.TFrame', [('Card.round', {'sticky': 'nsew'})])
        self._rounded(style, 'Pill.round', c['bg'], [((), c['panel'], c['panel'])], radius=13)
        style.layout('Pill.TFrame', [('Pill.round', {'sticky': 'nsew'})])
        style.configure('Pill.TLabel', background=c['panel'], font=(f, 10))
        for name, color in (
            ('Idle', c['line_dark']),
            ('Ok', c['green']),
            ('Busy', c['orange']),
            ('Bad', c['red']),
        ):
            style.configure(
                f'Dot{name}.TLabel', background=c['panel'], foreground=color, font=(f, 9)
            )

        # buttons: cream by default, soft purple for the next step, soft red for Stop
        disabled = (('disabled',), c['off'], c['off'])
        for name, fill, hover, pressed in (
            ('Plain', c['cream'], c['hover'], c['pressed']),
            ('Primary', c['purple_soft'], c['purple_hover'], c['purple_pressed']),
            ('Stop', c['red_soft'], c['red_hover'], c['red_hover']),
        ):
            self._rounded(
                style,
                f'{name}.round',
                c['panel'],
                [
                    ((), fill, fill),
                    disabled,
                    (('pressed',), pressed, pressed),
                    (('active',), hover, hover),
                ],
                radius=8,
            )
        style.layout('TButton', button_layout('Plain.round', 'Button'))
        style.configure('TButton', padding=(14, 5), width=0, font=(f, 10, 'bold'))
        style.map('TButton', foreground=[('disabled', c['off_text'])])
        style.layout('Primary.TButton', button_layout('Primary.round', 'Button'))
        style.configure('Primary.TButton', foreground=c['purple_dark'])
        style.layout('Stop.TButton', button_layout('Stop.round', 'Button'))
        style.configure('Stop.TButton', foreground=c['red_dark'])

        # pattern modes: a segmented toggle, the selected one in soft purple
        self._rounded(style, 'Track.round', c['panel'], [((), c['track'], c['track'])], radius=9)
        style.layout('Track.TFrame', [('Track.round', {'sticky': 'nsew'})])
        self._rounded(
            style,
            'Mode.round',
            c['track'],
            [
                ((), c['track'], c['track']),
                (('selected',), c['purple_soft'], c['purple_soft']),
                (('disabled',), c['track'], c['track']),
                (('active',), c['hover'], c['hover']),
            ],
            radius=7,
        )
        style.layout('Mode.Toolbutton', button_layout('Mode.round', 'Toolbutton'))
        style.configure('Mode.Toolbutton', padding=(12, 4), font=(mono, 9), foreground=c['muted'])
        style.map(
            'Mode.Toolbutton',
            foreground=[
                ('disabled', c['off_text']),
                ('selected', c['purple_dark']),
                ('active', c['ink']),
            ],
        )
        style.layout('Shape.TMenubutton', button_layout('Plain.round', 'Menubutton'))
        style.configure('Shape.TMenubutton', padding=(14, 5), font=(f, 10, 'bold'))
        style.map('Shape.TMenubutton', foreground=[('disabled', c['off_text'])])

        # number fields: cream, outlined in blue while typing, quiet arrows
        self._rounded(
            style,
            'Field.round',
            c['panel'],
            [
                ((), c['cream'], c['cream']),
                (('disabled',), c['off'], c['off']),
                (('focus',), c['panel'], c['blue']),
            ],
            radius=7,
            padding=3,
        )
        style.layout(
            'TSpinbox',
            [
                (
                    'Field.round',
                    {
                        'sticky': 'nsew',
                        'children': [
                            (
                                'null',
                                {
                                    'side': 'right',
                                    'sticky': '',
                                    'children': [
                                        ('Spinbox.uparrow', {'side': 'top', 'sticky': 'e'}),
                                        ('Spinbox.downarrow', {'side': 'bottom', 'sticky': 'e'}),
                                    ],
                                },
                            ),
                            (
                                'Spinbox.padding',
                                {
                                    'sticky': 'nsew',
                                    'children': [('Spinbox.textarea', {'sticky': 'nsew'})],
                                },
                            ),
                        ],
                    },
                )
            ],
        )
        style.configure(
            'TSpinbox',
            padding=(6, 2),
            arrowsize=9,
            arrowcolor=c['muted'],
            background=c['cream'],
            fieldbackground=c['cream'],
            bordercolor=c['cream'],
            lightcolor=c['cream'],
            darkcolor=c['cream'],
        )
        style.map(
            'TSpinbox',
            foreground=[('disabled', c['off_text'])],
            fieldbackground=[('focus', c['panel'])],
            background=[('focus', c['panel'])],
            bordercolor=[('focus', c['panel'])],
            lightcolor=[('focus', c['panel'])],
            darkcolor=[('focus', c['panel'])],
        )

        # small checkboxes: a 13 px rounded box, purple with a white tick when on
        boxes = []
        for states, fill, border, mark in (
            ((), c['panel'], c['line_dark'], None),
            (('disabled', 'selected'), c['off_text'], c['off_text'], c['panel']),
            (('disabled',), c['off'], c['line'], None),
            (('selected',), c['purple'], c['purple'], c['panel']),
            (('active',), c['panel'], c['purple'], None),
        ):
            box = rounded_rgb(13, 13, 3.5, fill, border, c['panel'], check=mark)
            box = np.concatenate((box, np.tile(hex_rgb(c['panel']), (13, 5, 1))), axis=1)
            image = photo(root, box)  # 5 px of card color is the gap before the text
            self._images.append(image)
            boxes.append((states, image))
        style.element_create(
            'Small.indicator',
            'image',
            boxes[0][1],
            *[(*states, image) for states, image in boxes[1:]],
        )
        style.layout(
            'Small.TCheckbutton',
            [
                (
                    'Checkbutton.padding',
                    {
                        'sticky': 'nsew',
                        'children': [
                            ('Small.indicator', {'side': 'left', 'sticky': ''}),
                            ('Checkbutton.label', {'side': 'left', 'sticky': 'nsew'}),
                        ],
                    },
                )
            ],
        )
        style.configure(
            'Small.TCheckbutton',
            background=c['panel'],
            foreground=c['muted'],
            font=(f, 9),
            padding=(2, 1),
        )
        style.map(
            'Small.TCheckbutton',
            foreground=[('disabled', c['off_text'])],
            background=[('active', c['panel'])],
        )

        # step chips: done (soft green with a drawn tick), next (soft purple), later (plain)
        tick = rounded_rgb(
            11, 11, 0.5, c['green_soft'], c['green_soft'], c['green_soft'], check=c['green_dark']
        )
        self.tick = photo(root, tick)
        for name, fill, text in (
            ('Done', c['green_soft'], c['green_dark']),
            ('Next', c['purple_soft'], c['purple_dark']),
            ('Later', c['bg'], c['muted']),
        ):
            self._rounded(style, f'Step{name}.round', c['bg'], [((), fill, fill)], radius=12)
            style.layout(f'Step{name}.TLabel', label_layout(f'Step{name}.round'))
            style.configure(f'Step{name}.TLabel', foreground=text, padding=(12, 4), font=(mono, 9))

    # BEGIN_CITATION [5b]
    def _scroll_column(self, parent):
        """
        Make the left column: it scrolls when the window is too short for all of its cards.

        :param parent: frame with the column in grid (row 0, column 0)
        :return: the frame to pack the cards into
        """
        holder = ttk.Frame(parent)
        holder.grid(row=0, column=0, sticky='nsew', padx=(0, 14))
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)
        canvas = tk.Canvas(holder, bg=COLORS['bg'], highlightthickness=0, bd=0)
        canvas.grid(row=0, column=0, sticky='nsew')
        bar = ttk.Scrollbar(holder, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        inner = ttk.Frame(canvas)
        window = canvas.create_window(0, 0, window=inner, anchor='nw')

        def fit(_event=None):
            # at least the visible height, so the Pattern card still expands into spare room
            # as wide as the cards want to be (the canvas does not size itself to its content)
            if int(canvas.cget('width')) != inner.winfo_reqwidth():
                canvas.configure(width=inner.winfo_reqwidth())
            need, have = inner.winfo_reqheight(), canvas.winfo_height()
            height = max(need, have)
            canvas.itemconfigure(window, width=canvas.winfo_width(), height=height)
            canvas.configure(scrollregion=(0, 0, canvas.winfo_width(), height))
            if need > have + 1:
                bar.grid(row=0, column=1, sticky='ns', padx=(4, 0))
            else:
                bar.grid_remove()
                canvas.yview_moveto(0)

        def wheel(event):
            if bar.winfo_ismapped():
                step = -1 if getattr(event, 'num', 0) == 4 or getattr(event, 'delta', 0) > 0 else 1
                canvas.yview_scroll(step * 2, 'units')

        def on_enter(_event):
            for seq in ('<Button-4>', '<Button-5>', '<MouseWheel>'):
                canvas.bind_all(seq, wheel)

        def on_leave(_event):
            for seq in ('<Button-4>', '<Button-5>', '<MouseWheel>'):
                canvas.unbind_all(seq)

        canvas.bind('<Configure>', fit)
        holder.bind('<Enter>', on_enter)
        holder.bind('<Leave>', on_leave)
        # call when a card changes height; refit again once Tk has recomputed the sizes
        self.fit_left = lambda: (self.root.after_idle(fit), self.root.after(60, fit))
        return inner

    # END_CITATION

    def _card(self, parent, title, family, expand=False):
        """Make a rounded card with a small title; return its body frame."""
        card = ttk.Frame(parent, style='Card.TFrame', padding=(18, 12))
        card.pack(fill='both' if expand else 'x', expand=expand, pady=(0, 14))
        ttk.Label(card, text=title.upper(), style='Header.TLabel').pack(anchor='w')
        body = ttk.Frame(card, style='Body.TFrame')
        body.pack(fill='both' if expand else 'x', expand=expand, pady=(10, 2))
        return body

    def _stepper(self, parent):
        """Row showing the order of use: 1 Launch -> ... -> 5 Stitch."""
        row = ttk.Frame(parent)
        row.pack(fill='x', pady=(2, 0))
        labels = []
        for i, name in enumerate(STEPS):
            if i:
                ttk.Label(row, text='—', foreground=COLORS['line_dark'], font=(self.mono, 9)).pack(
                    side='left', padx=4
                )
            label = ttk.Label(row, text=f'{i + 1}  {name.upper()}', style='StepLater.TLabel')
            label.pack(side='left')
            labels.append(label)
        return labels

    def _robot_card(self, parent, family):
        body = self._card(parent, 'Bring-up', family)
        row = ttk.Frame(body, style='Body.TFrame')
        row.pack(fill='x')
        self.launch_btn = ttk.Button(
            row, text='1  Launch', style='Primary.TButton', command=self.start_launch
        )
        self.launch_btn.pack(side='left')
        self.stop_btn = ttk.Button(
            row, text='Stop', style='Stop.TButton', command=self.stop_launch
        )
        self.stop_btn.pack(side='left', padx=8)
        self.demo_box = ttk.Checkbutton(
            row, text='Demo (mock hardware)', variable=self.demo, style='Small.TCheckbutton'
        )
        self.demo_box.pack(side='right')
        # Off by default: not everyone has foxglove_bridge installed
        self.foxglove_box = ttk.Checkbutton(
            row, text='Foxglove', variable=self.foxglove, style='Small.TCheckbutton'
        )
        self.foxglove_box.pack(side='right', padx=(0, 10))
        row = ttk.Frame(body, style='Body.TFrame')
        row.pack(fill='x', pady=(8, 0))
        self.contact_btn = ttk.Button(
            row, text='2  Enable contact sensing', command=self.activate_contact
        )
        self.contact_btn.pack(side='left')
        self.setup_btn = ttk.Button(row, text='3  Calibrate fabric height', command=self.setup)
        self.setup_btn.pack(side='left', padx=8)
        ttk.Label(body, textvariable=self.contact_text, style='Muted.TLabel').pack(
            anchor='w', pady=(6, 0)
        )
        ttk.Label(body, textvariable=self.services, style='Muted.TLabel').pack(anchor='w')

    def _pattern_card(self, parent, family):
        body = self._card(parent, 'Pattern', family, expand=True)
        modes = ttk.Frame(body, style='Track.TFrame', padding=3)
        modes.pack(anchor='w')
        self.mode_btns = []
        for value, text in MODES:
            button = ttk.Radiobutton(
                modes, text=text.upper(), value=value, variable=self.mode, style='Mode.Toolbutton'
            )
            button.pack(side='left')
            self.mode_btns.append(button)

        self.mode_panels = {}
        holder = ttk.Frame(body, style='Body.TFrame')
        holder.pack(fill='x', pady=(12, 0))

        shape = ttk.Frame(holder, style='Body.TFrame')
        self.mode_panels['shape'] = shape
        self.shape_mb = ttk.Menubutton(
            shape, textvariable=self.shape_label, style='Shape.TMenubutton'
        )
        self.shape_menu = tk.Menu(
            self.shape_mb,
            tearoff=False,
            bg=COLORS['panel'],
            fg=COLORS['ink'],
            activebackground=COLORS['cream'],
            activeforeground=COLORS['ink'],
            activeborderwidth=0,
            font=(self.ui_family, 10),
            relief='flat',
            bd=4,
        )
        for name in SHAPE_NAMES:
            self.shape_menu.add_radiobutton(
                label=name.capitalize(), value=name, variable=self.shape
            )
        self.shape_mb['menu'] = self.shape_menu
        # opens on click (Menubutton default): a hover post() never closed by itself
        self.shape_mb.pack(anchor='w')

        image = ttk.Frame(holder, style='Body.TFrame')
        self.mode_panels['image'] = image
        ttk.Label(
            image,
            style='Card.TLabel',
            justify='left',
            wraplength=430,
            text=(
                'Pick a PNG or JPG of one dark shape on a light background, or a transparent PNG. '
                'Its outline is stitched, plus rows filling the inside with Fill inside (holes '
                'stay empty). Size is its larger side.'
            ),
        ).pack(anchor='w')
        row = ttk.Frame(image, style='Body.TFrame')
        row.pack(fill='x', pady=(6, 0))
        self.image_btn = ttk.Button(row, text='Choose image…', command=self.choose_image)
        self.image_btn.pack(side='left')
        self.fill_box = ttk.Checkbutton(
            row,
            text='Fill inside',
            variable=self.image_fill,
            style='Small.TCheckbutton',
            command=self._schedule_preview,
        )
        self.fill_box.pack(side='left', padx=(10, 0))
        ttk.Label(row, textvariable=self.image_name, style='Muted.TLabel').pack(
            side='left', padx=(10, 0)
        )

        # size, rotation and center: shared by Shape and Image, shown under their panel
        self.placement = ttk.Frame(body, style='Body.TFrame')
        self.shape_entries = []
        fields = (
            ('Size (mm)', self.size_mm, 5, 150, 1),
            ('Rotation (° CCW)', self.rot_deg, -180, 180, 5),
            ('Center x (mm)', self.cx_mm, -80, 80, 1),
            ('Center y (mm)', self.cy_mm, -80, 80, 1),
        )
        for i, (label, var, low, high, step) in enumerate(fields):
            ttk.Label(self.placement, text=label, style='Card.TLabel').grid(
                row=i // 2, column=2 * (i % 2), sticky='w', padx=(0, 10), pady=4
            )
            spin = ttk.Spinbox(
                self.placement, textvariable=var, from_=low, to=high, increment=step, width=7
            )
            spin.grid(row=i // 2, column=2 * (i % 2) + 1, sticky='w', padx=(0, 22), pady=4)
            self.shape_entries.append(spin)

        drawing = ttk.Frame(holder, style='Body.TFrame')
        self.mode_panels['drawing'] = drawing
        ttk.Label(
            drawing,
            style='Card.TLabel',
            justify='left',
            wraplength=430,
            text=(
                'Draw ONE continuous line with a sharpie inside the dashed margin, park the arm '
                "out of the scene camera's view, then Load. Approve it in the camera window "
                'with "a" (reject with "r"). The stitches land where you drew.'
            ),
        ).pack(anchor='w')

        mouse = ttk.Frame(holder, style='Body.TFrame')
        self.mode_panels['mouse'] = mouse
        ttk.Label(
            mouse,
            style='Card.TLabel',
            justify='left',
            wraplength=430,
            text=(
                'Click and drag on the fabric view to sketch one continuous line. Ends that meet '
                'close into a loop. Drawing again starts over.'
            ),
        ).pack(anchor='w')
        row = ttk.Frame(mouse, style='Body.TFrame')
        row.pack(fill='x', pady=(6, 0))
        self.clear_sketch_btn = ttk.Button(row, text='Clear sketch', command=self.clear_sketch)
        self.clear_sketch_btn.pack(side='left')
        self.open_sketch_btn = ttk.Button(row, text='Open sketch…', command=self.open_sketch)
        self.open_sketch_btn.pack(side='left', padx=(8, 0))

        # Load sits at the bottom of the card, right above Stitch
        self.load_btn = ttk.Button(body, text='4  Load pattern', command=self.load_pattern)
        self.load_btn.pack(side='bottom', anchor='w', pady=(8, 0))
        ttk.Label(body, textvariable=self.preview_note, style='Muted.TLabel', wraplength=430).pack(
            side='bottom', anchor='w', pady=(8, 0)
        )

    def _stitch_card(self, parent, family):
        body = self._card(parent, 'Stitch', family)
        self.stitch_btn = ttk.Button(body, text='5  Stitch pattern', command=self.stitch)
        self.stitch_btn.pack(anchor='w')

    def _fabric_card(self, parent, family):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        title = ttk.Frame(parent, style='Body.TFrame')
        title.grid(row=0, column=0, sticky='ew')
        ttk.Label(title, text='FABRIC PREVIEW', style='Header.TLabel').pack(side='left')
        ttk.Label(title, text='platform frame · mm', style='Legend.TLabel').pack(side='right')
        self.view = FabricView(
            parent, on_sketch=self.sketch_done, on_hover=self._show_cursor, family=self.mono
        )
        self.view.grid(row=1, column=0, sticky='nsew', pady=(10, 10))
        legend = ttk.Frame(parent, style='Body.TFrame')
        legend.grid(row=2, column=0, sticky='ew')
        for color, text in (
            (COLORS['blue'], 'loaded'),
            (COLORS['pink'], 'stitched'),
            (COLORS['orange'], 'preview'),
            (COLORS['red'], 'off fabric'),
            (COLORS['margin'], 'margin'),
        ):
            ttk.Label(legend, text='●', foreground=color, style='Legend.TLabel').pack(
                side='left', padx=(0, 4)
            )
            ttk.Label(legend, text=text, style='Legend.TLabel').pack(side='left', padx=(0, 14))
        ttk.Label(legend, textvariable=self.cursor, style='Legend.TLabel').pack(
            side='left', padx=(6, 0)
        )
        self.clear_btn = ttk.Button(legend, text='Clear stitched', command=self.clear_history)
        self.clear_btn.pack(side='right')

    def _show_cursor(self, xy):
        self.cursor.set('' if xy is None else f'cursor  x {xy[0]:.1f} mm,  y {xy[1]:.1f} mm')

    # ---- preview -------------------------------------------------------------------------

    def shape_values(self):
        """
        Read the shape fields.

        :return: (size m, rotation deg, center x m, center y m), or None if a field is invalid
        """
        try:
            size, rot, cx, cy = (
                float(v.get()) for v in (self.size_mm, self.rot_deg, self.cx_mm, self.cy_mm)
            )
        except ValueError:
            return None
        if size <= 0 or not all(np.isfinite((size, rot, cx, cy))):
            return None
        return size / 1000, rot, cx / 1000, cy / 1000

    # BEGIN_CITATION [5b]
    def _schedule_preview(self):
        """Update the preview shortly after the last edit, not on every keystroke."""
        if self._preview_job is not None:
            self.root.after_cancel(self._preview_job)
        self._preview_job = self.root.after(120, self._run_preview)

    def _run_preview(self):
        self._preview_job = None
        self.update_preview()

    # END_CITATION

    def update_preview(self):
        """Recompute the shape preview and the note under the pattern controls."""
        mode = self.mode.get()
        self.shape_label.set(f'Shape: {self.shape.get().capitalize()}  ▾')
        if mode != self._packed_mode:  # Shape and Image share the size/rotation/center fields
            if mode in ('shape', 'image'):
                self.placement.pack(fill='x', pady=(6, 0))
            else:
                self.placement.pack_forget()
        # BEGIN_CITATION [5b]
        if mode != self._packed_mode:
            for name, panel in self.mode_panels.items():
                if name == mode:
                    panel.pack(fill='x')
                else:
                    panel.pack_forget()
            self._packed_mode = mode
            self.fit_left()
        # END_CITATION
        self.view.sketch_on = mode == 'mouse'
        self.view.preview = None
        note = ''
        if mode == 'shape':
            values = self.shape_values()
            if values is None:
                note = 'Enter numbers: size > 0 mm, rotation in degrees, center in mm.'
            else:
                size, rot, cx, cy = values
                stroke, closed = make_shape(self.shape.get(), size)
                stroke = place(stroke, center=(cx, cy), rotation_deg=rot)
                points = resample(
                    as_stroke(stroke),
                    STITCH_LENGTH,
                    corner_angle_deg=CORNER_ANGLE_DEG,
                    closed=closed,
                )
                if closed:
                    points = np.vstack((points, points[:1]))
                self.view.preview = points
                note = self._fit_note(points)
        elif mode == 'image':
            points = self.image_points()
            if self.image_outline is None:
                note = 'Choose an image.'
            elif points is None:
                note = 'Enter numbers: size > 0 mm, rotation in degrees, center in mm.'
            else:
                # the same steps pattern_node takes with a mouse sketch
                closed = not self.image_fill.get()
                stitches = resample(
                    simplify(as_stroke(points), NODE_SIMPLIFY, closed=closed),
                    STITCH_LENGTH,
                    corner_angle_deg=CORNER_ANGLE_DEG,
                    closed=closed,
                )
                if closed:
                    stitches = np.vstack((stitches, stitches[:1]))
                self.view.preview = stitches
                note = self._fit_note(self.view.preview)
        elif mode == 'mouse':
            if len(self.view.sketch) >= 2:
                note = self._fit_note(np.array(self.view.sketch), sketch=True)
            else:
                note = 'No sketch yet.'
        self.preview_note.set(note)
        self.view.redraw()
        self.refresh()

    def _fit_note(self, points, sketch=False):
        """Say how many stitches and whether the pattern fits on the fabric."""
        over = outside_by(points, self.view.bound, EDGE_MARGIN)
        if over > 0:
            return (
                f'Off the fabric by {over * 1000:.1f} mm (must stay '
                f'{EDGE_MARGIN * 1000:.0f} mm inside the edge): pattern_node will refuse it.'
            )
        if sketch:
            length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
            stitches = length / STITCH_LENGTH
            return f'Sketch: {length * 1000:.0f} mm long, about {stitches:.0f} stitches.'
        return f'Preview: {len(points)} stitches, fits on the fabric.'

    def choose_image(self):
        """Pick a picture and trace the outline of its biggest shape."""
        path = filedialog.askopenfilename(
            parent=self.root,
            title='Choose an image to outline',
            filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp'), ('All files', '*')],
        )
        if not path:
            return
        picture = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        self._fill_cache = (None, None)
        try:
            if picture is None:
                raise ValueError('could not read it as an image')
            self.image_outline, _ = contour_from_image(picture, 1.0)
            self.image_picture = picture
        except ValueError as error:
            self.image_outline = None
            self.image_picture = None
            self.image_name.set('No image chosen.')
            self.status_bad = True
            self.status.set(f'{os.path.basename(path)}: {error}')
        else:
            self.image_name.set(os.path.basename(path))
            self.status_bad = False
            self.status.set(f'Traced {os.path.basename(path)}: set its size and place, then Load.')
        self._refresh_key = None
        self.update_preview()

    def image_points(self):
        """
        Place the traced outline (or outline and fill) with the size, rotation and center fields.

        :return: (N, 2) points in m, or None if not ready: a closed outline (last point =
            first), or with Fill inside one open stroke
        """
        values = self.shape_values()
        if self.image_outline is None or values is None:
            return None
        size, rot, cx, cy = values
        if self.image_fill.get():
            # planning a fill takes ~0.1 s, and refresh() asks every poll: plan once per size
            if self._fill_cache[0] != size:
                try:
                    stroke, _ = fill_from_image(self.image_picture, size, FILL_SPACING)
                except ValueError:
                    stroke = None
                self._fill_cache = (size, stroke)
            stroke = self._fill_cache[1]
            if stroke is None:
                return None
            return place(stroke, center=(cx, cy), rotation_deg=rot)
        points = place(self.image_outline * size, center=(cx, cy), rotation_deg=rot)
        points = simplify(as_stroke(points), IMAGE_SIMPLIFY, closed=True)
        # end on the start: pattern_node sees a loop when the sketch's ends meet
        return np.vstack((points, points[:1]))

    def sketch_done(self):
        """Update the note and buttons when a mouse sketch ends."""
        self.update_preview()

    def open_sketch(self):
        """
        Replay a sketch saved as a CSV file onto the fabric view, as if drawn by hand.

        The file has one point per line, x_mm,y_mm in the platform frame; lines that are not
        two numbers (a header) are skipped. The sketch is then loaded like a mouse sketch.
        """
        path = filedialog.askopenfilename(
            parent=self.root,
            title='Open a sketch (x_mm,y_mm per line)',
            filetypes=[('Sketch', '*.csv *.txt'), ('All files', '*')],
        )
        if not path:
            return
        points = []
        try:
            with open(path) as sketch_file:
                for line in sketch_file:
                    parts = line.replace(';', ',').split(',')
                    try:
                        points.append((float(parts[0]) / 1000, float(parts[1]) / 1000))
                    except (ValueError, IndexError):
                        continue
        except (OSError, ValueError) as error:  # unreadable, or not text (a picture)
            points = []
            self.status.set(f'{os.path.basename(path)}: not a sketch file ({error})')
        if len(points) < 2:
            self.status_bad = True
            if not self.status.get().startswith(os.path.basename(path)):
                self.status.set(f'{os.path.basename(path)}: no x_mm,y_mm points in it')
            self._refresh_key = None
            self.refresh()
            return
        self.status_bad = False
        self.status.set(f'Drawing {os.path.basename(path)} ({len(points)} points)…')
        self._replay(points, 0, os.path.basename(path))

    def _replay(self, points, shown, name):
        """Show the next few points of an opened sketch, then come back for more."""
        ticks = max(1, int(REPLAY_SECONDS * 1000 / 30))
        step = max(1, int(np.ceil(len(points) / ticks)))
        shown = min(len(points), shown + step)
        self.view.sketch = list(points[:shown])
        self.view.redraw()
        if shown < len(points):
            self._replay_job = self.root.after(30, self._replay, points, shown, name)
        else:
            self._replay_job = None
            self.status.set(f'Sketched {name}: check the preview, then Load.')
            self.sketch_done()

    def clear_sketch(self):
        """Forget the mouse sketch."""
        if self._replay_job is not None:
            self.root.after_cancel(self._replay_job)
            self._replay_job = None
        self.view.sketch = []
        self.update_preview()

    def clear_history(self):
        """Forget the stitched patterns shown on the fabric."""
        self.view.history = []
        self.view.redraw()

    # ---- actions -------------------------------------------------------------------------

    def start_launch(self):
        """Run stitch.launch.xml."""
        if not self.demo.get() and not messagebox.askokcancel(
            'Real robot',
            'Launching for the real UR7e. start_robot.launch.py must already be running, '
            'and the e-stop must be in reach. Continue?',
        ):
            return
        try:
            self.launch.start(self.demo.get(), self.foxglove.get())
        except OSError as exc:
            self.status.set(f'Could not start launch: {exc}')
            return
        self.loaded = None
        self.calibrated = False
        self.stitched = False
        self.contact = None
        self.contact_text.set(f'{CONTACT_CONTROLLER}: waiting for the controller manager…')
        self.status.set('Launching… Calibrate and Load unlock when the nodes are up.')
        self.refresh()

    def stop_launch(self):
        """Stop the launch and all of its nodes."""
        if not self.launch.running():
            return
        self.status.set('Stopping all launched nodes…')
        self.root.update_idletasks()
        self.launch.stop()
        self.busy = None
        self.loaded = None
        self.calibrated = False
        self.stitched = False
        self.contact = None
        self.contact_text.set(f'{CONTACT_CONTROLLER}: not active')
        self.view.history = []  # a new fabric session starts after Stop
        self.view.loaded = None
        self.view.redraw()
        self.status.set('Stopped. Press Launch to start again.')
        self.refresh()

    def setup(self):
        """Ask stitch_node to calibrate the fabric height."""
        if self.busy or not messagebox.askokcancel(
            'Confirm motion', 'The arm will move to probe the fabric. Confirm everyone is clear.'
        ):
            return
        self.begin('setup', 'Calibrating fabric Z…')
        self.ros.call_empty(
            self.ros.setup, lambda ok, msg: self.root.after(0, self.finish, 'setup', ok, msg)
        )

    def stitch(self):
        """Ask stitch_node to stitch the loaded pattern."""
        if self.busy or not (self.calibrated and self.loaded):
            return
        if not messagebox.askokcancel(
            'Confirm stitching',
            f'The arm will stitch the {self.loaded} pattern. Confirm the thread is '
            'prepared and everyone is clear.',
        ):
            return
        self.begin('stitch', f'Stitching {self.loaded}… (the call returns when stitching ends)')
        self.ros.call_empty(
            self.ros.stitch, lambda ok, msg: self.root.after(0, self.finish, 'stitch', ok, msg)
        )

    def activate_contact(self):
        """Activate tool_contact_controller in the controller manager."""
        if self.busy:
            return
        self.begin('contact', f'Activating {CONTACT_CONTROLLER}…')
        self.ros.activate_controller(
            CONTACT_CONTROLLER, lambda ok, msg: self.root.after(0, self.finish, 'contact', ok, msg)
        )

    def load_pattern(self):
        """Send the pattern set up in the current mode to pattern_node."""
        if self.busy:
            return
        mode = self.mode.get()
        if mode == 'shape':
            values = self.shape_values()
            if values is None:
                return
            size, rot, cx, cy = values
            name = self.shape.get()
            params = {
                'pattern': name,
                'size': size,
                'center_x': cx,
                'center_y': cy,
                'rotation_deg': rot,
            }
            message = f'Loading {name}…'
        elif mode == 'drawing':
            name = 'drawing'
            params = {'pattern': 'drawing'}
            message = 'Loading the camera drawing… approve it in the camera window (a / r).'
        elif mode == 'image':
            points = self.image_points()
            if points is None:
                return
            name = 'image'
            # pattern_node stitches it the same way as a mouse sketch: one ordered stroke
            params = {
                'pattern': 'mouse',
                'mouse_x': [float(v) for v in points[:, 0]],
                'mouse_y': [float(v) for v in points[:, 1]],
            }
            what = 'filled' if self.image_fill.get() else 'outline of'
            message = f'Loading the {what} {self.image_name.get()}…'
        else:
            if len(self.view.sketch) < 2:
                return
            name = 'mouse'
            sketch = np.array(self.view.sketch)
            params = {
                'pattern': 'mouse',
                'mouse_x': [float(v) for v in sketch[:, 0]],
                'mouse_y': [float(v) for v in sketch[:, 1]],
            }
            message = 'Loading the mouse sketch…'
        self.begin(name, message)
        self.ros.call_select(
            params, lambda ok, msg: self.root.after(0, self.finish, name, ok, msg)
        )

    def begin(self, name, message):
        """Mark a service call as in flight."""
        self.busy = name
        self.status_bad = False
        self.status.set(message)
        self.refresh()

    def finish(self, name, ok, message):
        """Report a finished service call. Runs on the Tk thread."""
        self.busy = None
        self.status_bad = not ok
        if name == 'contact':
            self.contact = ok
            self.contact_text.set(f'{CONTACT_CONTROLLER}: {message}')
            self.status.set(
                (
                    'Contact sensing ready. '
                    if ok
                    else 'Contact sensing NOT active: calibration cannot sense the fabric. '
                )
                + message
            )
        elif not ok:
            self.status.set(f'{name} failed: {message or "no reason given"}')
        elif name == 'setup':
            self.calibrated = True
            self.status.set(
                'Calibration finished. Check the stitch_node output below for the result.'
            )
        elif name == 'stitch':
            self.stitched = True
            if self.ros.pattern is not None:
                self.view.history.append(self.ros.pattern.copy())
                self.view.redraw()
            self.status.set(
                'Stitch pattern returned. stitch_node does not report success: '
                'check its output below.'
            )
        else:
            self.loaded = name
            self.stitched = False
            if name == 'mouse':
                self.view.sketch = []  # it is the loaded pattern now
                self.update_preview()
            self.status.set(f'Loaded {name}. pattern_node published it to /pattern.')
        self.refresh()

    # ---- state ---------------------------------------------------------------------------

    def refresh(self):
        """Enable only the buttons that make sense right now, and update the steps."""
        if not hasattr(self, 'stitch_btn'):
            return  # still building the window
        running = self.launch.running()
        setup_up = running and self.ros.setup.service_is_ready()
        select_up = running and self.ros.select.service_is_ready()
        stitch_up = running and self.ros.stitch.service_is_ready()
        idle = self.busy is None
        controllers_up = running and self.ros.controllers_ready()
        mode = self.mode.get()
        ready = {
            'shape': self.shape_values() is not None,
            'drawing': True,
            'mouse': len(self.view.sketch) >= 2,
            'image': self.image_points() is not None,
        }[mode]
        # BEGIN_CITATION [5b]
        # restyling ~15 ttk widgets every poll is costly: skip when nothing changed
        key = (
            running,
            setup_up,
            select_up,
            stitch_up,
            self.busy,
            controllers_up,
            ready,
            self.calibrated,
            self.loaded,
            self.contact,
            self.stitched,
            self.status_bad,
        )
        if key == self._refresh_key:
            return
        self._refresh_key = key
        # END_CITATION

        def enable(widget, on):
            widget.state(['!disabled'] if on else ['disabled'])

        enable(self.launch_btn, not running)
        enable(self.demo_box, not running)
        enable(self.foxglove_box, not running)
        enable(self.stop_btn, running)
        enable(self.setup_btn, setup_up and idle)
        enable(self.contact_btn, controllers_up and idle)
        enable(self.load_btn, select_up and idle and ready)
        for widget in (
            self.mode_btns
            + self.shape_entries
            + [self.clear_sketch_btn, self.shape_mb, self.image_btn, self.fill_box]
            + [self.open_sketch_btn]
        ):
            enable(widget, idle)
        enable(self.stitch_btn, stitch_up and idle and self.calibrated and bool(self.loaded))
        if not running:
            stitch_hint = ''
        elif not self.calibrated:
            stitch_hint = '  (calibrate first)'
        elif not self.loaded:
            stitch_hint = '  (load a pattern first)'
        else:
            stitch_hint = f'  ({self.loaded})'
        self.stitch_btn.configure(text='5  Stitch pattern' + stitch_hint)

        if running:
            mark = {True: 'up', False: 'waiting'}
            self.services.set(
                f'/setup: {mark[setup_up]}    /select_pattern: {mark[select_up]}'
                f'    /stitch_pattern: {mark[stitch_up]}'
            )
        else:
            self.services.set('Nodes not running')

        done = [
            running and setup_up and select_up,
            bool(self.contact),
            self.calibrated,
            bool(self.loaded),
            self.stitched,
        ]
        upcoming = next((i for i, d in enumerate(done) if not d), None)
        for i, label in enumerate(self.steps):
            if done[i]:
                label.configure(
                    text=f' {STEPS[i].upper()}',
                    style='StepDone.TLabel',
                    image=self.tick,
                    compound='left',
                )
            elif i == upcoming:
                label.configure(
                    text=f'{i + 1}  {STEPS[i].upper()}', style='StepNext.TLabel', image=''
                )
            else:
                label.configure(
                    text=f'{i + 1}  {STEPS[i].upper()}', style='StepLater.TLabel', image=''
                )

        # the button for the next step is purple, the rest stay cream; once everything is done,
        # loading another pattern is next
        primary = upcoming if upcoming is not None else 3
        buttons = (
            self.launch_btn,
            self.contact_btn,
            self.setup_btn,
            self.load_btn,
            self.stitch_btn,
        )
        for i, button in enumerate(buttons):
            button.configure(style='Primary.TButton' if i == primary else 'TButton')
        if self.busy is not None:
            dot = 'DotBusy'
        elif self.status_bad:
            dot = 'DotBad'
        else:
            dot = 'DotOk' if running else 'DotIdle'
        self.status_dot.configure(style=f'{dot}.TLabel')

    def poll_ros(self):
        """Spin ROS from the Tk loop, and refresh the buttons every half second."""
        self.ros.spin()
        if self.ros.version != self._seen_version:
            self._seen_version = self.ros.version
            if self.ros.bound is not None:
                self.view.bound = self.ros.bound
            self.view.loaded = self.ros.pattern if self.launch.running() else None
            self.update_preview()
        self._ticks = getattr(self, '_ticks', 0) + 1
        if self._ticks % 25 == 0:
            if self.launch.proc is not None and not self.launch.running():
                self.launch.proc = None
                self.busy = None
                self.status.set('The launch exited on its own. See the output below.')
            # activate tool contact once, as soon as the controller manager is up
            if (
                self.contact is None
                and self.busy is None
                and self.launch.running()
                and self.ros.controllers_ready()
            ):
                self.activate_contact()
            self.refresh()
        self.root.after(20, self.poll_ros)

    def poll_log(self):
        """Move new launch output into the log box."""
        lines = []
        while True:
            try:
                lines.append(self.launch.lines.get_nowait())
            except queue.Empty:
                break
        if lines:
            at_bottom = self.log.yview()[1] > 0.99
            self.log.configure(state='normal')
            self.log.insert('end', '\n'.join(lines) + '\n')
            excess = int(self.log.index('end-1c').split('.')[0]) - LOG_LINES
            if excess > 0:
                self.log.delete('1.0', f'{excess + 1}.0')
            self.log.configure(state='disabled')
            if at_bottom:
                self.log.see('end')
        self.root.after(100, self.poll_log)

    def close(self):
        """Stop the launch, then close the window."""
        if self.launch.running():
            if not messagebox.askokcancel('Quit', 'Closing stops every launched node. Quit?'):
                return
            self.status.set('Stopping all launched nodes…')
            self.root.update_idletasks()
            self.launch.stop()
        self.ros.close()
        self.root.destroy()


def main(args=None):
    """Open the window."""
    root = tk.Tk()
    panel = StitchPanel(root)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        panel.launch.stop()
        panel.ros.close()


if __name__ == '__main__':
    main()
