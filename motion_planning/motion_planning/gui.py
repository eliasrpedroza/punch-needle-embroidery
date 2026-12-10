"""
Operator window that runs stitch.launch.xml and drives the stitching nodes.

Starts and stops ``ros2 launch motion_planning stitch.launch.xml`` as a child
process, calls stitch_node's setup and stitch_pattern services, and loads
patterns into pattern_node. Closing the window also stops the launch, so no nodes are left
running in the background.

After Launch it also activates tool_contact_controller (the same as
``ros2 control switch_controllers --activate tool_contact_controller``), which
stitch_node needs to stop moves on fabric contact.

CLIENTS:
    setup (std_srvs/srv/Empty): stitch_node calibrates the fabric height
    stitch_pattern (std_srvs/srv/Empty): stitch_node stitches the loaded pattern
    /stitch_node/set_parameters (rcl_interfaces/srv/SetParameters): sets
        stitch_node's start_offset, which moves where the first stitch goes
    select_pattern (rcl_interfaces/srv/SetParametersAtomically): pattern_node
        builds and publishes the chosen shape, keeping its other parameters
    /controller_manager/list_controllers (controller_manager_msgs/srv/ListControllers)
    /controller_manager/switch_controller (controller_manager_msgs/srv/SwitchController)

This window is not an emergency stop. Use the robot's physical safety controls.
"""

import math
import os
import queue
import signal
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox
from tkinter import scrolledtext
from tkinter import ttk

from controller_manager_msgs.srv import ListControllers
from controller_manager_msgs.srv import SwitchController
from motion_planning.pattern import SHAPE_NAMES
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.parameter import Parameter
from std_srvs.srv import Empty

LAUNCH_CMD = ['ros2', 'launch', 'motion_planning', 'stitch.launch.xml']
STOP_TIMEOUT_S = 15.0  # how long launch gets to shut down cleanly before it is killed
LOG_LINES = 500  # launch output lines kept in the window
CONTACT_CONTROLLER = 'tool_contact_controller'
MAX_OFFSET_MM = 100.0  # largest start offset accepted per axis, to catch typos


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
        cmd = LAUNCH_CMD + [f'demo:={"true" if demo else "false"}',
                            f'foxglove:={"true" if foxglove else "false"}']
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
        for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 5.0),
                          (signal.SIGKILL, 2.0)):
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
    """Service clients for the stitching nodes. Spun from the Tk event loop."""

    def __init__(self):
        """Create the node and its clients."""
        rclpy.init()
        self.node = rclpy.create_node('stitch_gui')
        self.setup = self.node.create_client(Empty, 'setup')
        self.stitch = self.node.create_client(Empty, 'stitch_pattern')
        self.select = self.node.create_client(SetParametersAtomically, 'select_pattern')
        self.stitch_params = self.node.create_client(
            SetParameters, '/stitch_node/set_parameters')
        self.list_ctrl = self.node.create_client(
            ListControllers, '/controller_manager/list_controllers')
        self.switch_ctrl = self.node.create_client(
            SwitchController, '/controller_manager/switch_controller')

    def call_set_offset(self, dx, dy, done):
        """
        Set stitch_node's start_offset.

        :param dx: shift of the first stitch along platform x, in meters
        :param dy: shift of the first stitch along platform y, in meters
        :param done: called as done(ok, message) when the call finishes
        """
        request = SetParameters.Request()
        request.parameters = [
            Parameter('start_offset', value=[float(dx), float(dy)]).to_parameter_msg()]

        def finished(future):
            if future.exception() is not None:
                done(False, str(future.exception()))
                return
            result = future.result().results[0]
            done(result.successful, result.reason)

        self.stitch_params.call_async(request).add_done_callback(finished)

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
            done(response.ok, f'{name} active' if response.ok
                 else f'could not activate {name}: {response.message or "switch refused"}')

        def listed(future):
            if future.exception() is not None:
                done(False, str(future.exception()))
                return
            states = {c.name: c.state for c in future.result().controller}
            if name not in states:
                done(False, f'{name} is not loaded in the controller manager '
                            '(is start_robot.launch.py running?)')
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

    def call_select(self, shape, done):
        """
        Ask pattern_node to build and publish a shape.

        :param shape: one of pattern.SHAPE_NAMES
        :param done: called as done(ok, message) when the call finishes
        """
        request = SetParametersAtomically.Request()
        request.parameters = [Parameter('pattern', value=shape).to_parameter_msg()]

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


class StitchPanel:
    """The operator window."""

    def __init__(self, root):
        """Build the window and start polling ROS and the launch output."""
        self.root = root
        self.launch = LaunchProcess()
        self.ros = RosClient()
        self.busy = None  # name of the service call in flight, if any
        self.loaded = None  # shape pattern_node last confirmed
        self.calibrated = False  # Setup finished since the last Launch
        self.offset_x = tk.StringVar(value='0')
        self.offset_y = tk.StringVar(value='0')
        self.offset_text = tk.StringVar(value='In use: 0, 0 mm (default)')
        self.contact = None  # None: not tried yet, True/False: last activation result
        self.contact_text = tk.StringVar(value=f'{CONTACT_CONTROLLER}: not active')
        self.demo = tk.BooleanVar(value=False)
        self.foxglove = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Press Launch to start the stitching nodes.')

        root.title('Punch Needle | Stitch control')
        root.geometry('760x620')
        root.minsize(620, 520)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', padding=8, font=('TkDefaultFont', 11, 'bold'))
        style.configure('Go.TButton', background='#2e7d4f', foreground='white')
        style.map('Go.TButton', background=[('disabled', '#b4c1c5'), ('active', '#256641')])
        style.configure('Stop.TButton', background='#b3352b', foreground='white')
        style.map('Stop.TButton', background=[('disabled', '#b4c1c5'), ('active', '#932a22')])
        style.configure('Loaded.TButton', background='#176b70', foreground='white')
        style.map('Loaded.TButton', background=[('disabled', '#b4c1c5'), ('active', '#12575b')])

        main = ttk.Frame(root, padding=16)
        main.pack(fill='both', expand=True)

        system = ttk.LabelFrame(main, text='System', padding=10)
        system.pack(fill='x')
        self.launch_btn = ttk.Button(system, text='Launch', style='Go.TButton',
                                     command=self.start_launch)
        self.launch_btn.pack(side='left', padx=(0, 6))
        self.stop_btn = ttk.Button(system, text='Stop', style='Stop.TButton',
                                   command=self.stop_launch)
        self.stop_btn.pack(side='left', padx=6)
        self.setup_btn = ttk.Button(system, text='Setup (calibrate fabric Z)',
                                    command=self.setup)
        self.setup_btn.pack(side='left', padx=6)
        self.contact_btn = ttk.Button(system, text='Activate tool contact',
                                      command=self.activate_contact)
        self.contact_btn.pack(side='left', padx=6)
        self.demo_box = ttk.Checkbutton(system, text='Demo (mock hardware)', variable=self.demo)
        self.demo_box.pack(side='right')
        # Off by default: not everyone has foxglove_bridge installed
        self.foxglove_box = ttk.Checkbutton(system, text='Foxglove', variable=self.foxglove)
        self.foxglove_box.pack(side='right', padx=(0, 6))

        patterns = ttk.LabelFrame(main, text='Pattern', padding=10)
        patterns.pack(fill='x', pady=(12, 0))
        self.pattern_btns = {}
        # 'drawing' asks edge_extraction for the approved drawing (see pattern_node)
        for column, shape in enumerate(SHAPE_NAMES + ('drawing',)):
            button = ttk.Button(patterns, text=shape.capitalize(),
                                command=lambda s=shape: self.select(s))
            button.grid(row=0, column=column, sticky='ew', padx=3)
            patterns.columnconfigure(column, weight=1)
            self.pattern_btns[shape] = button

        start = ttk.LabelFrame(main, text='Start position (shift of the first stitch, '
                                         'platform frame)', padding=10)
        start.pack(fill='x', pady=(12, 0))
        self.offset_entries = []
        for label, var in (('X (mm)', self.offset_x), ('Y (mm)', self.offset_y)):
            ttk.Label(start, text=label).pack(side='left', padx=(0, 4))
            entry = ttk.Entry(start, textvariable=var, width=8)
            entry.pack(side='left', padx=(0, 12))
            entry.bind('<Return>', lambda _: self.set_offset())
            self.offset_entries.append(entry)
        self.offset_btn = ttk.Button(start, text='Set start offset', command=self.set_offset)
        self.offset_btn.pack(side='left', padx=(0, 12))
        ttk.Label(start, textvariable=self.offset_text, foreground='#53696d').pack(side='left')

        self.stitch_btn = ttk.Button(main, text='Stitch pattern', style='Go.TButton',
                                     command=self.stitch)
        self.stitch_btn.pack(fill='x', pady=(12, 0))

        ttk.Label(main, textvariable=self.status, wraplength=700,
                  font=('TkDefaultFont', 11, 'bold')).pack(anchor='w', fill='x', pady=(12, 4))
        self.services = tk.StringVar()
        ttk.Label(main, textvariable=self.services, foreground='#53696d').pack(anchor='w')
        ttk.Label(main, textvariable=self.contact_text, foreground='#53696d').pack(anchor='w')

        ttk.Label(main, text='Launch output').pack(anchor='w', pady=(10, 2))
        self.log = scrolledtext.ScrolledText(main, height=14, state='disabled', wrap='none',
                                             font=('TkFixedFont', 9))
        self.log.pack(fill='both', expand=True)
        ttk.Label(main, foreground='#8a3b12',
                  text='Stop ends the software only. It is not an emergency stop: '
                       'use the pendant e-stop to halt the arm.').pack(anchor='w', pady=(6, 0))

        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()
        root.after(20, self.poll_ros)
        root.after(100, self.poll_log)

    # ---- actions -------------------------------------------------------------------------

    def start_launch(self):
        """Run stitch.launch.xml."""
        if not self.demo.get() and not messagebox.askokcancel(
                'Real robot',
                'Launching for the real UR7e. start_robot.launch.py must already be running, '
                'and the e-stop must be in reach. Continue?'):
            return
        try:
            self.launch.start(self.demo.get(), self.foxglove.get())
        except OSError as exc:
            self.status.set(f'Could not start launch: {exc}')
            return
        self.loaded = None
        self.calibrated = False
        self.contact = None
        self.offset_text.set('In use: stitching.yaml value (not set from here yet)')
        self.contact_text.set(f'{CONTACT_CONTROLLER}: waiting for the controller manager…')
        self.status.set('Launching… Setup and the pattern buttons unlock when the nodes are up.')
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
        self.contact = None
        self.offset_text.set('In use: stitching.yaml value (not set from here yet)')
        self.contact_text.set(f'{CONTACT_CONTROLLER}: not active')
        self.status.set('Stopped. Press Launch to start again.')
        self.refresh()

    def setup(self):
        """Ask stitch_node to calibrate the fabric height."""
        if self.busy or not messagebox.askokcancel(
                'Confirm motion',
                'The arm will move to probe the fabric. Confirm everyone is clear.'):
            return
        self.begin('setup', 'Calibrating fabric Z…')
        self.ros.call_empty(
            self.ros.setup, lambda ok, msg: self.root.after(0, self.finish, 'setup', ok, msg))

    def stitch(self):
        """Ask stitch_node to stitch the loaded pattern."""
        if self.busy or not (self.calibrated and self.loaded):
            return
        if not messagebox.askokcancel(
                'Confirm stitching',
                f'The arm will stitch the {self.loaded} pattern. Confirm the thread is '
                'prepared and everyone is clear.'):
            return
        self.begin('stitch', f'Stitching {self.loaded}… (the call returns when stitching ends)')
        self.ros.call_empty(
            self.ros.stitch, lambda ok, msg: self.root.after(0, self.finish, 'stitch', ok, msg))

    def set_offset(self):
        """Send the X/Y fields to stitch_node as its start_offset."""
        if self.busy or not self.ros.stitch_params.service_is_ready():
            return
        try:
            dx_mm, dy_mm = float(self.offset_x.get()), float(self.offset_y.get())
        except ValueError:
            self.status.set('Start offset: enter numbers in mm, e.g. 10 or -5.5')
            return
        if not all(math.isfinite(v) and abs(v) <= MAX_OFFSET_MM for v in (dx_mm, dy_mm)):
            self.status.set(f'Start offset: each axis must be within ±{MAX_OFFSET_MM:g} mm')
            return
        self.begin('offset', f'Setting start offset to {dx_mm:g}, {dy_mm:g} mm…')

        def done(ok, msg):
            if ok:
                self.offset_text.set(f'In use: {dx_mm:g}, {dy_mm:g} mm')
            self.root.after(0, self.finish, 'offset', ok, msg)
        self.ros.call_set_offset(dx_mm / 1000, dy_mm / 1000, done)

    def activate_contact(self):
        """Activate tool_contact_controller in the controller manager."""
        if self.busy:
            return
        self.begin('contact', f'Activating {CONTACT_CONTROLLER}…')
        self.ros.activate_controller(
            CONTACT_CONTROLLER,
            lambda ok, msg: self.root.after(0, self.finish, 'contact', ok, msg))

    def select(self, shape):
        """
        Load a pattern into pattern_node.

        :param shape: one of pattern.SHAPE_NAMES
        """
        if self.busy:
            return
        self.begin(shape, f'Loading {shape}…')
        self.ros.call_select(
            shape, lambda ok, msg: self.root.after(0, self.finish, shape, ok, msg))

    def begin(self, name, message):
        """Mark a service call as in flight."""
        self.busy = name
        self.status.set(message)
        self.refresh()

    def finish(self, name, ok, message):
        """Report a finished service call. Runs on the Tk thread."""
        self.busy = None
        if name == 'contact':
            self.contact = ok
            self.contact_text.set(f'{CONTACT_CONTROLLER}: {message}')
            self.status.set(('Tool contact ready. ' if ok else 'Tool contact NOT active: Setup '
                             'cannot sense the fabric. ') + message)
        elif not ok:
            self.status.set(f'{name} failed: {message or "no reason given"}')
        elif name == 'setup':
            self.calibrated = True
            self.status.set('Setup finished. Check the stitch_node output below for the result.')
        elif name == 'offset':
            self.status.set(f'Start offset set: {self.offset_text.get()[8:]}. '
                            'It applies to the next Stitch pattern.')
        elif name == 'stitch':
            self.status.set('Stitch pattern returned. stitch_node does not report success: '
                            'check its output below.')
        else:
            self.loaded = name
            self.status.set(f'Loaded {name}. pattern_node published it to /pattern.')
        self.refresh()

    # ---- state ---------------------------------------------------------------------------

    def refresh(self):
        """Enable only the buttons that make sense right now."""
        running = self.launch.running()
        setup_up = running and self.ros.setup.service_is_ready()
        select_up = running and self.ros.select.service_is_ready()
        idle = self.busy is None

        def enable(widget, on):
            widget.state(['!disabled'] if on else ['disabled'])

        enable(self.launch_btn, not running)
        enable(self.demo_box, not running)
        enable(self.foxglove_box, not running)
        enable(self.stop_btn, running)
        enable(self.setup_btn, setup_up and idle)
        stitch_up = running and self.ros.stitch.service_is_ready()
        enable(self.stitch_btn, stitch_up and idle and self.calibrated and bool(self.loaded))
        if not running:
            stitch_hint = ''
        elif not self.calibrated:
            stitch_hint = '  (run Setup first)'
        elif not self.loaded:
            stitch_hint = '  (load a pattern first)'
        else:
            stitch_hint = f'  ({self.loaded})'
        self.stitch_btn.configure(text='Stitch pattern' + stitch_hint)
        offset_up = running and self.ros.stitch_params.service_is_ready()
        enable(self.offset_btn, offset_up and idle)
        for entry in self.offset_entries:
            enable(entry, idle)
        enable(self.contact_btn, running and self.ros.controllers_ready() and idle)
        for shape, button in self.pattern_btns.items():
            enable(button, select_up and idle)
            button.configure(style='Loaded.TButton' if shape == self.loaded else 'TButton')

        if running:
            mark = {True: 'up', False: 'waiting'}
            self.services.set(f'/setup: {mark[setup_up]}    /select_pattern: {mark[select_up]}'
                              f'    /stitch_pattern: {mark[stitch_up]}')
        else:
            self.services.set('Nodes not running')

    def poll_ros(self):
        """Spin ROS from the Tk loop, and refresh the buttons every half second."""
        self.ros.spin()
        self._ticks = getattr(self, '_ticks', 0) + 1
        if self._ticks % 25 == 0:
            if self.launch.proc is not None and not self.launch.running():
                self.launch.proc = None
                self.busy = None
                self.status.set('The launch exited on its own. See the output below.')
            # activate tool contact once, as soon as the controller manager is up
            if (self.contact is None and self.busy is None and self.launch.running()
                    and self.ros.controllers_ready()):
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
