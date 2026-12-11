# ws_ur: the robot workspace (`~/ws/ur`)

This folder lets everyone build the same driver stack for the UR7e + Robotiq 2F-85 + two D435i
cameras. The stack lives in a separate colcon workspace, `~/ws/ur`, not in this repo.
It is our course stack (https://nu-msr.github.io/ros_notes/ros2/ur.html) plus our own changes.

| File | What it is |
|---|---|
| `ur.repos` | The 3 upstream repos, each pinned to an exact commit |
| `patches/` | Our changes on top of those commits |
| `COLCON_IGNORE` | Stops colcon in `hw3_part2` from looking in here |

## Set up (ROS 2 Lyrical)

```bash
sudo apt install python3-vcstool python3-rosdep   # if missing
mkdir -p ~/ws/ur/src
vcs import --input ~/path/to/F26_hw3_Group4/ws_ur/ur.repos ~/ws/ur/src

git -C ~/ws/ur/src/ur7e_robotiq  apply ~/path/to/F26_hw3_Group4/ws_ur/patches/ur7e_robotiq.patch
git -C ~/ws/ur/src/realsense-ros apply ~/path/to/F26_hw3_Group4/ws_ur/patches/realsense-ros_bool-range.patch

source /opt/ros/lyrical/setup.bash
cd ~/ws/ur
rosdep install --from-paths src --ignore-src -y
colcon build
```

## What the patches change

- **`ur7e_robotiq.patch`**:
  - Wrist camera mount: the `wrist_camera:=true` launch arg, the mount xacro + STL, and the SRDF collision entries.
  - The kinematic calibration of UR7e-1 (makerspace side, IP 192.168.18.5, serial 20265702166):
    `ur7e_robotiq_bringup/config/calibration/ur7e_20265702166.yaml`.
    UR7e-2 (.6) needs its own file. Select it with upstream's `robot_serial:=20265702166` launch arg.
- **`realsense-ros_bool-range.patch`**: tag 4.59.2 + upstream PR #3607. Without it, Lyrical's rclcpp
  rejects the driver's bool parameters and the camera fails with
  `Error starting device: depth_module.enable_auto_exposure`. Uses apt `ros-lyrical-librealsense2` 2.59.2.

## Bring-up

Run this in every terminal first:

```bash
source /opt/ros/lyrical/setup.bash && source ~/ws/ur/install/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # PolyScope X also publishes /joint_states
```

Then start, in order:

```bash
ros2 launch ur7e_robotiq_bringup start_robot.launch.py robot_ip:=192.168.18.5 robot_serial:=20265702166 wrist_camera:=true
ros2 launch ur7e_robotiq_moveit_config moveit.launch.py wrist_camera:=true
```

Before you start, the pendant must be in Automatic + Remote mode, powered on, with the brakes released.
Tool I/O "Controlled By" must be set to User, and the Robotiq Grippers URCapX must NOT be installed.
