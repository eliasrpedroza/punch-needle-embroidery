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

## Calibrations (valid only while nothing moves)

The camera calibrations are in `motion_planning/motion_planning/config/calib/` (`easy_handeye2`
`.calib` format, but `easy_handeye2` itself is not needed: `cam_calib_node` reads and publishes them).

| File | Transform |
|---|---|
| `ur7e_wrist_d435i.calib` | `tool0 -> camera_link` (wrist D435i, serial 263022073683) |
| `ur7e_scene_d435i.calib` | `base_link -> camera2_link` (scene D435i, serial 938422076824) |

If the scene camera is bumped, camera2 needs re-calibrating. If the wrist mount moves, the wrist
needs a new hand-eye calibration, and then camera2 too (it is calibrated through the wrist camera).
Publish them (along with both D435i drivers) with `ros2 launch motion_planning cameras.launch.xml`.
Quick camera2 re-calibration (arm at rest, tags 2 and 3 visible to both cameras):
`ros2 service call /cam_calib_node/calibrate_scene std_srvs/srv/Trigger`. It publishes the new TF
right away and writes `config/calib/ur7e_scene_d435i.calib` in the source; review with `git diff`.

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
ros2 launch motion_planning cameras.launch.xml      # add foxglove:=true for Foxglove bridge
```

Before you start, the pendant must be in Automatic + Remote mode, powered on, with the brakes released.
Tool I/O "Controlled By" must be set to User, and the Robotiq Grippers URCapX must NOT be installed.

## Updating a patch

Change the code in `~/ws/ur/src/<repo>`, then regenerate its patch:

```bash
cd ~/ws/ur/src/ur7e_robotiq
git add -N . && git diff --binary > ~/path/to/F26_hw3_Group4/ws_ur/patches/ur7e_robotiq.patch && git reset -q
```

`git add -N` includes new files, and `--binary` includes the STL. If you move a repo to a new
upstream commit, update its `version:` in `ur.repos` in the same commit.
