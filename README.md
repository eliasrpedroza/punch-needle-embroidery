# UR7e Autonomous Punch-Needle Embroidery

ME450 Final Project — Group 4 (Dream Team).

## Authors
Phillip Crumm, Shengyang (Simon) Wang, Oliver Sterling-Angus, Elias Pedroza

## Demo Video
### Calibration
https://github.com/user-attachments/assets/87d48d24-23ff-41a3-a403-7aa3ac0fb60a

### Mode 1: Default Patterns/Shapes
https://github.com/user-attachments/assets/94f7cf1a-d98e-415a-933b-d339bf116d3b

### Mode 2: Upload an Image
https://github.com/user-attachments/assets/6dd86b9d-5ed6-41b9-996d-41afe488f8c7

### Mode 3: Mouse Sketching
https://github.com/user-attachments/assets/ccbc478b-7533-4abe-92d1-024d58dc3162

### Mode 4: Traced Drawing
https://github.com/user-attachments/assets/3a55cc56-f85f-4926-9063-847b955d0943

## Overview
An autonomous punch-needle embroidery system for the UR7e robot arm. The system localizes a
movable fabric hoop in real time, probes the fabric surface, and stitches user-selected shapes,
camera-traced drawings, or freehand mouse sketches through an operator GUI.

## Hardware
- UR7e
- Robotiq 2F-85
- D435i wrist camera
- D435i scene camera

## Prerequisites (`~/ws/ur`)
This project overlays the modified `ur7e_robotiq` and `realsense-ros` workspace at `~/ws/ur`.
Follow [ws_ur/README.md](ws_ur/README.md) using the files in
`~/ws/final_project/src/F26_hw3_Group4/ws_ur/` to set up `~/ws/ur`, then build this repository in
`~/ws/final_project`.

## Quickstart

In every terminal:
```bash
source /opt/ros/lyrical/setup.bash
source ~/ws/ur/install/setup.bash
source ~/ws/final_project/install/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # PolyScope X also publishes /joint_states
```

### Real UR7e
Pendant: powered on, brakes released, **Automatic + Remote** mode.

1. Terminal 1 — robot driver and gripper:
   ```bash
   ros2 launch ur7e_robotiq_bringup start_robot.launch.py \
     robot_ip:=192.168.18.5 robot_serial:=20265702166 wrist_camera:=true
   ```
2. Terminal 2 — operator GUI (launches `stitch.launch.xml` and activates `tool_contact_controller`):
   ```bash
   ros2 run motion_planning gui
   ```

If the robot program stops (e-stop or protective stop):
```bash
ros2 service call /io_and_status_controller/resend_robot_program std_srvs/srv/Trigger
```

If the Robotiq gripper faults:
```bash
ros2 service call /robotiq_activation_controller/reactivate_gripper std_srvs/srv/Trigger
```

### Mock Hardware (Demo)
Launch the stack without physical hardware (or toggle **Demo (mock hardware)** in the GUI):
```bash
ros2 launch motion_planning stitch.launch.xml demo:=true
```

## Launch Files
- `motion_planning/launch/stitch.launch.xml`: Starts MoveIt (`demo.launch.py` or `moveit.launch.py`),
  `platform_node`, `cameras.launch.xml`, `stitch_node`, `edge_extraction`, and `pattern_node`.
  - `demo` (`false`): `true` for mock hardware; `false` for the real UR7e.
  - `wrist_camera` (`true`): Must match `start_robot.launch.py`.
  - `foxglove` (`false`): `true` to also start `foxglove_bridge`.
- `motion_planning/launch/cameras.launch.xml`: Starts both RealSense D435i cameras (`camera`
  wrist, `camera2` scene), `cam_calib_node`, and optional `foxglove_bridge`.
  - Key args: `use_wrist_cam`, `use_scene_cam`, `foxglove`.

## Nodes & Libraries
- `gui` (`motion_planning/gui.py`): Tkinter operator panel for launching the stack, running
  fabric height probing, selecting pattern mode (`shape` / `drawing` / `mouse`), and stitching.
- `stitch_node` (`motion_planning/stitch_node.py`): Probes fabric height (`/setup`), executes single
  stitches, and stitches full patterns (`/stitch_pattern`) via `MotionPlanningInterface`.
- `platform_node` (`motion_planning/platform_node.py`): Tracks platform AprilTags on `camera2`,
  broadcasts the `platform` TF, publishes `platform_pose` and `fabric_bound`, and warps
  `/fabric_topdown`.
- `cam_calib_node` (`motion_planning/cam_calib_node.py`): Publishes `tool0 -> camera_link` and
  `base_link -> camera2_link` on `/tf_static` from `motion_planning/config/calib/*.calib`; offers
  `~/calibrate_scene` (`std_srvs/srv/Trigger`) to re-fit `camera2` via Kabsch alignment.
- `pattern_node` (`motion_planning/pattern_node.py`) + `pattern.py`: Converts shapes, mouse
  sketches, or CV skeletons into ordered stitch `PoseArray` targets inside `fabric_bound`.
- `edge_extraction` (`motion_planning/edge_extraction.py`) + `tuning.py`: Extracts and
  skeletonizes Sharpie drawings from `/fabric_topdown` and serves `get_skeleton`
  (`motion_planning_interfaces/srv/GetSkeleton`).
- `motion_planning_interfaces`: Defines `srv/GetSkeleton.srv`.

## Configuration & Camera Calibration
- `motion_planning/config/stitching.yaml`: Stitching, probe, and needle parameters.
- `motion_planning/config/tuning_params.toml`: CV thresholding and skeletonization parameters.
- `motion_planning/config/calib/*.calib`: Hand-eye (`ur7e_wrist_d435i.calib`) and scene
  (`ur7e_scene_d435i.calib`) transforms. To re-calibrate `camera2` with the arm at rest and the
  platform AprilTags visible to both cameras:
  ```bash
  ros2 service call /cam_calib_node/calibrate_scene std_srvs/srv/Trigger
  ```

## System Architecture

```mermaid
flowchart TD
    subgraph Perception["Perception & Calibration"]
        direction LR
        CAMS["Dual D435i Cameras<br/>(wrist & scene)"] --> CAL["cam_calib_node<br/>(/tf_static, ~/calibrate_scene)"]
        CAMS --> PLAT["platform_node<br/>(AprilTags)"]
        CAL --> PLAT
    end

    subgraph Planning["Pattern & Operator GUI"]
        direction LR
        CV["edge_extraction<br/>(tuning.py)"] -->|"/get_skeleton"| PAT["pattern_node<br/>(pattern.py)"]
        GUI["gui<br/>(shape / drawing / mouse)"] -->|"/select_pattern"| PAT
        PAT -->|"pattern"| GUI
    end

    subgraph Execution["Motion & Stitching"]
        direction LR
        STITCH["stitch_node<br/>(MotionPlanningInterface)"] -->|"MoveIt & FollowJointTrajectoryUntil"| UR["UR7e + Robotiq 2F-85<br/>(tool_contact_controller)"]
    end

    PLAT -->|"fabric_topdown & fabric_bound"| CV
    PLAT -->|"fabric_bound"| PAT
    PLAT -->|"fabric_bound"| GUI
    PLAT -->|"platform TF"| STITCH
    PAT -->|"pattern (PoseArray)"| STITCH
    GUI -->|"/setup & /stitch_pattern"| STITCH
```
*This diagram was generated by Gemini 4 Hydrogen (High) [6b].*

1. **Calibration & Platform Tracking (`cam_calib_node`, `platform_node`)**:
   `cam_calib_node` publishes static camera extrinsics on `/tf_static` and provides
   `~/calibrate_scene` to re-anchor the scene camera (`camera2`) in `base_link` via a Kabsch fit
   against AprilTags seen by both cameras. `platform_node` tracks the platform AprilTags on `camera2`,
   broadcasts the dynamic `platform` TF, publishes the valid `fabric_bound`, and inverse-warps the
   cloth plane into `/fabric_topdown`.
2. **Pattern Generation & Vision (`gui`, `edge_extraction`, `pattern_node`)**:
   The Tkinter `gui` supports parametric shapes, camera-traced Sharpie drawings, and mouse
   sketches. For `drawing` mode, `edge_extraction` thresholds and skeletonizes `/fabric_topdown`,
   prompts user approval, and returns unordered points via `/get_skeleton`. `pattern_node` uses
   `pattern.py` to turn any input into an ordered, corner-preserving `PoseArray` verified to lie
   within `fabric_bound`.
3. **Contact Probing & Stitching (`stitch_node`, `MotionPlanningInterface`)**:
   `stitch_node` plans trajectories in the live `platform` frame. During `/setup`, it performs
   contact-force probing using `tool_contact_controller` and `FollowJointTrajectoryUntil` to
   measure the fabric plane height, then executes each stitch in `/stitch_pattern` with controlled
   plunge, lift, and wrist-unwinding checks.

## Git
Follow the [Simple Git Workflow](https://nu-msr.github.io/hackathon/git_intro.html#simple-git-workflow).
