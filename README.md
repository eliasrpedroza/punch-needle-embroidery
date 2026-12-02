# motion_planning

ME495 HW3 Part II, Group 4.

## Authors
```
Phillip Crumm, Shengyang (Simon) Wang, Oliver Sterling-Angus, Elias Pedroza
```

## Robot
Branch `UR`: UR7e + Robotiq 2F-85 (+ D435i wrist mount), using the `ur7e_robotiq` stack
built in `~/ws/ur`. The original Franka version is on `main`.

## Setup
Workspace: `~/Desktop/ME450/hw3_part2`.
```
mkdir -p ~/Desktop/ME450/hw3_part2/src && cd ~/Desktop/ME450/hw3_part2/src
git clone -b UR git@github.com:ME495-EmbeddedSystems/F26_hw3_Group4.git motion_planning
source /opt/ros/lyrical/setup.bash && source ~/ws/ur/install/setup.bash
cd ~/Desktop/ME450/hw3_part2 && colcon build && source install/setup.bash
```
Use plain `colcon build`, not `--symlink-install`: this workspace was first built without it, and
switching fails. Rebuild after every code or config change.

Every terminal:
```
source /opt/ros/lyrical/setup.bash
source ~/ws/ur/install/setup.bash
source ~/Desktop/ME450/hw3_part2/install/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # PolyScope X also publishes /joint_states
```

## Launch in simulation
Mock hardware, MoveIt, RViz and `pick_node` together:
```
ros2 launch motion_planning pickplace.launch.xml
```

### Trigger pick service
```
ros2 service call /pick std_srvs/srv/Empty
```

## Launch with the real UR7e
Pendant: powered on, brakes released, **Automatic + Remote** mode, Tool I/O "Controlled By" = User.
The arm moves on command with no warning on the pendant: keep the e-stop in reach.
MoveIt plans only within +/-180 deg per joint (`ur7e_robotiq_moveit_config/config/arm_joint_limits.yaml`):
jog every joint into that range first, or planning fails on the start state.

1. Measure the scene in `base_link` (x and y are flipped from the pendant's `base` frame) and
   put it in `config/scene_setting.yaml`. `object.position` is the cube's center; the cube must be
   narrower than 85 mm. To read a position, jog the gripper there and run
   `ros2 run tf2_ros tf2_echo base_link gripper_tcp`.
   In `config/ur7e.yaml`, set `strict_grasp: true` to stop if nothing is grasped. Rebuild after
   editing either file.

2. Terminal 1, robot driver and gripper (wait for `Gripper ready.`):
   ```
   ros2 launch ur7e_robotiq_bringup start_robot.launch.py \
     robot_ip:=192.168.18.5 robot_serial:=20265702166 wrist_camera:=true
   ```

3. Terminal 2, MoveIt, RViz and `pick_node`:
   ```
   ros2 launch motion_planning pickplace.launch.xml demo:=false
   ```

4. Trigger the pick service as above.

If the robot program stops (e-stop, protective stop):
```
ros2 service call /io_and_status_controller/resend_robot_program std_srvs/srv/Trigger
```

## Git
Follow the [Simple Git Workflow](https://nu-msr.github.io/hackathon/git_intro.html#simple-git-workflow).

## Video of Live Demo (Franka, `main`)
https://github.com/user-attachments/assets/8bd8fb3b-ba2a-4a03-bf88-28289c54d13d

## Video of Simulation (Franka, `main`)
https://github.com/user-attachments/assets/73f4631e-78ef-4163-9ace-1cf55ee2620c
