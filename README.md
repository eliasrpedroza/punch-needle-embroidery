# motion_planning

ME495 HW3 Part II, Group 4.

## Authors
```
Phillip Crumm, Shengyang (Simon) Wang, Oliver Sterling-Angus, Elias Pedroza
```

## Setup
```
mkdir -p ~/hw3_ws/src && cd ~/hw3_ws/src
git clone git@github.com:ME495-EmbeddedSystems/F26_hw3_Group4.git motion_planning
cd ~/hw3_ws && colcon build && source install/setup.bash
```
## Launch in simulation
Start the MoveIt demo and `pick_node` together:
```
ros2 launch motion_planning pickplace.launch.xml
```

### Trigger pick service
```
ros2 service call /pick std_srvs/srv/Empty
```

## Launch with real franka
On the station, start the robot drivers and MoveIt:
```
ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda.robot
```

On your computer, start RViz and `pick_node`:
```
ros2 launch motion_planning pickplace.launch.xml demo:=false
```

Then trigger the pick service as above.

## Git
Follow the [Simple Git Workflow](https://nu-msr.github.io/hackathon/git_intro.html#simple-git-workflow).

## Video of Live Demo
https://github.com/user-attachments/assets/8bd8fb3b-ba2a-4a03-bf88-28289c54d13d

## Video of Simulation
https://github.com/user-attachments/assets/73f4631e-78ef-4163-9ace-1cf55ee2620c
