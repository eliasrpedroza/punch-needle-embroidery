# motion_planning

ME495 HW3 Part II, Group 4.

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

## Git
Follow the [Simple Git Workflow](https://nu-msr.github.io/hackathon/git_intro.html#simple-git-workflow).
