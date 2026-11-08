"""MotionPlanningInterface combining MotionPlanner, RobotState, PlanningScene."""
from motion_planner import MotionPlanner
from robot_state import RobotState
from planning_scene import PlanningScene

class MotionPlanningInterface:
    def __init__(self, node, group_name='fer_manipulator', base_frame='fer_link0'):
        self.planner = MotionPlanner(node, group_name, base_frame)
        self.robot_state = RobotState(node, group_name, base_frame)
        self.scene = PlanningScene(node, base_frame)