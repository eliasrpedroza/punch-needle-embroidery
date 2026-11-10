"""MotionPlanningInterface combining MotionPlanner, RobotState, PlanningScene."""

from motion_planning.motion_planner import MotionPlanner
from motion_planning.planning_scene import PlanningScene
from motion_planning.robot_state import RobotState


class MotionPlanningInterface:
    def __init__(
        self, 
        node, 
        group_name='fer_manipulator', 
        base_frame='fer_link0', 
        ee_link='fer_hand_tcp',
        hand_group='hand'
    ):
        self.planner = MotionPlanner(node, group_name, base_frame, ee_link)
        self.robot_state = RobotState(node, group_name, base_frame)
        self.scene = PlanningScene(node, base_frame)
        self.hand = MotionPlanner(node, hand_group,base_frame, ee_link)
