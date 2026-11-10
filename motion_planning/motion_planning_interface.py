"""MotionPlanningInterface combining MotionPlanner, RobotState, PlanningScene."""

from motion_planning.motion_planner import MotionPlanner
from motion_planning.planning_scene import PlanningScene
from motion_planning.robot_state import RobotState


class MotionPlanningInterface:
    """
    Bundle the arm planner, hand planner, robot state, and scene into one object.

    All components are clients of MoveIt's move_group node (started by the Franka
    launch files) and share the node you pass in. See pick_node for an example of this.

    Planning methods are async: 'await' them to block until done, or pass them to
    'node.executor.create_task()' to start now and check 'task.done()' later.
    """

    def __init__(
        self,
        node,
        group_name='fer_manipulator',
        base_frame='fer_link0',
        ee_link='fer_hand_tcp',
        hand_group='hand',
    ):
        """
        Create planner, robot_state, scene, and hand on the user's node.

        :param node: the user's rclpy Node, shared by all components
        :param group_name: MoveIt planning group for the arm
        :param base_frame: frame all poses and box positions are measured in
        :param ee_link: end-effector link whose pose is planned for and reported
        :param hand_group: MoveIt planning group for the gripper fingers
        """
        # Pass ee_link to every component so none falls back to its own default.
        self.planner = MotionPlanner(node, group_name, base_frame, ee_link=ee_link)
        self.robot_state = RobotState(node, group_name, base_frame, ee_link=ee_link)
        # PlanningScene names its end-effector argument ee_frame.
        self.scene = PlanningScene(node, base_frame, ee_frame=ee_link)
        self.hand = MotionPlanner(node, hand_group, base_frame, ee_link=ee_link)
