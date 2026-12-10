"""MotionPlanningInterface combining MotionPlanner, RobotState, PlanningScene."""

from motion_planning.gripper import Gripper
from motion_planning.motion_planner import MotionPlanner
from motion_planning.planning_scene import PlanningScene
from motion_planning.planning_scene import ROBOTIQ_LINKS
from motion_planning.robot_state import RobotState


class MotionPlanningInterface:
    """
    Bundle the arm planner, gripper, robot state, and scene into one object.

    All components are clients of MoveIt's move_group node (started by the
    ur7e_robotiq_moveit_config launch files) and share the node you pass in.
    See pick_node for an example of this.

    Planning methods are async: 'await' them to block until done, or pass them to
    'node.executor.create_task()' to start now and check 'task.done()' later.
    """

    def __init__(
        self,
        node,
        group_name='ur_manipulator',
        base_frame='base_link',
        ee_link='gripper_tcp',
        finger_links=ROBOTIQ_LINKS,
        use_planning_scene=True,
    ):
        """
        Create planner, robot_state, scene, and gripper on the user's node.

        :param node: the user's rclpy Node, shared by all components
        :param group_name: MoveIt planning group for the arm
        :param base_frame: frame all poses and box positions are measured in
        :param ee_link: end-effector link whose pose is planned for and reported
        :param finger_links: gripper links allowed to touch the grasped object
        :param use_planning_scene: whether to initialize the planning scene interface
        """
        # Create the robot state first
        self.robot_state = RobotState(node, group_name, base_frame, ee_link=ee_link)

        # Give the planner access to the robot state
        self.planner = MotionPlanner(
            node,
            group_name,
            base_frame,
            ee_link=ee_link,
            robot_state=self.robot_state,
        )

        # Create the gripper (its own action, not planned through MoveIt)
        self.gripper = Gripper(node)
        
        # Create the planning scene if requested
        self.scene = None

        if use_planning_scene:
            self.scene = PlanningScene(
                node,
                base_frame,
                ee_frame=ee_link,
                finger_links=finger_links,
            )
                
