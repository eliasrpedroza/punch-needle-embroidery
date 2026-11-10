"""MotionPlanner: plans and executes motions through MoveIt's move_group."""

from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from geometry_msgs.msg import Quaternion
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import BoundingVolume
from moveit_msgs.msg import Constraints
from moveit_msgs.msg import JointConstraint
from moveit_msgs.msg import MotionPlanRequest
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.msg import OrientationConstraint
from moveit_msgs.msg import PlanningOptions
from moveit_msgs.msg import PositionConstraint
from moveit_msgs.msg import RobotState as RobotStateMsg  # not THE RobotState
from moveit_msgs.msg import RobotTrajectory
from moveit_msgs.srv import GetCartesianPath
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header


class MotionPlanner:
    """Wrap /move_action, /compute_cartesian_path and /execute_trajectory."""

    def __init__(
        self,
        node: Node,
        group_name='fer_manipulator',
        base_frame='fer_link0',
        ee_link='fer_hand_tcp',
    ):
        """
        Create action and service clients with given UserNode for motion planning.

        :param node: ROS UserNode
        :param group_name: name of the planning group, here we use 'fer_manipulator'
        :param base_frame: the base frame of franka arm
        :param ee_link: the end-effector frame of the franka arm
        """
        self.node = node

        self._move_client = ActionClient(
            node, MoveGroup, 'move_action', callback_group=MutuallyExclusiveCallbackGroup()
        )

        self._execute_client = ActionClient(
            node,
            ExecuteTrajectory,
            'execute_trajectory',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self._cartesian_client = node.create_client(
            GetCartesianPath,
            'compute_cartesian_path',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self._param_client = node.create_client(
            GetParameters,
            '/move_group/get_parameters',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self.group_name = group_name
        self.base_frame = base_frame
        self.ee_link = ee_link

    async def _plan(
        self,
        goal_constraints: list[Constraints],
        execute: bool,
        max_velocity_scaling_factor: float,
        max_acceleration_scaling_factor: float,
        num_planning_attempts: int = 5,
        allowed_planning_time: float = 5.0,
        start_state=None,
    ) -> MoveGroup.Result:
        """
        Build a MotionPlanRequest, send it to /move_action, and wait for the result.

        :param goal_constraints: a list of constraints for the last point planned,
            satisfying any one of them reaches the goal
        :param execute: if True, plan and execute; if False, plan only
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            franka's max capability
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            franka's max capability
        :param num_planning_attempts: number of times the planner attempts,
            the shortest solution is kept
        :param allowed_planning_time: timeout in seconds for each planning attempt
        :param start_state: RobotState msg to begin with, if None, then use current state
        :return: result of MoveGroup action, check error_code.val for success
        """
        request = MotionPlanRequest(
            group_name=self.group_name,
            start_state=start_state if start_state is not None else RobotStateMsg(is_diff=True),
            goal_constraints=goal_constraints,
            num_planning_attempts=num_planning_attempts,
            allowed_planning_time=allowed_planning_time,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
        )

        goal_action = MoveGroup.Goal(
            request=request,
            planning_options=PlanningOptions(plan_only=not execute),
        )
        handle = await self._move_client.send_goal_async(goal_action)

        if handle.accepted:
            result = (await handle.get_result_async()).result
        else:
            raise RuntimeError('MoveGroup Goal rejected')

        # planning may still fail even if result returned
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().warning(f'MoveGroup failed: error_code={result.error_code.val}')
        return result

    async def exec_plan(self, traj: RobotTrajectory) -> ExecuteTrajectory.Result:
        """
        Execute RobotTrajectory that has been planned.

        :param traj: RobotTrajectory computed by a planning function
        :return: result of ExecuteTrajectory action, check error_code.val for success
        """
        goal_action = ExecuteTrajectory.Goal(trajectory=traj)
        handle = await self._execute_client.send_goal_async(goal_action)
        result = (await handle.get_result_async()).result

        # execution may still fail, e.g. trajectory start is far from current state
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().warning(
                f'ExecuteTrajectory failed: error_code={result.error_code.val}'
            )
        return result

    async def plan_joint_goal(
        self,
        joint_goal: dict[str, float],
        execute: bool = False,
        start_state: RobotStateMsg | None = None,
        max_velocity_scaling_factor: float = 0.5,
        max_acceleration_scaling_factor: float = 0.5,
    ) -> MoveGroup.Result:
        """
        Plan to a joint goal, and execute it if requested.

        :param joint_goal: mapping from joint name to target position (rad),
            e.g. ``{'fer_joint1': 0.5, 'fer_joint4': -2.0}``. If not passing one of
            the joints, meaning no constraint on it, the planner will decide
        :param execute: if True, plan and execute; if False, plan only
        :param start_state: RobotState msg to begin with, if None, then use current state
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            franka's max capability
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            franka's max capability
        :return: result of MoveGroup action, check error_code.val for success
        """
        constraints = Constraints()
        for name, pos in joint_goal.items():
            constraints.joint_constraints.append(
                JointConstraint(
                    joint_name=name,
                    position=pos,
                    tolerance_above=1e-2,
                    tolerance_below=1e-2,
                    weight=1.0,
                )
            )
        return await self._plan(
            goal_constraints=[constraints],
            execute=execute,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
            start_state=start_state,
        )

    async def plan_pose_goal(
        self,
        position: Point | None = None,
        orientation: Quaternion | None = None,
        execute: bool = False,
        start_state: RobotStateMsg | None = None,
        max_velocity_scaling_factor: float = 0.5,
        max_acceleration_scaling_factor: float = 0.5,
    ) -> MoveGroup.Result:
        """
        Plan to an end-effector pose (position, orientation, or both), and execute if requested.

        :param position: target position of ee_link in base_frame, if None, then any position
        :param orientation: target orientation of ee_link in base_frame, if None,
            then any orientation
        :param execute: if True, plan and execute; if False, plan only
        :param start_state: RobotState msg to begin with, if None, then use current state
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            franka's max capability
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            franka's max capability
        :return: result of MoveGroup action, check error_code.val for success
        """
        constraints = Constraints()

        if position is not None:
            constraints.position_constraints = [
                PositionConstraint(
                    header=Header(frame_id=self.base_frame),
                    link_name=self.ee_link,
                    constraint_region=BoundingVolume(
                        primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[1e-2])],
                        primitive_poses=[Pose(position=position)],
                    ),
                    weight=1.0,
                )
            ]

        if orientation is not None:
            constraints.orientation_constraints = [
                OrientationConstraint(
                    header=Header(frame_id=self.base_frame),
                    link_name=self.ee_link,
                    orientation=orientation,
                    absolute_x_axis_tolerance=1e-3,
                    absolute_y_axis_tolerance=1e-3,
                    absolute_z_axis_tolerance=1e-3,
                    weight=1.0,
                )
            ]

        return await self._plan(
            goal_constraints=[constraints],
            execute=execute,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
            start_state=start_state,
        )

    async def plan_named_goal(
        self,
        name,
        start_state: RobotStateMsg | None = None,
        execute: bool = False,
        max_velocity_scaling_factor: float = 0.5,
        max_acceleration_scaling_factor: float = 0.5,
    ) -> MoveGroup.Result:
        pass

    async def plan_cartesian(
        self,
        start_state: RobotStateMsg | None = None,
        execute = False,
        waypoints = list(Pose),
        max_step = 0.01,
        jump_threshold = 0.1,
        revolute_jump_threshold = 0.1,
        avoid_collisions = True,
        path_constraints = None,

    ):
        # Include Header, group_name, link_name
        # Ensure funciton inputs can yield real path plan
        # Mandatory inputs: size > 0 waypoints, group_name, start_state
        # Also confirm service is availible
        if not waypoints:
            return # break and log an error in the call
        if not self.group_name:
            return # break and log an error in the call
        if not self.base_frame:
            return # confirm we have a valid base frame for header
        if start_state is None:
            # set it to current state before continuing, no error
            start_state = RobotStateMsg(is_diff=True)
        
        # Confirm service is availible (AI citation)
        while not self._cartesian_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('compute_cartesian_path not availible, waiting again...')

        # Build request
        request = GetCartesianPath.Request()

        # Using dot variable setting to avoid name collisions
        request.header = self.base_frame
        request.start_state = start_state
        request.link_name = self.ee_link
        request.waypoints = waypoints
        request.max_step = max_step
        request.jump_threshold = jump_threshold
        request.revolute_jump_threshold = revolute_jump_threshold
        request.avoid_collisions = avoid_collisions
        request.path_constraints = path_constraints

        # Call service with fully built request
        handle = (await self._cartesian_client.send_goal_async(request))
        response = (await handle.get_result_async()).result

        # Check result validity
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().warning(
                f'Cartesian Planning failed: error_code={response.error_code.val}'
            )
        # full path planning can still be unsuccessful without an error code (fraction < 1.0)
        elif response.fraction < 1.0:
            self.node.get_logger().info(
                f'Cartesian path stopped at {100 * response.fraction:.2f}% of path completion'
            )

        # Consider not allowing execution unless fraction 100%
        result_exec_plan = None
        if execute:
            result_exec_plan = await self.exec_plan(request.solution)

        return response, result_exec_plan
