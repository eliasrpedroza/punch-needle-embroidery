"""MotionPlanner: plans and executes motions through MoveIt's move_group."""

import xml.etree.ElementTree as ET

from action_msgs.msg import GoalStatus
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
from moveit_msgs.msg import RobotTrajectory
from moveit_msgs.srv import GetCartesianPath
import numpy as np
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from ur_msgs.action import FollowJointTrajectoryUntil


class MotionStopped(RuntimeError):
    """Raised when motion is requested after a stop has been latched."""


class MotionPlanner:
    """Wrap /move_action, /compute_cartesian_path and /execute_trajectory."""

    def __init__(
        self,
        node: Node,
        group_name='ur_manipulator',
        base_frame='base_link',
        ee_link='gripper_tcp',
        robot_state=None,
    ):
        """
        Create action and service clients with given UserNode for motion planning.

        :param node: ROS UserNode
        :param group_name: name of the planning group, e.g. 'ur_manipulator'
        :param base_frame: the base frame of the arm
        :param ee_link: the end-effector frame of the arm
        :param robot_state: current robot state used for planning
        """
        self.node = node
        self.robot_state = robot_state

        self._move_client = ActionClient(
            node, MoveGroup, 'move_action', callback_group=MutuallyExclusiveCallbackGroup()
        )

        self._execute_client = ActionClient(
            node,
            ExecuteTrajectory,
            'execute_trajectory',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        # Begin Citation [3c]
        self._contact_client = ActionClient(
            node,
            FollowJointTrajectoryUntil,
            '/trajectory_until_node/execute',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        # End Citation [3c]

        # Begin Citation [7c]
        self.stop_requested = False
        self.active_goal_handle = None

        self.stop_srv = node.create_service(
            Trigger, 'stop', self.stop_cb, callback_group=MutuallyExclusiveCallbackGroup()
        )
        # End Citation [7c]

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
        self.named_states_dict: dict[str, dict[str, dict[str, float]]] | None = None
        self.tool_offsets = {'gripper': [0.0, 0.0, 0.0]}  # Citation [2c]

    # Begin Citation [7c]
    async def stop_cb(self, request, response):
        """Request cancellation and prevent further motion."""
        self.stop_requested = True

        self.node.get_logger().warning('STOP REQUESTED')

        handle = self.active_goal_handle

        if handle is not None:
            cancel_response = await handle.cancel_goal_async()

            if cancel_response.goals_canceling:
                response.success = True
                response.message = 'Trajectory cancellation accepted'
            else:
                response.success = False
                response.message = 'Cancellation not accepted; motion inhibited'
        else:
            response.success = True
            response.message = 'Stop latched; no accepted goal to cancel'

        return response

    def check_stop(self):
        """Prevent further motion after stop is requested."""
        if self.stop_requested:
            raise MotionStopped('Motion stopped by user')

    async def run_action(self, client, goal):
        """Run an action while allowing cancellation."""
        self.check_stop()

        handle = await client.send_goal_async(goal)

        if not handle.accepted:
            self.check_stop()
            raise RuntimeError('Action goal rejected')

        self.active_goal_handle = handle

        try:
            # In case stop was requested before goal acceptance
            if self.stop_requested:
                await handle.cancel_goal_async()

            response = await handle.get_result_async()

            self.check_stop()

            return response

        finally:
            self.active_goal_handle = None

    # End citation [7c]

    # Begin Citation [2c]
    def tool_to_ee(self, position, orientation, tool):
        """Convert desired tool position to end-effector position."""
        if tool not in self.tool_offsets:
            raise ValueError(f'Unknown tool: {tool}')

        if tool == 'gripper':
            return position

        if orientation is None:
            raise ValueError('Tool offset requires an orientation')

        offset = np.array(self.tool_offsets[tool])

        R = Rotation.from_quat(
            [orientation.x, orientation.y, orientation.z, orientation.w]
        ).as_matrix()

        tool_pos = np.array([position.x, position.y, position.z])

        ee_pos = tool_pos - R @ offset

        return Point(x=float(ee_pos[0]), y=float(ee_pos[1]), z=float(ee_pos[2]))

    # End Citation [2c]

    async def _plan(
        self,
        goal_constraints: list[Constraints],
        execute: bool,
        max_velocity_scaling_factor: float,
        max_acceleration_scaling_factor: float,
        num_planning_attempts: int = 5,
        allowed_planning_time: float = 5.0,
    ) -> MoveGroup.Result:
        """
        Build a MotionPlanRequest, send it to /move_action, and wait for the result.

        :param goal_constraints: a list of constraints for the last point planned,
            satisfying any one of them reaches the goal
        :param execute: if True, plan and execute; if False, plan only
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            the robot's max capability
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            the robot's max capability
        :param num_planning_attempts: number of times the planner attempts,
            the shortest solution is kept
        :param allowed_planning_time: timeout in seconds for each planning attempt
        :return: result of MoveGroup action, check error_code.val for success
        """
        request = MotionPlanRequest(
            group_name=self.group_name,
            start_state=self.robot_state.planning_state(),
            goal_constraints=goal_constraints,
            num_planning_attempts=num_planning_attempts,
            allowed_planning_time=allowed_planning_time,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
        )

        goal_action = MoveGroup.Goal(
            request=request,
            planning_options=PlanningOptions(plan_only=True),
        )
        # handle = await self._move_client.send_goal_async(goal_action)

        # if handle.accepted:
        #     result = (await handle.get_result_async()).result
        # else:
        #     raise RuntimeError('MoveGroup Goal rejected')

        # Citation [7c]
        response = await self.run_action(self._move_client, goal_action)

        result = response.result

        # planning may still fail even if result returned
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            if execute:
                raise RuntimeError(f'Planning failed: code={result.error_code.val}')
            self.node.get_logger().warning(f'MoveGroup failed: error_code={result.error_code.val}')
        elif execute:
            await self.exec_plan(result.planned_trajectory)
        return result

    async def exec_plan(self, traj: RobotTrajectory) -> ExecuteTrajectory.Result:
        """
        Execute RobotTrajectory that has been planned.

        :param traj: RobotTrajectory computed by a planning function
        :return: result of ExecuteTrajectory action, check error_code.val for success
        """
        goal_action = ExecuteTrajectory.Goal(trajectory=traj)
        # handle = await self._execute_client.send_goal_async(goal_action)
        # result = (await handle.get_result_async()).result

        # Citation [7c]
        response = await self.run_action(self._execute_client, goal_action)

        if response.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError('Trajectory execution failed')

        result = response.result

        # execution may still fail, e.g. trajectory start is far from current state
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'Execution failed: code={result.error_code.val}')
        return result

    # Begin Citation [3c]
    async def exec_until_contact(
        self,
        traj: RobotTrajectory,
        until_type: int,
    ):
        """Execute trajectory until tool contact or trajectory completion."""
        if not self._contact_client.server_is_ready():
            raise RuntimeError('Trajectory until action server not ready')

        goal = FollowJointTrajectoryUntil.Goal()
        goal.trajectory = traj.joint_trajectory
        goal.until_type = until_type

        # handle = await self._contact_client.send_goal_async(goal)

        # if not handle.accepted:
        #     raise RuntimeError('Tool contact trajectory rejected')

        # response = await handle.get_result_async()

        # Citation [7c]
        response = await self.run_action(self._contact_client, goal)
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError('Tool contact trajectory failed')

        return response.result

    # End Citation [3c]

    async def plan_joint_goal(
        self,
        joint_goal: dict[str, float],
        execute: bool = False,
        tolerance: float = 1e-2,
        max_velocity_scaling_factor: float = 0.1,
        max_acceleration_scaling_factor: float = 0.1,
    ) -> MoveGroup.Result:
        """
        Plan to a joint goal, and execute it if requested.

        :param joint_goal: mapping from joint name to target position (rad),
            e.g. ``{'shoulder_pan_joint': 0.1, 'elbow_joint': 1.5}``. If not passing one of
            the joints, meaning no constraint on it, the planner will decide
        :param execute: if True, plan and execute; if False, plan only
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            the robot's max capability
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            the robot's max capability
        :return: result of MoveGroup action, check error_code.val for success
        """
        constraints = Constraints()
        for name, pos in joint_goal.items():
            constraints.joint_constraints.append(
                JointConstraint(
                    joint_name=name,
                    position=pos,
                    tolerance_above=tolerance,
                    tolerance_below=tolerance,
                    weight=1.0,
                )
            )
        return await self._plan(
            goal_constraints=[constraints],
            execute=execute,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
        )

    async def plan_pose_goal(
        self,
        position: Point | None = None,
        orientation: Quaternion | None = None,
        execute: bool = False,
        max_velocity_scaling_factor: float = 0.1,
        max_acceleration_scaling_factor: float = 0.1,
        tool: str = 'gripper',
    ) -> MoveGroup.Result:
        """
        Plan to an end-effector pose (position, orientation, or both), and execute if requested.

        :param position: target position of ee_link in base_frame, if None, then any position
        :param orientation: target orientation of ee_link in base_frame, if None,
            then any orientation
        :param execute: if True, plan and execute; if False, plan only
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            the robot's max capability
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            the robot's max capability
        :return: result of MoveGroup action, check error_code.val for success
        """
        constraints = Constraints()

        if position is not None:
            position = self.tool_to_ee(position, orientation, tool)  # Citation [2c]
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
        )

    async def load_named_states(self) -> dict[str, dict[str, dict[str, float]]]:
        """Parse the SRDF from get_parameters and return named states with joint angles."""
        if self.named_states_dict is not None:
            return self.named_states_dict

        # dict strucure is {group name, {group_state, {joint_name, joint_angle}}}
        named_states_dict: dict[str, dict[str, dict[str, float]]] = {}

        # Confirm service is availible (AI citation)
        if not self._param_client.service_is_ready():
            self.node.get_logger().warning('/move_group/get_parameters service is not ready')
            raise RuntimeError('/move_group/get_parameters service unavailible')

        request = GetParameters.Request(names=['robot_description_semantic'])
        response = await self._param_client.call_async(request)
        if response is None:
            raise RuntimeError('/move_group/get_parameters returned no response')

        value = response.values[0]
        if value.type != ParameterType.PARAMETER_STRING:
            raise RuntimeError(
                'robot_description_semantic parameter does not exist for move_group'
            )
        srdf_string = value.string_value

        # ai citation for using ET
        try:
            root = ET.fromstring(srdf_string)

            # find and parse group states
            for group_state in root.findall('group_state'):
                group_name = group_state.get('group')
                state_name = group_state.get('name')
                if group_name is None or state_name is None:
                    continue

                if group_name not in named_states_dict:
                    named_states_dict[group_name] = {}

                # create joint positions
                joint_positions: dict[str, float] = {}

                for joint in group_state.findall('joint'):
                    joint_name = joint.get('name')
                    joint_value = joint.get('value')
                    if joint_name is None or joint_value is None:
                        continue
                    joint_positions[joint_name] = float(joint_value)

                named_states_dict[group_name][state_name] = joint_positions

        except ET.ParseError as err:
            self.node.get_logger().warning(f'Failed to parse srdf xml: {err}')
            raise RuntimeError('SRDF xml unable to be parsed')

        self.named_states_dict = named_states_dict
        return named_states_dict

    async def plan_named_goal(
        self,
        name,
        execute: bool = False,
        max_velocity_scaling_factor: float = 0.1,
        max_acceleration_scaling_factor: float = 0.1,
    ) -> MoveGroup.Result:
        """
        Plan a path to a named state defined in SRDF file.

        :param name: name of goal position for movement.
        :param execute: if True, plan and execute; if False, plan only.
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            the robot's max capability.
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            the robot's max capability.
        :return: result of plan_joint_goal based on joint dictionary inputs.
        """
        full_dict = await self.load_named_states()
        states = full_dict.get(self.group_name, {})

        if name not in states:
            raise ValueError(f'Named configuration: {name} is unknown')

        result = await self.plan_joint_goal(
            joint_goal=states[name],
            execute=execute,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
        )

        return result

    async def plan_cartesian(
        self,
        waypoints: list[Pose],
        execute: bool = False,
        max_step: float = 0.01,
        jump_threshold: float = 5.0,
        revolute_jump_threshold=0.0,
        avoid_collisions=True,
        path_constraints: Constraints | None = None,
        orientation: Quaternion | None = None,
        min_fraction=1.0,
        max_velocity_scaling_factor: float = 0.1,
        max_acceleration_scaling_factor: float = 0.1,
        tool: str = 'gripper',
    ) -> tuple[GetCartesianPath.Response, ExecuteTrajectory.Result | None]:
        """
        Plan a cartesian coordinate path for end effector, and execute if requested.

        :param waypoints: Pose points on cartesian path visited in order.
        :param execute: if True, plan and execute; if False, plan only
        :param max_step: max cartesian distance to jump between IK solutions on path.
        :param jump_threshold: maximum joint space jump amount, 0.0 removes threshold.
        :param revolute_jump_threshold: maximum revolute joint jump in radians,
            0.0 removes threshold.
        :param avoid_collisions: if True, stop path at first collision.
        :param path_constraints: optional constraints to hold along path.
        :param orientation: optional quaternion orientation to be wrapped into path_constraints.
        :param min_fraction: optional, specifies the fraction of full path that defines success.
        :param max_velocity_scaling_factor: (0,1], ratio of max velocity to
            the robot's max capability.
        :param max_acceleration_scaling_factor: (0,1], ratio of max acceleration to
            the robot's max capability.
        :return: GetCartesianPath.Response, execution result or None if not executed
        """
        self.check_stop()
        # Include Header, group_name, link_name
        # Ensure funciton inputs can yield real path plan
        # Mandatory inputs: size > 0 waypoints, group_name, start_state
        # Also confirm service is availible
        if not waypoints:
            raise RuntimeError('No waypoints passed')  # break and log an error in the call
        if not self.group_name:
            raise RuntimeError('No group_name specified')  # break and log an error in the call
        if not self.base_frame:
            raise RuntimeError(
                'No base_frame specified'
            )  # confirm we have a valid base frame for header
        if orientation is not None:
            waypoints = [Pose(position=wp.position, orientation=orientation) for wp in waypoints]

        # Begin Citation [2c]
        # Convert tool waypoints to end-effector waypoints
        waypoints = [
            Pose(
                position=self.tool_to_ee(wp.position, wp.orientation, tool),
                orientation=wp.orientation,
            )
            for wp in waypoints
        ]
        # End Citation [2c]

        # Confirm service is availible (AI citation)
        if not self._cartesian_client.service_is_ready():
            self.node.get_logger().warning('compute_cartesian_path not ready')
            raise RuntimeError('compute_cartesian_path service unavailible')

        # Build request
        request = GetCartesianPath.Request()

        # Using dot variable setting to avoid name collisions
        request.header.frame_id = self.base_frame
        request.group_name = self.group_name
        request.start_state = self.robot_state.planning_state()
        request.link_name = self.ee_link
        request.waypoints = waypoints
        request.max_step = max_step
        request.jump_threshold = jump_threshold
        request.revolute_jump_threshold = revolute_jump_threshold
        request.avoid_collisions = avoid_collisions
        request.max_velocity_scaling_factor = max_velocity_scaling_factor
        request.max_acceleration_scaling_factor = max_acceleration_scaling_factor
        if path_constraints is not None:
            request.path_constraints = path_constraints

        # Call service with fully built request
        response = await self._cartesian_client.call_async(request)
        self.check_stop()
        if response is None:
            raise RuntimeError('/compute_cartesian_path returned no response')

        # Check result validity
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().warning(
                f'Cartesian Planning failed: error_code={response.error_code.val}'
            )
            if execute:
                raise RuntimeError(
                    f'Cartesian plan failed: code={response.error_code.val}, '
                    f'fraction={response.fraction}'
                )
            return response, None

        # full path planning can still be unsuccessful without an error code (fraction < 1.0)
        elif response.fraction < min_fraction:
            self.node.get_logger().warning(
                f'Cartesian path stopped at {100 * response.fraction:.2f}% of path completion'
            )
            if execute:
                raise RuntimeError(
                    f'Cartesian plan failed: code={response.error_code.val}, '
                    f'fraction={response.fraction}'
                )
            return response, None

        result_exec_plan = None
        if execute:
            result_exec_plan = await self.exec_plan(response.solution)

        return response, result_exec_plan

    # Begin Citation [3c]
    async def plan_until_contact(
        self,
        waypoints: list[Pose],
        orientation: Quaternion | None = None,
        max_velocity_scaling_factor: float = 0.01,
        max_acceleration_scaling_factor: float = 0.01,
        tool: str = 'gripper',
        execute: bool = False,
        until_type: int = FollowJointTrajectoryUntil.Goal.TOOL_CONTACT,
    ):
        """Plan a Cartesian trajectory and execute until contact."""
        # 1. Plan trajectory without executing
        plan, _ = await self.plan_cartesian(
            waypoints,
            orientation=orientation,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
            tool=tool,
            execute=False,
        )

        # 2. Verify planning succeeded
        if plan.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError('Contact trajectory planning failed')

        if plan.fraction < 1.0:
            raise RuntimeError('Incomplete contact trajectory')

        # 3. Execute using contact detection
        if execute:
            return await self.exec_until_contact(
                plan.solution,
                until_type,
            )

        return None

    # End Citation [3c]
