"""MotionPlanner: plans and executes motions through MoveIt's move_group."""
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rcl_interfaces.srv import GetParameters
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, OrientationConstraint, PositionConstraint, RobotState, RobotTrajectory, MotionPlanRequest, PlanningOptions, MoveItErrorCodes, BoundingVolume
from moveit_msgs.msg import RobotState as RobotStateMsg # not THE RobotState
from moveit_msgs.srv import GetCartesianPath
from geometry_msgs.msg import Point, Pose, Quaternion
from std_msgs.msg import Header
from shape_msgs.msg import SolidPrimitive
class MotionPlanner:
    """Wrap /move_action, /compute_cartesian_path and /execute_trajectory."""

    def __init__(self, node: Node, group_name='fer_manipulator', base_frame='fer_link0'):
        """Create action and service clients with given UserNode for motion planning

           :param node: ROS UserNode
           :param group_name: 
           :param base_frame:
        """
        self.node = node

        self._move_client = ActionClient(
            node, MoveGroup, 'move_action', callback_group=MutuallyExclusiveCallbackGroup()
        )

        self._execute_client = ActionClient(
            node, ExecuteTrajectory, 'execute_trajectory', callback_group=MutuallyExclusiveCallbackGroup()
        )

        self._cartesian_client = node.create_client(
            GetCartesianPath, 'compute_cartesian_path', callback_group=MutuallyExclusiveCallbackGroup()
        )

        self._param_client = node.create_client(
            GetParameters, '/move_group/get_parameters', callback_group=MutuallyExclusiveCallbackGroup()
        )

        self.group_name = group_name
        self.base_frame = base_frame

    async def _plan(self,
              goal_constraints: list[Constraints],
              execute: bool,
              max_velocity_scaling_factor: float,
              max_acceleration_scaling_factor: float,
              num_planning_attempts: int =5,
              allowed_planning_time: float = 5.0,
              start_state=None
              ) -> MoveGroup.Result:
        """
        Build MotionPlanRequest with most default fields.

        :param start_state: joint state to begin with, if None, then use current joint state
        :return: MotionPlanRequest with filled default values
        """
        request = MotionPlanRequest(
            group_name=self.group_name,
            start_state= start_state if start_state is not None else RobotStateMsg(is_diff=True),
            goal_constraints=goal_constraints,
            num_planning_attempts=num_planning_attempts,
            allowed_planning_time=allowed_planning_time,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
        )

        goal_action = MoveGroup.Goal(request=request,
                                     planning_options=PlanningOptions(plan_only=not execute),
                                     )
        handle = await self._move_client.send_goal_async(goal_action)

        if handle.accepted:
            result = (await handle.get_result_async()).result
        else:
            raise RuntimeError('MoveGroup Goal rejected')

        # planning may still fail even if result returned
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().warn(
                f'MoveGroup failed: error_code={result.error_code.val}')
        return result


    async def exec_plan(self, traj: RobotTrajectory) -> ExecuteTrajectory.Result:
        """
        Execute RobotTrajectory that has been planned.
        
        :param traj: RobotTrajectory computed by a planning function
        :return Result of execution
        """
        pass

    async def plan_joint_goal(self, 
                              joint_goal: dict[str, float], 
                              start_state: RobotStateMsg | None = None, 
                              execute: bool =False,
                              max_velocity_scaling_factor: float = 0.5,
                              max_acceleration_scaling_factor: float = 0.5
                              ) -> MoveGroup.Result:
        """
        :param joint_goal: Mapping from joint name to target position (rad),
        if not passing one of the joint, meaning no constraint on it, the simulator will decide,
            e.g. ``{'fer_joint1': 0.5, 'fer_joint4': -2.0}``.
        """

        constraints = Constraints()
        for name, pos in joint_goal.items():
            constraints.joint_constraints.append(
                JointConstraint(
                    joint_name=name,
                    position=pos,
                    tolerance_above=1e-2,
                    tolerance_below=1e-2,
                    weight=1.0
                )
            )
        return await self._plan(
            goal_constraints=[constraints],
            execute=execute,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
            start_state=start_state,
        )

    async def plan_pose_goal(self,
                             position: Point | None = None,
                             orientation: Quaternion | None = None,
                             execute: bool = False,
                             start_state: RobotStateMsg | None = None,
                             max_velocity_scaling_factor: float = 0.2,
                             max_acceleration_scaling_factor: float = 0.2,
                             ) -> MoveGroup.Result:
        """
        """
        constraints = Constraints()

        if position is not None:
            constraints.position_constraints = [PositionConstraint(
                header=Header(frame_id=self.base_frame),
                link_name='fer_hand_tcp',
                constraint_region=BoundingVolume(
                    primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[1e-3])],
                    primitive_poses=[Pose(position=position)]
                ),
                weight=1.0

            )]

        if orientation is not None:
            constraints.orientation_constraints = [OrientationConstraint(
                header=Header(frame_id=self.base_frame),
                link_name='fer_hand_tcp',
                orientation=orientation,
                absolute_x_axis_tolerance=1e-3,
                absolute_y_axis_tolerance=1e-3,
                absolute_z_axis_tolerance=1e-3,
                weight=1.0
            )]
        
        
        return await self._plan(
            goal_constraints=[constraints],
            execute=execute,
            max_velocity_scaling_factor=max_velocity_scaling_factor,
            max_acceleration_scaling_factor=max_acceleration_scaling_factor,
            start_state=start_state,
        )

    async def plan_named_goal(self, 
                              name,
                              start_state: RobotStateMsg | None = None, 
                              execute: bool =False,
                              max_velocity_scaling_factor: float = 0.5,
                              max_acceleration_scaling_factor: float = 0.5
                              ) -> MoveGroup.Result:
        """Fetch SRDF parameters and call plan_joint_goal"""
        # response = await self._param_client.call_async(
        #     GetParameters.Request(names=['robot_description_semantic'])
        # )
        # srdf = response.values[0].string_value

        # return await self.plan_joint_goal(
        #     joint_goal=joint_goal,
        #     execute=execute,
        #     start_state=start_state,
        #     max_velocity_scaling_factor=max_velocity_scaling_factor,
        #     max_acceleration_scaling_factor=max_acceleration_scaling_factor
        # )
        pass

    async def plan_cartesian(self):
        pass