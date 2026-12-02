"""Gripper: drive a parallel gripper through its ParallelGripperCommand action."""

from control_msgs.action import ParallelGripperCommand
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from sensor_msgs.msg import JointState


class Gripper:
    """Open, close, and grasp with a force limit (Robotiq 2F-85 defaults)."""

    def __init__(
        self,
        node: Node,
        action_name='/robotiq_gripper_controller/gripper_cmd',
        joint='robotiq_85_left_knuckle_joint',
        open_position=0.0,
        closed_position=0.79,
    ):
        """
        Create the action client.

        :param node: the user's rclpy Node
        :param action_name: ParallelGripperCommand action of the gripper controller
        :param joint: the gripper's actuated joint
        :param open_position: joint position when fully open
        :param closed_position: joint position when fully closed
        """
        self.node = node
        self.joint = joint
        self.open_position = open_position
        self.closed_position = closed_position
        self._client = ActionClient(
            node,
            ParallelGripperCommand,
            action_name,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    async def move(
        self, position: float, effort: float | None = None, velocity: float | None = None
    ) -> ParallelGripperCommand.Result:
        """
        Move the fingers to a position, stopping early if they meet an object.

        :param position: target joint position
        :param effort: grip force limit in N (2F-85: about 20-235), None = controller default 50 N
        :param velocity: finger speed in m/s (2F-85: about 0.02-0.15), None = controller default
        :return: result, check stalled (object grasped) and reached_goal
        """
        command = JointState(name=[self.joint], position=[float(position)])
        if effort is not None:
            command.effort = [float(effort)]
        if velocity is not None:
            command.velocity = [float(velocity)]

        handle = await self._client.send_goal_async(ParallelGripperCommand.Goal(command=command))
        if handle is None or not handle.accepted:
            raise RuntimeError('Gripper goal rejected')
        response = await handle.get_result_async()
        if response is None:
            raise RuntimeError('Gripper returned no result')
        return response.result

    async def release(self, effort=None, velocity=None) -> ParallelGripperCommand.Result:
        """Open fully."""
        return await self.move(self.open_position, effort, velocity)

    async def grasp(
        self, effort=20.0, velocity=None, strict: bool = False
    ) -> ParallelGripperCommand.Result:
        """
        Close until the fingers meet an object, then hold it with the force limit.

        :param effort: grip force limit in N
        :param velocity: finger speed in m/s, None = controller default
        :param strict: if True, raise when no object was grasped; if False, only warn
        :return: result, check stalled (object grasped) and reached_goal
        """
        result = await self.move(self.closed_position, effort, velocity)
        if not result.stalled:
            message = 'No object felt between the fingers'
            if strict:
                raise RuntimeError(message)
            self.node.get_logger().warning(message)
        return result
