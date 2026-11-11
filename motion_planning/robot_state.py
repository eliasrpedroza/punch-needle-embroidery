"""
RobotState: wraps MoveIt IK/FK services and current joint state.

SUBSCRIBERS:
  + _joint_states (sensor_msgs/msg/JointState) - Joint states of robot.

CLIENTS:
  + compute_ik (moveit_msgs/srv/GetPositionIK) - Compute IK of robot.
  + comput_fk (moveit_msgs/srv/GetPositionFK) - Compute FK of robot.

"""

from geometry_msgs.msg import Pose
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.msg import RobotState as RobotStateMsg  # not THE RobotState
from moveit_msgs.srv import GetPositionFK
from moveit_msgs.srv import GetPositionIK
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer
from tf2_ros import TransformException
from tf2_ros import TransformListener


class RobotState:
    """Query current joint state and compute IK and FK."""

    def __init__(
        self,
        node: Node,
        group_name='fer_manipulator',
        base_frame='fer_link0',
        ee_link='fer_hand_tcp',
    ):

        # Variables -----------------------------------------------------------
        self.node = node
        self.group_name = group_name
        self.base_frame = base_frame
        self.ee_link = ee_link
        self._joint_state = None

        # Subscribers ----------------------------------------------------------
        self._joint_states_sub = self.node.create_subscription(
            JointState,
            'joint_states',
            self._jointstate_cb,
            10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        # TFs -------------------------------------------------------------------
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node)

        # Clients ---------------------------------------------------------------

        self._ik_client = self.node.create_client(
            GetPositionIK, 'compute_ik', callback_group=MutuallyExclusiveCallbackGroup()
        )
        self._fk_client = self.node.create_client(
            GetPositionFK, 'compute_fk', callback_group=MutuallyExclusiveCallbackGroup()
        )

    # Methods/Callbacks -------------------------------------------------------------

    def get_joint_state(self) -> JointState | None:
        """Get joint state, if None, returns None."""
        return self._joint_state

    def planning_state(self) -> RobotStateMsg:
        """Correct small negative readings from the closed gripper for planning."""
        if self._joint_state is None:
            raise RuntimeError('Current joint state is unavailable')
        fingers = ['fer_finger_joint1', 'fer_finger_joint2']
        positions = dict(zip(self._joint_state.name, self._joint_state.position))
        return RobotStateMsg(
            is_diff=True,
            joint_state=JointState(
                name=fingers, position=[min(max(positions[name], 0.0), 0.04) for name in fingers]
            ),
        )

    def get_ee_pose(self) -> Pose | None:
        """Get end effector pose from TF listener, if TransformException, returns None."""
        ee_pose = Pose()

        try:
            ee_frame = self._tf_buffer.lookup_transform(self.base_frame, self.ee_link, Time())

            ee_pose.position.x = ee_frame.transform.translation.x
            ee_pose.position.y = ee_frame.transform.translation.y
            ee_pose.position.z = ee_frame.transform.translation.z
            ee_pose.orientation = ee_frame.transform.rotation

        except TransformException as e:
            self.node.get_logger().warning(f'TF lookup failed: {e}')
            ee_pose = None

        return ee_pose

    async def compute_ik(self, pose: Pose | None = None) -> RobotStateMsg | None:
        """Compute inverse kinematics from end effector pose."""
        if pose is None:
            pose = self.get_ee_pose()

        if pose is None:
            return None

        ik_request = GetPositionIK.Request()

        # Begin Citation [2]
        ik_request.ik_request.group_name = self.group_name
        ik_request.ik_request.ik_link_name = self.ee_link
        ik_request.ik_request.pose_stamped.header.frame_id = self.base_frame
        ik_request.ik_request.pose_stamped.pose = pose

        if self._joint_state is None:
            return None

        ik_request.ik_request.robot_state.joint_state = self._joint_state

        response = await self._ik_client.call_async(ik_request)

        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None

        return response.solution

        # End Citation [2]

    async def compute_fk(self, joint: JointState | None = None) -> Pose | None:
        """Compute forward kinematics of robot from joint states."""
        if joint is None:
            joint = self.get_joint_state()

        if joint is None:
            return None

        fk_request = GetPositionFK.Request()

        fk_request.header.frame_id = self.base_frame
        fk_request.header.stamp = self.node.get_clock().now().to_msg()
        fk_request.fk_link_names = [self.ee_link]
        fk_request.robot_state.joint_state = joint

        response = await self._fk_client.call_async(fk_request)

        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None

        return response.pose_stamped[0].pose

    def _jointstate_cb(self, msg: JointState):
        """Retrieve joint states."""
        self._joint_state = msg
