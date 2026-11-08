"""RobotState: wraps MoveIt IK/FK services and current joint state."""
from rclpy.node import Node
from moveit_msgs.msg import RobotState as RobotStateMsg # not THE RobotState
from moveit_msgs.srv import GetPositionFK, GetPositionIK
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

class RobotState:
    """Query current joint state and compute IK and FK."""

    def __init__(self, 
                 node: Node,
                 group_name='fer_manipulator',
                 base_frame='fer_link0',
                 ee_link='fer_hand_tcp'):
        
        self.node = node
        self.group_name = group_name
        self.base_frame = base_frame
        self.ee_link = ee_link

        # sub to /joint_states and /tf
        self.node.create_subscription(JointState, '/joint_states', self._jointstate_cb, 10)
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node)

        # ik fk service client
        self._ik_client = self.node.create_client(
            GetPositionIK, 
            'compute_ik',
            callback_group=MutuallyExclusiveCallbackGroup()
        )
        self._fk_client = self.node.create_client(
            GetPositionFK,
            'compute_fk',
            callback_group=MutuallyExclusiveCallbackGroup()
        )
        
    def get_joint_state(self) -> JointState:
        """
        Get joint state, if None, returns None
        """
        return self._joint_state

    def get_ee_pose(self) -> Pose:
        pass

    async def compute_ik(self, pose: Pose | None = None) -> RobotStateMsg:
        pass

    async def compute_fk(self, joint: JointState | None = None) -> Pose:
        pass

    def _jointstate_cb(self, msg: JointState):
        """"""
        self._joint_state = msg