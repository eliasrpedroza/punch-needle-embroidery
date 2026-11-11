# [3] Code influenced by moveit2_tutorials repo
# [4] ChatGPT reviewed this code

"""PlanningScene: adds and removes collision objects in MoveIt."""

from geometry_msgs.msg import Pose
from moveit_msgs.msg import AllowedCollisionEntry
from moveit_msgs.msg import AttachedCollisionObject
from moveit_msgs.msg import CollisionObject
from moveit_msgs.msg import PlanningScene as PlanningSceneMsg
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene
from moveit_msgs.srv import GetPlanningScene
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from shape_msgs.msg import SolidPrimitive


class PlanningScene:
    """Manage collision objects and attached objects."""

    def __init__(self, node, base_frame='fer_link0', ee_frame='fer_hand_tcp'):

        # Variables --------------------------------------------

        self.node = node
        self.base_frame = base_frame
        self.ee_frame = ee_frame

        # Obstacle
        self.node.declare_parameter('obstacle.position', [0.36, 0.0, 0.20])
        self.node.declare_parameter('obstacle.size', [0.2, 0.2, 0.3])
        self.obstacle_pos = self.node.get_parameter('obstacle.position').value
        self.obstacle_size = self.node.get_parameter('obstacle.size').value

        # Object
        self.node.declare_parameter('object.position', [0.37, 0.28, 0.07])
        self.node.declare_parameter('object.size', [0.04, 0.04, 0.04])
        self.object_pos = self.node.get_parameter('object.position').value
        self.object_size = self.node.get_parameter('object.size').value

        # Table
        self.node.declare_parameter('table.position', [0.0, 0.0, 0.0])
        self.node.declare_parameter('table.size', [0.1, 0.6, 0.1])
        self.table_pos = self.node.get_parameter('table.position').value
        self.table_size = self.node.get_parameter('table.size').value

        # Clients ---------------------------------------------
        self.scene_client = self.node.create_client(
            ApplyPlanningScene,
            '/apply_planning_scene',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        self.get_scene_client = self.node.create_client(
            GetPlanningScene,
            '/get_planning_scene',
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def position_to_pose(self, position: list[float]) -> Pose:
        """
        Convert a 3D position into a Pose with no rotation.

        Args:
            position (list[float]): Position [x, y, z] in meters.

        Returns:
            Pose: Pose derived from given position.

        """
        pose = Pose()
        pose.position.x = position[0]
        pose.position.y = position[1]
        pose.position.z = position[2]
        pose.orientation.w = 1.0

        return pose

    async def send_scene_request(self, scene):
        """
        Send scene request to MoveIt.

        Args:
            scene (PlanningScene): desired new scene

        """
        scene_request = ApplyPlanningScene.Request(scene=scene)
        response = await self.scene_client.call_async(scene_request)

        return response.success

    async def add_box(self, box_id: str, pose: Pose, size: list[float]) -> bool:
        """
        Add a box collision object to the planning scene.

        Args:
            box_id (str): ID for the collision object.
            pose (Pose): Pose of the box relative to the base frame.
            size (list[float]): Box dimensions [x, y, z] in meters.

        Returns:
            bool: True if MoveIt successfully applies the update.

        """
        # Begin citation [3]
        collision_object = CollisionObject()
        collision_object.header.frame_id = self.base_frame
        collision_object.id = box_id

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = list(size)

        collision_object.primitives.append(box)
        collision_object.primitive_poses.append(pose)
        collision_object.operation = CollisionObject.ADD

        scene = PlanningSceneMsg()
        scene.is_diff = True
        scene.world.collision_objects.append(collision_object)
        # End citation [3]

        return await self.send_scene_request(scene)

    async def remove_box(self, box_id: str) -> bool:
        """
        Remove a box collision object from the planning scene.

        Args:
            box_id (str): ID for the collision object.

        Returns:
            bool: True if MoveIt successfully applies the update.

        """
        collision_object = CollisionObject()
        collision_object.header.frame_id = self.base_frame
        collision_object.id = box_id
        collision_object.operation = CollisionObject.REMOVE

        scene = PlanningSceneMsg()
        scene.is_diff = True
        scene.world.collision_objects.append(collision_object)

        return await self.send_scene_request(scene)

    async def attach_collision_object(self, obj_id: str):
        """
        Attach collision object to the end effector.

        Args:
            obj_id (str): ID for the collision object.

        Returns:
            bool: True if MoveIt successfully applies the update.

        """
        collision_object = AttachedCollisionObject(
            object=CollisionObject(id=obj_id, operation=CollisionObject.ADD)
        )

        collision_object.link_name = self.ee_frame
        collision_object.touch_links = ['fer_hand', 'fer_leftfinger', 'fer_rightfinger']

        scene = PlanningSceneMsg()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(collision_object)

        return await self.send_scene_request(scene)

    async def detach_object(self, obj_id: str):
        """
        Detach collision object to the end effector.

        Args:
            obj_id (str): ID for the collision object.

        Returns:
            bool: True if MoveIt successfully applies the update.

        """
        collision_object = AttachedCollisionObject(
            object=CollisionObject(id=obj_id, operation=CollisionObject.REMOVE)
        )

        collision_object.link_name = self.ee_frame

        scene = PlanningSceneMsg()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(collision_object)

        return await self.send_scene_request(scene)

    # BEGIN_CITATION [9]
    async def allow_finger_contact(self, allowed=True):
        """Allow grasp contact only between the target object and finger links."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        current = await self.get_scene_client.call_async(request)
        matrix = current.scene.allowed_collision_matrix
        for name in ['object', 'fer_leftfinger', 'fer_rightfinger']:
            if name not in matrix.entry_names:
                matrix.entry_names.append(name)
                for row in matrix.entry_values:
                    row.enabled.append(False)
                matrix.entry_values.append(
                    AllowedCollisionEntry(enabled=[False] * len(matrix.entry_names))
                )
        obj = matrix.entry_names.index('object')
        for name in ['fer_leftfinger', 'fer_rightfinger']:
            finger = matrix.entry_names.index(name)
            matrix.entry_values[obj].enabled[finger] = allowed
            matrix.entry_values[finger].enabled[obj] = allowed
        scene = PlanningSceneMsg(is_diff=True, allowed_collision_matrix=matrix)
        return await self.send_scene_request(scene)

    # END_CITATION

    async def load_scene(self):
        """Load initial scene to MoveIt."""
        object_box = await self.add_box(
            'object', self.position_to_pose(self.object_pos), self.object_size
        )
        obstacle = await self.add_box(
            'obstacle', self.position_to_pose(self.obstacle_pos), self.obstacle_size
        )
        table = await self.add_box('table', self.position_to_pose(self.table_pos), self.table_size)

        return object_box and obstacle and table
