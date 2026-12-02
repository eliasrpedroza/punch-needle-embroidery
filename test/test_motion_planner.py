"""
ROS-integrated test for the motion planning library.

Runs against the UR7e + Robotiq 2F-85 stack with mock hardware, without RViz.
"""

import time
import unittest

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from geometry_msgs.msg import Quaternion
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_testing.actions import ReadyToTest
import launch_testing.markers
from launch_testing_ros.actions import EnableRmwIsolation
from motion_planning.motion_planning_interface import MotionPlanningInterface
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import JointState

# gripper pointing down, in base_link
DOWN = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)
# in front of the robot, above the desk
TARGET = Point(x=0.2, y=0.4, z=0.3)


# Mark the launch description generation as a launch test
# keep_alive keeps the launch running until the tests finish, even if every launched process exits
@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    """Launch the mock UR7e driver and MoveIt, as demo.launch.py does but without RViz."""
    return LaunchDescription(
        [
            EnableRmwIsolation(),  # Isolate tests from regular ROS nodes
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [FindPackageShare('ur7e_robotiq_bringup'), 'launch', 'start_robot.launch.py']
                ),
                launch_arguments={
                    'use_mock_hardware': 'true',
                    'launch_rviz': 'false',
                    'wrist_camera': 'true',
                }.items(),
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [FindPackageShare('ur7e_robotiq_moveit_config'), 'launch', 'moveit.launch.py']
                ),
                launch_arguments={'launch_rviz': 'false', 'wrist_camera': 'true'}.items(),
            ),
            ReadyToTest(),  # Enable the tests to begin
        ]
    )


class TestMotionPlanner(unittest.TestCase):
    """Test planning and execution through MotionPlanningInterface."""

    @classmethod
    def setUpClass(cls):
        """Run one time, when the testcase is loaded."""
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        """Run one time, when testcase is unloaded."""
        rclpy.shutdown()

    def setUp(self):
        """Run before every test."""
        # so before every test, we create a new node with the interface on it
        # self.node = rclpy.create_node('test_motion_planner_node')
        # self.mpi = MotionPlanningInterface(self.node)
        self.node = rclpy.create_node('test_motion_planner_node')

        # Declare scene parameters for the test (as in config/scene_setting.yaml)
        self.node.declare_parameters(
            namespace='',
            parameters=[
                ('obstacle.position', [0.0, 0.40, 0.099]),
                ('obstacle.size', [0.1, 0.1, 0.2]),
                ('object.position', [-0.20, 0.40, 0.0245]),
                ('object.size', [0.0502, 0.0502, 0.0509]),
                ('table.position', [0.0, 0.11, -0.016]),
                ('table.size', [0.662, 0.97, 0.03]),
            ],
        )

        self.mpi = MotionPlanningInterface(self.node)
        self.mpi.planner.robot_state = self.mpi.robot_state
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        # BEGIN_CITATION [1]
        # move_group needs time to start, wait until it can take goals
        move_client = ActionClient(self.node, MoveGroup, 'move_action')
        assert move_client.wait_for_server(timeout_sec=60.0), 'move_action not available'

        # the arm controller is spawned after move_group, executing before it is up fails
        arm_client = ActionClient(
            self.node, FollowJointTrajectory, 'joint_trajectory_controller/follow_joint_trajectory'
        )
        assert arm_client.wait_for_server(timeout_sec=60.0), 'arm controller not available'

        # until the controllers are up, joint_state_publisher sends placeholder joints, which
        # is a self-colliding pose, so wait for move_group to see the controller's joint states
        self.controller_js = None
        self.node.create_subscription(
            JointState, 'joint_states', self.controller_js_cb, 10
        )
        self.scene_client = self.node.create_client(GetPlanningScene, 'get_planning_scene')
        assert self.scene_client.wait_for_service(timeout_sec=10.0), 'no get_planning_scene'
        assert self.wait_for(self.move_group_ready, 30.0), 'move_group has no real robot state'
        # END_CITATION

    def tearDown(self):
        """Run after every test."""
        # so after every test we destroy the node
        self.executor.remove_node(self.node)
        self.node.destroy_node()

    # BEGIN_CITATION [1]
    def controller_js_cb(self, msg):
        """Store the joint states published by the controller."""
        self.controller_js = msg

    def wait_for(self, condition, timeout):
        """Spin until condition() is true or the timeout passes."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.executor.spin_once(timeout_sec=0.05)
            if condition():
                return True
        return False

    def move_group_ready(self):
        """Return True once move_group's robot state matches the controller's joint states."""
        if self.controller_js is None:
            return False
        future = self.scene_client.call_async(
            GetPlanningScene.Request(
                components=PlanningSceneComponents(components=PlanningSceneComponents.ROBOT_STATE)
            )
        )
        self.executor.spin_until_future_complete(future, timeout_sec=2.0)
        if not future.done() or future.result() is None:
            return False
        mg = future.result().scene.robot_state.joint_state
        js = self.controller_js
        joint = 'elbow_joint'
        if joint not in mg.name or joint not in js.name:
            return False
        mg_q = mg.position[list(mg.name).index(joint)]
        js_q = js.position[list(js.name).index(joint)]
        return abs(mg_q - js_q) < 1e-3

    def run_async(self, coro, timeout):
        """Run a library coroutine on the executor and return its result."""
        task = self.executor.create_task(coro)
        self.executor.spin_until_future_complete(task, timeout_sec=timeout)
        assert task.done(), 'task did not finish in time'
        return task.result()

    def test_pose_reached(self):
        """Plan and execute to a pose, then check the end-effector is at that pose."""
        target = TARGET
        result = self.run_async(self.mpi.planner.plan_pose_goal(target, DOWN, execute=True), 60.0)
        assert result.error_code.val == MoveItErrorCodes.SUCCESS, (
            f'planning failed: error_code={result.error_code.val}'
        )

        # let tf catch up with the final robot state
        self.wait_for(lambda: False, 1.0)
        pose = self.mpi.robot_state.get_ee_pose()
        assert pose is not None, 'could not read end-effector pose'

        p = pose.position
        assert abs(p.x - target.x) < 0.01, f'x={p.x:.3f}, expected {target.x}'
        assert abs(p.y - target.y) < 0.01, f'y={p.y:.3f}, expected {target.y}'
        assert abs(p.z - target.z) < 0.01, f'z={p.z:.3f}, expected {target.z}'

        # q and -q are the same orientation, so compare |q . target|
        q = pose.orientation
        dot = abs(q.x * DOWN.x + q.y * DOWN.y + q.z * DOWN.z + q.w * DOWN.w)
        assert dot > 0.999, f'orientation {q} does not match {DOWN}'

    # END_CITATION

    # Begin Citation [6]
    def test_plan_into_obstacle_fails(self):
        """Add a box to the scene and verify that planning into it fails."""
        target = TARGET

        obstacle_pose = Pose()
        obstacle_pose.position = target
        obstacle_pose.orientation.w = 1.0

        # Add obstacle
        try:
            added = self.run_async(
                self.mpi.scene.add_box('object1', obstacle_pose, [0.2, 0.2, 0.2]),
                10.0,
            )
            assert added, 'Failed to add obstacle'

            # Try planning into obstacle
            result = self.run_async(
                self.mpi.planner.plan_pose_goal(target, DOWN, execute=False),
                60.0,
            )

            assert result.error_code.val != MoveItErrorCodes.SUCCESS, (
                'Planning unexpectedly succeeded through obstacle'
            )

        finally:
            # Remove obstacle, even if the test fails
            removed = self.run_async(
                self.mpi.scene.remove_box('object1'),
                10.0,
            )
            assert removed, 'Failed to remove obstacle'

    # End Citation [6]
