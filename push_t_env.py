import numpy as np
from shapely.geometry import Polygon

from robosuite.environments.manipulation.lift import Lift
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom


OUTLINE = np.array([
    [-0.06, -0.06], [-0.025, -0.06], [-0.025, -0.0175],
    [0.06, -0.0175], [0.06, 0.0175], [-0.025, 0.0175],
    [-0.025, 0.06], [-0.06, 0.06],
])


def rotation_2d(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


class PandaPushT(Lift):
    def __init__(self, *args, overlap_threshold=0.85, yaw_range=0.30, initial_yaw_error=0.15,
                 independent_poses=False, **kwargs):
        self.overlap_threshold = overlap_threshold
        self.yaw_range = yaw_range
        self.initial_yaw_error = initial_yaw_error
        self.independent_poses = independent_poses
        self.target_xy = np.zeros(2)
        self.target_yaw = 0.0
        super().__init__(*args, **kwargs)

    def _load_model(self):
        ManipulationEnv._load_model(self)
        offset = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(offset)
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        self.cube = CompositeObject(
            name="tee", total_size=[0.06, 0.06, 0.015],
            geom_types=["box", "box"],
            geom_sizes=[[0.0175, 0.06, 0.015], [0.0425, 0.0175, 0.015]],
            geom_locations=[[-0.0425, 0, 0], [0.0175, 0, 0]],
            geom_names=["crossbar", "stem"], rgba=[0.9, 0.12, 0.12, 1],
            geom_frictions=[[0.35, 0.005, 0.0001]] * 2,
            density=400, locations_relative_to_center=True,
        )
        target = new_body(name="push_t_target", pos=[0, 0, 0.8005])
        for name, position, size in [
            ("crossbar", [-0.0425, 0, 0], [0.0175, 0.06, 0.0004]),
            ("stem", [0.0175, 0, 0], [0.0425, 0.0175, 0.0004]),
        ]:
            target.append(new_geom(name=f"target_{name}", type="box", pos=position, size=size,
                                   rgba=[0.1, 0.8, 0.2, 0.65], contype="0", conaffinity="0", group="1"))
        arena.worldbody.append(target)
        self.model = ManipulationTask(mujoco_arena=arena,
                                      mujoco_robots=[robot.robot_model for robot in self.robots],
                                      mujoco_objects=self.cube)

    def _setup_references(self):
        super()._setup_references()
        self.target_body_id = self.sim.model.body_name2id("push_t_target")

    def _sample_task_pose(self):
        if self.independent_poses:
            # Sample both poses independently inside the central working area.
            # Reject trials that are already too close to the goal.
            for _ in range(500):
                initial_xy, target_xy = self.rng.uniform([-0.16, -0.13], [0.10, 0.13], (2, 2))
                initial_yaw, target_yaw = self.rng.uniform(-np.pi, np.pi, 2)
                obj = Polygon(OUTLINE @ rotation_2d(initial_yaw).T + initial_xy)
                goal = Polygon(OUTLINE @ rotation_2d(target_yaw).T + target_xy)
                if obj.intersection(goal).area < 0.1 * obj.union(goal).area:
                    return initial_xy, initial_yaw, target_xy, target_yaw
            raise RuntimeError("Could not sample a separated Push-T pose pair")

        initial_xy = self.rng.uniform([-0.13, -0.055], [-0.08, 0.055])
        target_yaw = self.rng.uniform(-self.yaw_range, self.yaw_range)
        distance = self.rng.uniform(0.11, 0.16)
        lateral = self.rng.uniform(-0.008, 0.008)
        target_xy = initial_xy + rotation_2d(target_yaw) @ np.array([distance, lateral])
        initial_yaw = target_yaw + self.rng.uniform(-self.initial_yaw_error, self.initial_yaw_error)
        return initial_xy, initial_yaw, target_xy, target_yaw

    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if not self.deterministic_reset:
            initial_xy, initial_yaw, self.target_xy, self.target_yaw = self._sample_task_pose()
            quaternion = [np.cos(self.target_yaw / 2), 0, 0, np.sin(self.target_yaw / 2)]
            initial_quaternion = [np.cos(initial_yaw / 2), 0, 0, np.sin(initial_yaw / 2)]
            self.sim.data.set_joint_qpos(self.cube.joints[0], np.r_[initial_xy, 0.815, initial_quaternion])
            self.sim.model.body_pos[self.target_body_id] = np.r_[self.target_xy, 0.8005]
            self.sim.model.body_quat[self.target_body_id] = quaternion

    def task_metrics(self):
        position = self.sim.data.body_xpos[self.cube_body_id]
        rotation = self.sim.data.body_xmat[self.cube_body_id].reshape(3, 3)
        target_position = self.sim.data.body_xpos[self.target_body_id]
        target_rotation = self.sim.data.body_xmat[self.target_body_id].reshape(3, 3)
        object_polygon = Polygon(OUTLINE @ rotation[:2, :2].T + position[:2])
        target_polygon = Polygon(OUTLINE @ target_rotation[:2, :2].T + target_position[:2])
        intersection = object_polygon.intersection(target_polygon).area
        union = object_polygon.union(target_polygon).area
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        target_yaw = np.arctan2(target_rotation[1, 0], target_rotation[0, 0])
        yaw_error = abs(np.arctan2(np.sin(yaw - target_yaw), np.cos(yaw - target_yaw)))
        return dict(iou=float(intersection / union), coverage=float(intersection / target_polygon.area),
                    position_error=float(np.linalg.norm(position[:2] - target_position[:2])),
                    yaw_error_degrees=float(np.rad2deg(yaw_error)),
                    upright=bool(rotation[2, 2] > 0.95), on_table=bool(abs(position[2] - 0.815) < 0.012))

    def _check_success(self):
        metrics = self.task_metrics()
        return metrics["iou"] >= self.overlap_threshold and metrics["upright"] and metrics["on_table"]

    def reward(self, action=None):
        return float(self._check_success())


def default_metadata():
    return dict(env_name="PandaPushT", env_version="custom-v1", type=1, env_kwargs=dict(
        robots="Panda", initialization_noise=None, table_friction=[0.35, 0.005, 0.0001],
        controller_configs=dict(type="BASIC", body_parts=dict(right=dict(
            type="OSC_POSE", input_max=1, input_min=-1,
            output_max=[0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
            output_min=[-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
            kp=150, damping_ratio=1, impedance_mode="fixed", uncouple_pos_ori=True,
            input_type="delta", input_ref_frame="world", interpolation=None,
            gripper=dict(type="GRIP")))),
        control_freq=20, lite_physics=False, use_object_obs=True,
        overlap_threshold=0.85, yaw_range=0.30, initial_yaw_error=0.15,
    ))


def independent_pose_metadata():
    metadata = default_metadata()
    metadata["env_version"] = "independent-poses-v1"
    metadata["env_kwargs"].update(independent_poses=True, yaw_range=float(np.pi))
    return metadata
