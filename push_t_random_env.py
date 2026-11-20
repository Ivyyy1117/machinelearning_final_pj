"""RoboDojo-inspired randomized Push-T task for the existing MuJoCo stack.

This is deliberately a separate environment from the course baseline.  It
adds full-angle pose randomization, a much wider workspace, and physical
clutter while preserving the same Panda observations and success metric.
"""

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom

from push_t_env import PandaPushT, rotation_2d


class PandaPushTRandom(PandaPushT):
    def __init__(self, *args, clutter_count=8, **kwargs):
        self.clutter_count = int(clutter_count)
        self.clutter = []
        super().__init__(*args, **kwargs)

    def _load_model(self):
        ManipulationEnv._load_model(self)
        offset = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(offset)
        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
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
        colors = [
            [0.15, 0.35, 0.95, 1], [0.95, 0.65, 0.10, 1],
            [0.65, 0.20, 0.85, 1], [0.10, 0.75, 0.75, 1],
        ]
        self.clutter = []
        for index in range(self.clutter_count):
            half_x = 0.012 + 0.004 * (index % 3)
            half_y = 0.010 + 0.003 * ((index + 1) % 3)
            item = CompositeObject(
                name=f"clutter_{index}", total_size=[half_x, half_y, 0.012],
                geom_types=["box"], geom_sizes=[[half_x, half_y, 0.012]],
                geom_locations=[[0, 0, 0]], geom_names=["body"],
                rgba=colors[index % len(colors)],
                geom_frictions=[[0.45, 0.005, 0.0001]], density=300,
                locations_relative_to_center=True,
            )
            self.clutter.append(item)
        target = new_body(name="push_t_target", pos=[0, 0, 0.8005])
        for name, position, size in [
            ("crossbar", [-0.0425, 0, 0], [0.0175, 0.06, 0.0004]),
            ("stem", [0.0175, 0, 0], [0.0425, 0.0175, 0.0004]),
        ]:
            target.append(new_geom(
                name=f"target_{name}", type="box", pos=position, size=size,
                rgba=[0.1, 0.8, 0.2, 0.65], contype="0", conaffinity="0", group="1",
            ))
        arena.worldbody.append(target)
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.cube, *self.clutter],
        )

    def _sample_task_pose(self):
        bounds_low = np.array([-0.17, -0.16])
        bounds_high = np.array([0.13, 0.16])
        for _ in range(500):
            target_yaw = self.rng.uniform(-np.pi, np.pi)
            direction = rotation_2d(target_yaw) @ np.array([1.0, 0.0])
            distance = self.rng.uniform(0.105, 0.15)
            lateral = self.rng.uniform(-0.015, 0.015)
            initial_xy = self.rng.uniform(bounds_low, bounds_high)
            target_xy = initial_xy + distance * direction + lateral * np.array([-direction[1], direction[0]])
            # Keep enough clearance for the T footprint and the pushing contact.
            contact_xy = initial_xy - 0.080 * direction
            if (np.all(target_xy > bounds_low) and np.all(target_xy < bounds_high)
                    and np.all(contact_xy > bounds_low - 0.04)
                    and np.all(contact_xy < bounds_high + 0.04)):
                return initial_xy, target_xy, target_yaw
        raise RuntimeError("Could not sample a valid randomized Push-T pose")

    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if self.deterministic_reset:
            return
        initial_xy, self.target_xy, self.target_yaw = self._sample_task_pose()
        initial_yaw = self.target_yaw + self.rng.uniform(-self.initial_yaw_error, self.initial_yaw_error)
        initial_quaternion = [np.cos(initial_yaw / 2), 0, 0, np.sin(initial_yaw / 2)]
        target_quaternion = [np.cos(self.target_yaw / 2), 0, 0, np.sin(self.target_yaw / 2)]
        self.sim.data.set_joint_qpos(self.cube.joints[0], np.r_[initial_xy, 0.815, initial_quaternion])
        self.sim.model.body_pos[self.target_body_id] = np.r_[self.target_xy, 0.8005]
        self.sim.model.body_quat[self.target_body_id] = target_quaternion

        direction = self.target_xy - initial_xy
        direction /= np.linalg.norm(direction)
        placed = []
        for item in self.clutter:
            for _ in range(500):
                xy = self.rng.uniform([-0.19, -0.19], [0.15, 0.19])
                along = np.clip(np.dot(xy - initial_xy, direction), 0.0,
                                np.linalg.norm(self.target_xy - initial_xy))
                path_distance = np.linalg.norm(xy - (initial_xy + along * direction))
                separated = all(np.linalg.norm(xy - other) > 0.045 for other in placed)
                if (path_distance > 0.075 and separated
                        and np.linalg.norm(xy - initial_xy) > 0.09
                        and np.linalg.norm(xy - self.target_xy) > 0.09):
                    break
            else:
                raise RuntimeError("Could not place randomized clutter")
            yaw = self.rng.uniform(-np.pi, np.pi)
            quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.sim.data.set_joint_qpos(item.joints[0], np.r_[xy, 0.812, quat])
            placed.append(xy)


def default_metadata():
    from push_t_env import default_metadata as push_t_metadata

    metadata = push_t_metadata()
    metadata["env_name"] = "PandaPushTRandom"
    metadata["env_version"] = "robodojo-inspired-random-v1"
    metadata["env_kwargs"].update(
        yaw_range=float(np.pi), initial_yaw_error=0.25, clutter_count=8,
    )
    return metadata
