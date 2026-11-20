"""Multi-shape extension of the Panda pushing task.

Each hard reset samples a T, L, or I object. The movable object and translucent
goal always share geometry, so the policy must infer both shape and pose from
the two RGB cameras.
"""

import numpy as np
from shapely.geometry import Polygon

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom

from push_t_env import PandaPushT


SHAPES = {
    "t": {
        "sizes": [[0.0175, 0.0600, 0.015], [0.0425, 0.0175, 0.015]],
        "locations": [[-0.0425, 0.0, 0.0], [0.0175, 0.0, 0.0]],
        "outline": [
            [-0.060, -0.060], [-0.025, -0.060], [-0.025, -0.0175],
            [0.060, -0.0175], [0.060, 0.0175], [-0.025, 0.0175],
            [-0.025, 0.060], [-0.060, 0.060],
        ],
    },
    "l": {
        "sizes": [[0.0175, 0.0600, 0.015], [0.0425, 0.0175, 0.015]],
        "locations": [[-0.0425, 0.0, 0.0], [0.0175, -0.0425, 0.0]],
        "outline": [
            [-0.060, -0.060], [0.060, -0.060], [0.060, -0.025],
            [-0.025, -0.025], [-0.025, 0.060], [-0.060, 0.060],
        ],
    },
    "i": {
        "sizes": [[0.0125, 0.0600, 0.015], [0.0350, 0.0175, 0.015], [0.0125, 0.0600, 0.015]],
        "locations": [[-0.0475, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0475, 0.0, 0.0]],
        "outline": [
            [-0.060, -0.060], [-0.035, -0.060], [-0.035, -0.0175],
            [0.035, -0.0175], [0.035, -0.060], [0.060, -0.060],
            [0.060, 0.060], [0.035, 0.060], [0.035, 0.0175],
            [-0.035, 0.0175], [-0.035, 0.060], [-0.060, 0.060],
        ],
    },
}


def make_shape(specification, name, rgba):
    return CompositeObject(
        name=name,
        total_size=[0.06, 0.06, 0.015],
        geom_types=["box"] * len(specification["sizes"]),
        geom_sizes=specification["sizes"],
        geom_locations=specification["locations"],
        geom_names=[f"part_{index}" for index in range(len(specification["sizes"]))],
        rgba=rgba,
        geom_frictions=[[0.35, 0.005, 0.0001]] * len(specification["sizes"]),
        density=400,
        locations_relative_to_center=True,
    )


def make_goal(specification, name, name_prefix):
    target = new_body(name=name, pos=[0, 0, 0.8005])
    for index, (location, size) in enumerate(zip(specification["locations"], specification["sizes"])):
        target.append(
            new_geom(
                name=f"{name_prefix}_part_{index}",
                type="box",
                pos=location,
                size=[size[0], size[1], 0.0004],
                rgba=[0.1, 0.8, 0.2, 0.65],
                contype="0",
                conaffinity="0",
                group="1",
            )
        )
    return target


class ShapeMixPush(PandaPushT):
    def __init__(self, *args, shape_set=("t", "l", "i"), **kwargs):
        unknown = set(shape_set) - set(SHAPES)
        if unknown:
            raise ValueError(f"Unknown shapes: {sorted(unknown)}")
        self.shape_set = tuple(shape_set)
        self.current_shape = self.shape_set[0]
        self.current_outline = np.asarray(SHAPES[self.current_shape]["outline"], dtype=float)
        super().__init__(*args, **kwargs)

    def _load_model(self):
        ManipulationEnv._load_model(self)
        if hasattr(self, "rng"):
            self.current_shape = str(self.rng.choice(self.shape_set))
        specification = SHAPES[self.current_shape]
        self.current_outline = np.asarray(specification["outline"], dtype=float)
        offset = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(offset)
        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        arena.set_origin([0, 0, 0])
        self.cube = make_shape(specification, "shape", [0.9, 0.12, 0.12, 1])
        arena.worldbody.append(make_goal(specification, "push_t_target", "target"))
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.cube,
        )

    def task_metrics(self):
        position = self.sim.data.body_xpos[self.cube_body_id]
        rotation = self.sim.data.body_xmat[self.cube_body_id].reshape(3, 3)
        target_position = self.sim.data.body_xpos[self.target_body_id]
        target_rotation = self.sim.data.body_xmat[self.target_body_id].reshape(3, 3)
        object_polygon = Polygon(self.current_outline @ rotation[:2, :2].T + position[:2])
        target_polygon = Polygon(self.current_outline @ target_rotation[:2, :2].T + target_position[:2])
        intersection = object_polygon.intersection(target_polygon).area
        union = object_polygon.union(target_polygon).area
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        target_yaw = np.arctan2(target_rotation[1, 0], target_rotation[0, 0])
        yaw_error = abs(np.arctan2(np.sin(yaw - target_yaw), np.cos(yaw - target_yaw)))
        return {
            "shape": self.current_shape,
            "iou": float(intersection / union),
            "coverage": float(intersection / target_polygon.area),
            "position_error": float(np.linalg.norm(position[:2] - target_position[:2])),
            "yaw_error_degrees": float(np.rad2deg(yaw_error)),
            "upright": bool(rotation[2, 2] > 0.95),
            "on_table": bool(abs(position[2] - 0.815) < 0.012),
        }


def default_metadata():
    from push_t_env import default_metadata as push_t_metadata

    metadata = push_t_metadata()
    metadata["env_name"] = "ShapeMixPush"
    metadata["env_version"] = "shape-mix-v1"
    metadata["env_kwargs"]["shape_set"] = ["t", "l", "i"]
    return metadata
