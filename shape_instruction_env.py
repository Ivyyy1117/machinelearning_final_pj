"""Panda pushes a single instructed shape among two movable shapes."""

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from push_t_env import rotation_2d
from shape_mix_env import SHAPES, ShapeMixPush, default_metadata as single_shape_metadata, make_goal, make_shape


class ShapeInstructionPush(ShapeMixPush):
    def __init__(self, *args, shape_set=("t", "i"), **kwargs):
        if len(shape_set) != 2 or len(set(shape_set)) != 2:
            raise ValueError("Expected two distinct shapes")
        super().__init__(*args, shape_set=shape_set, **kwargs)

    def goal_name(self, shape):
        # Preserve the name used when the existing Push-T reference is set up.
        return "push_t_target" if shape == self.shape_set[0] else f"goal_{shape}"

    def _load_model(self):
        ManipulationEnv._load_model(self)
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](self.table_full_size[0]))
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        self.objects = {}
        for shape in self.shape_set:
            spec = SHAPES[shape]
            self.objects[shape] = make_shape(spec, f"piece_{shape}", [0.9, 0.12, 0.12, 1])
            arena.worldbody.append(make_goal(spec, self.goal_name(shape), f"target_{shape}"))
        self.cube = self.objects[self.shape_set[0]]
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot],
                                      mujoco_objects=list(self.objects.values()))

    def _setup_references(self):
        super()._setup_references()
        self.object_ids = {s: self.sim.model.body_name2id(obj.root_body) for s, obj in self.objects.items()}
        self.goal_ids = {s: self.sim.model.body_name2id(self.goal_name(s)) for s in self.shape_set}
        self.object_geom_ids = {
            s: [self.sim.model.geom_name2id(g) for g in obj.visual_geoms + obj.contact_geoms]
            for s, obj in self.objects.items()
        }
        self.set_instruction(self.shape_set[0])

    def set_instruction(self, shape):
        if shape not in self.objects:
            raise ValueError(f"Shape {shape!r} is not in the scene")
        self.current_shape = shape
        self.current_outline = np.asarray(SHAPES[shape]["outline"], dtype=float)
        self.cube = self.objects[shape]
        self.cube_body_id = self.object_ids[shape]
        self.target_body_id = self.goal_ids[shape]

    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if self.deterministic_reset:
            return
        # Change only the instruction after reset. Both goals are always visible.
        lanes = self.rng.permutation([-0.122, 0.122])
        palette = [[0.90, 0.12, 0.12, 1], [0.73, 0.27, 0.88, 1]]
        colors = self.rng.permutation(len(palette))
        for shape, lane, color in zip(self.shape_set, lanes, colors):
            initial_xy = [self.rng.uniform(-0.125, -0.095), lane + self.rng.uniform(-0.008, 0.008)]
            yaw = self.rng.uniform(-self.yaw_range, self.yaw_range)
            initial_yaw = yaw + self.rng.uniform(-self.initial_yaw_error, self.initial_yaw_error)
            target_xy = initial_xy + rotation_2d(yaw) @ [self.rng.uniform(0.12, 0.145), self.rng.uniform(-0.005, 0.005)]
            self.sim.data.set_joint_qpos(
                self.objects[shape].joints[0], np.r_[initial_xy, 0.815, np.cos(initial_yaw / 2), 0, 0, np.sin(initial_yaw / 2)]
            )
            self.sim.model.body_pos[self.goal_ids[shape]] = np.r_[target_xy, 0.8005]
            self.sim.model.body_quat[self.goal_ids[shape]] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.sim.model.geom_rgba[self.object_geom_ids[shape]] = palette[color]
        self.set_instruction(self.shape_set[0])


def default_metadata():
    metadata = single_shape_metadata()
    metadata.update(env_name="ShapeInstructionPush", env_version="shape-instruction-v1")
    metadata["env_kwargs"].update(shape_set=["t", "i"], use_object_obs=False)
    return metadata
