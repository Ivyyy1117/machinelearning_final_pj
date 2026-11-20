from copy import copy

import numpy as np
from robosuite.utils.control_utils import orientation_error

from push_t_env import rotation_2d


class PushTExpert:
    def __init__(self, environment, full_rotation=False):
        self.environment = environment
        self.full_rotation = full_rotation
        self.phase = "approach"
        self.hold_steps = 0

    def action(self, observation):
        environment = self.environment
        position = environment.sim.data.body_xpos[environment.cube_body_id].copy()
        target = environment.sim.data.body_xpos[environment.target_body_id].copy()
        target_rotation = environment.sim.data.body_xmat[environment.target_body_id].reshape(3, 3)
        yaw = np.arctan2(target_rotation[1, 0], target_rotation[0, 0])
        direction = np.array([np.cos(yaw), np.sin(yaw)])
        contact = position[:2] - 0.080 * direction
        eef = observation["robot0_eef_pos"]
        desired = np.r_[contact, 0.90]
        if self.phase == "approach" and np.linalg.norm(eef - desired) < 0.012:
            self.phase = "descend"
        if self.phase == "descend":
            desired = np.r_[contact, 0.824]
            if np.linalg.norm(eef - desired) < 0.006:
                self.phase = "push"
        if self.phase == "push":
            remaining = np.dot(target[:2] - position[:2], direction)
            lateral = target[:2] - position[:2] - remaining * direction
            eef_lateral = eef[:2] - position[:2] - np.dot(eef[:2] - position[:2], direction) * direction
            desired = np.r_[position[:2] - 0.068 * direction + np.clip(remaining * 0.4, -0.02, 0.008) * direction + eef_lateral + 0.5 * lateral, 0.824]
            if environment.task_metrics()["iou"] > 0.90:
                self.phase = "release"
        if self.phase == "release":
            desired = np.r_[eef[:2], 0.95]
            self.hold_steps += 1
        desired_rotation = np.eye(3)
        # A closed parallel gripper has equivalent finger poses 180 degrees apart.
        # Use the branch near its initial yaw to avoid unnecessary wrist-limit turns.
        gripper_yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2 if self.full_rotation else yaw
        desired_rotation[:2, :2] = rotation_2d(gripper_yaw + np.pi / 2)
        desired_rotation = desired_rotation @ np.diag([1, -1, -1])
        site_id = environment.robots[0].eef_site_id["right"]
        current_rotation = environment.sim.data.site_xmat[site_id].reshape(3, 3)
        if self.full_rotation:
            from scipy.spatial.transform import Rotation
            rotation_action = Rotation.from_matrix(desired_rotation @ current_rotation.T).as_rotvec() / 0.5
        else:
            rotation_action = orientation_error(desired_rotation, current_rotation) / 0.5
        translation = np.clip((desired - eef) * 0.65 / 0.05, -0.5, 0.5)
        return np.r_[translation, np.clip(rotation_action, -0.5, 0.5), -1.0]


class RepositioningPushTExpert:
    """Replan short pushes from the measured pose after each contact."""

    # Local contact points on exterior edges and their inward push normals.
    # The gripper is wider than the stem, so leave room at the corners.
    contacts = np.array([
        [[-0.060, -0.037], [1, 0]], [[-0.060, 0.000], [1, 0]],
        [[-0.060, 0.037], [1, 0]], [[0.060, 0.000], [-1, 0]],
        [[-0.043, -0.060], [0, 1]], [[-0.043, 0.060], [0, -1]],
        [[0.026, -0.0175], [0, 1]], [[0.026, 0.0175], [0, -1]],
        [[-0.025, -0.043], [-1, 0]], [[-0.025, 0.043], [-1, 0]],
    ])
    center_of_mass = np.array([-0.0176, 0.0])

    def __init__(self, environment, trial_environment=None):
        self.environment = environment
        self.trial_environment = trial_environment
        self.phase = "plan"
        self.hold_steps = 0
        self.phase_steps = 0
        self.last_contact = None
        self.last_error = None
        self.blocked = set()
        self.motion_by_contact = {}

    @staticmethod
    def pose_error(translation, angle):
        return np.linalg.norm(np.r_[translation, 0.10 * angle])

    def plan(self, position, rotation, target, angle, eef):
        error = self.pose_error(target - position, angle)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        if self.last_contact is not None:
            old_position, old_yaw, stroke = self.start
            actual_local = rotation_2d(-old_yaw) @ (position - old_position) / stroke
            actual_turn = np.arctan2(np.sin(yaw - old_yaw), np.cos(yaw - old_yaw)) / stroke
            self.motion_by_contact[self.last_contact] = (
                np.clip(actual_local, -2, 2), np.clip(actual_turn, -45, 45)
            )
            if error >= self.last_error - 0.0015:
                self.blocked.add(self.last_contact)
            else:
                self.blocked.clear()
        if len(self.blocked) == len(self.contacts):
            self.blocked.clear()

        points = position + self.contacts[:, 0] @ rotation.T
        normals = self.contacts[:, 1] @ rotation.T
        # Approximate planar friction to rank feasible pushes; observed motion
        # after each stroke determines the next contact.
        arms = self.contacts[:, 0] - self.center_of_mass
        local_normals = self.contacts[:, 1]
        torque = arms[:, 0] * local_normals[:, 1] - arms[:, 1] * local_normals[:, 0]
        strokes = np.clip(error * np.array([0.32, 0.68]), 0.003, 0.050)
        if self.trial_environment is not None:
            strokes = np.unique(np.clip(error * np.array([0.20, 0.6, 1.1]), 0.003, 0.075))
        choices = []
        for index, (point, normal) in enumerate(zip(points, normals)):
            if index in self.blocked:
                continue
            approach = point - 0.024 * normal
            # Very far approach poses can be outside Panda's working region.
            if np.any(approach < [-0.26, -0.25]) or np.any(approach > [0.21, 0.25]):
                continue
            for stroke in strokes:
                if index in self.motion_by_contact:
                    local_motion, angular_rate = self.motion_by_contact[index]
                    turn = stroke * angular_rate
                    estimated = position + stroke * (rotation @ local_motion)
                else:
                    turn = stroke * torque[index] / 0.0024
                    center = self.center_of_mass @ rotation.T
                    estimated = position + 0.80 * stroke * normal + center - rotation_2d(turn) @ center
                next_angle = np.arctan2(np.sin(angle - turn), np.cos(angle - turn))
                cost = self.pose_error(target - estimated, next_angle)
                cost += 0.012 * np.linalg.norm(eef[:2] - approach)
                choices.append((cost, index, approach, point + stroke * normal, stroke))
        if not choices:
            self.blocked.clear()
            self.last_contact = None
            return False
        choices.sort(key=lambda choice: choice[0])
        if self.trial_environment is not None:
            chosen = self.choose_simulated_push(choices, normals)
        else:
            chosen = choices[0]
        _, index, self.approach, self.end, stroke = chosen
        self.start = position.copy(), yaw, stroke
        self.rotation = self.wrist_rotation(normals[index])
        self.last_error, self.last_contact = error, index
        return True

    def wrist_rotation(self, normal):
        from scipy.spatial.transform import Rotation

        heading = np.arctan2(normal[1], normal[0])
        site = self.environment.robots[0].eef_site_id["right"]
        current = self.environment.sim.data.site_xmat[site].reshape(3, 3)
        orientations = []
        for candidate in (heading, heading + np.pi):
            desired = np.eye(3)
            desired[:2, :2] = rotation_2d(candidate + np.pi / 2)
            desired = desired @ np.diag([1, -1, -1])
            # Keep Panda's wrist near the same branch as the original expert.
            wrist = abs(np.arctan2(np.sin(candidate), np.cos(candidate)))
            change = Rotation.from_matrix(desired @ current.T).magnitude()
            orientations.append((change + 1.2 * wrist, desired))
        return min(orientations, key=lambda option: option[0])[1]

    def choose_simulated_push(self, choices, normals):
        import mujoco

        from lift_common import synchronized_observation

        real = self.environment
        trial = self.trial_environment
        state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        real_model = real.sim.model._model
        trial_model = trial.sim.model._model
        trial_data = trial.sim.data._data
        state = np.empty(mujoco.mj_stateSize(real_model, state_type))
        mujoco.mj_getState(real_model, real.sim.data._data, state, state_type)
        trial_model.body_pos[trial.target_body_id] = real_model.body_pos[real.target_body_id]
        trial_model.body_quat[trial.target_body_id] = real_model.body_quat[real.target_body_id]
        trial.target_yaw = real.target_yaw
        real_gripper = real.robots[0].gripper["right"]
        trial_gripper = trial.robots[0].gripper["right"]
        # Try the best estimated stroke for each face, plus short strokes near
        # the goal. The simulated outcomes determine which push to execute.
        per_contact = {}
        for choice in choices:
            per_contact.setdefault(choice[1], choice)
        candidates = list(per_contact.values())
        if self.last_error is None or self.last_error < 0.065:
            candidates.extend(choice for choice in choices[:4] if per_contact[choice[1]] is not choice)
        remaining_steps = 400 - real.timestep
        if remaining_steps <= 0:
            return choices[0]
        best_score, best_choice = float("inf"), choices[0]
        for choice in candidates:
            mujoco.mj_setState(trial_model, trial_data, state, state_type)
            trial_gripper.current_action = real_gripper.current_action.copy()
            trial.cur_time, trial.timestep, trial.done = real.cur_time, real.timestep, False
            rollout = copy(self)
            rollout.environment = trial
            rollout.trial_environment = None
            rollout.phase, rollout.phase_steps, rollout.hold_steps = "approach", 0, 0
            rollout.approach, rollout.end = choice[2:4]
            rollout.rotation = self.wrist_rotation(normals[choice[1]])
            observation = synchronized_observation(trial)
            stable = 0
            for step in range(min(remaining_steps, 115)):
                trial.step(rollout.action(observation))
                observation = synchronized_observation(trial)
                metrics = trial.task_metrics()
                valid = metrics["upright"] and metrics["on_table"]
                stable = stable + 1 if valid and metrics["iou"] >= 0.85 else 0
                if stable >= 20:
                    return choice
                if rollout.phase == "plan" or not valid:
                    break
            if not valid:
                continue
            # Penalize time and favor alignment near the target, where small
            # contact-model errors can matter more than translations.
            angle = np.deg2rad(metrics["yaw_error_degrees"])
            score = self.pose_error(metrics["position_error"], angle)
            score += 0.00030 * (step + 1) - 0.015 * metrics["iou"]
            if score < best_score:
                best_score, best_choice = score, choice
        return best_choice

    def action(self, observation):
        from scipy.spatial.transform import Rotation

        env = self.environment
        sim = env.sim.data
        eef = observation["robot0_eef_pos"]
        position = sim.body_xpos[env.cube_body_id, :2].copy()
        rotation = sim.body_xmat[env.cube_body_id].reshape(3, 3)[:2, :2]
        target = sim.body_xpos[env.target_body_id, :2]
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        angle = np.arctan2(np.sin(env.target_yaw - yaw), np.cos(env.target_yaw - yaw))
        site = env.robots[0].eef_site_id["right"]
        current = sim.site_xmat[site].reshape(3, 3)
        metrics = env.task_metrics()
        release_iou = 0.85 if self.phase == "release" else 0.875
        if metrics["iou"] >= release_iou and metrics["on_table"] and metrics["upright"]:
            self.phase = "release"
        elif self.phase == "release":
            self.hold_steps = 0
            self.phase = "plan"

        if self.phase == "plan":
            if eef[2] < 0.885:
                return np.array([0, 0, 0.75, 0, 0, 0, -1.0])
            if not self.plan(position, rotation, target, angle, eef):
                return np.array([0, 0, 0, 0, 0, 0, -1.0])
            self.phase, self.phase_steps = "approach", 0

        if self.phase == "release":
            self.hold_steps += 1
            desired = np.r_[eef[:2], 0.95]
            rotation_action = np.zeros(3)
        else:
            self.phase_steps += 1
            rotation_action = Rotation.from_matrix(self.rotation @ current.T).as_rotvec() / 0.5
            if self.phase == "approach":
                desired = np.r_[self.approach, 0.90]
                if np.linalg.norm(eef - desired) < 0.010 and np.linalg.norm(rotation_action) < 0.25:
                    self.phase, self.phase_steps = "descend", 0
                elif self.phase_steps >= 45:
                    self.phase = "plan"
            elif self.phase == "descend":
                desired = np.r_[self.approach, 0.824]
                if np.linalg.norm(eef - desired) < 0.007:
                    self.phase, self.phase_steps = "push", 0
                elif self.phase_steps >= 30:
                    self.phase = "plan"
            else:
                desired = np.r_[self.end, 0.824]
                if np.linalg.norm(eef - desired) < 0.004 or self.phase_steps >= 28:
                    self.phase = "plan"
        translation = np.clip((desired - eef) * 18, -0.70, 0.70)
        return np.r_[translation, np.clip(rotation_action, -0.5, 0.5), -1.0]
