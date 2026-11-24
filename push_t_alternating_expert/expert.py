import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from push_t_env import OUTLINE, rotation_2d


class AlternatingPushTExpert:
    """Short, measured translation and stem-side rotation pushes."""
    
    @staticmethod
    def _rotation_distance(desired, current):
        """Return the full SO(3) angle, including the 180-degree case."""
        relative = desired @ current.T
        cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.arccos(cosine))

    def __init__(self, environment, config_path=None):
        config_file = Path(config_path) if config_path else (
            Path(__file__).with_name("configs") / "angle60_relaxed.json"
        )
        self.config_path = config_file.resolve()
        self.config = json.loads(self.config_path.read_text())
        geometry = self.config["geometry"]
        heights = self.config["heights"]
        orientation = self.config["orientation"]
        self.center_of_mass = np.asarray(geometry["center_of_mass"], dtype=float)
        self.safe_height = float(heights["safe"])
        self.approach_height = float(heights["approach"])
        self.contact_height = float(heights["contact"])
        self.orientation_tolerance = np.deg2rad(orientation["tolerance_degrees"])
        self.orientation_abort_threshold = np.deg2rad(orientation["abort_degrees"])
        self.environment = environment
        self.phase = "plan" #plan/align/approach/descend/seek_contact/push/release
        self.stage = None #rotate/translate
        self.phase_steps = 0
        self.stroke_index = 0
        self.hold_steps = 0
        self.contact = None
        self.push_end = None
        self.push_direction = None
        self.push_start = None
        self.stroke_length = 0.0
        self.wrist_rotation = None
        self.wrist_variant = None
        self.stage_at_start = None
        self.metrics_at_start = None
        self.candidate_index = 0
        self.candidate_stage = None
        self.refining = False
        self.last_attempt_failure = None
        self.failure_reason = None
        self.refinement_exhausted_stages = set()
        self.stroke_scale = 1.0
        self.last_stroke_result = None
        self.contact_failure_count = 0
        self.preferred_candidate = {"translate": 0, "rotate": 0}
        self.orientation_stable_steps = 0
        self.wrist_orientation_error = 0.0
        self.rotation_started = False

    def _pose(self):
        env = self.environment
        data = env.sim.data
        position = data.body_xpos[env.cube_body_id, :2].copy()
        matrix = data.body_xmat[env.cube_body_id].reshape(3, 3)[:2, :2].copy()
        target = data.body_xpos[env.target_body_id, :2].copy()
        target_matrix = data.body_xmat[env.target_body_id].reshape(3, 3)[:2, :2]
        angle = np.arctan2(matrix[1, 0], matrix[0, 0])
        target_angle = np.arctan2(target_matrix[1, 0], target_matrix[0, 0])
        angle_error = np.arctan2(np.sin(target_angle - angle), np.cos(target_angle - angle))
        return position, matrix, target, angle_error

    def _select_stage(self, position, angle_error):
        stage = self.config["stage"]
        distance = np.linalg.norm(self._pose()[2] - position)
        rotation_pending = abs(angle_error) > np.deg2rad(stage["rotation_threshold_degrees"])
        if not self.rotation_started:
            if distance > stage["initial_translate_distance"]:
                return "translate"
            self.rotation_started = True
        if stage.get("rotation_priority", False) and rotation_pending:
            return "rotate"
        if distance > stage["far_translate_distance"]:
            return "translate"
        if rotation_pending:
            return "rotate"
        if distance > stage["refine_distance"]:
            return "translate"
        return None

    def _plan(self, position, matrix, target, angle_error):
        stage_config = self.config["stage"]
        translate_config = self.config["translate"]
        rotate_config = self.config["rotate"]
        self.stage = self._select_stage(position, angle_error)
        self.refining = self.stage is None
        if self.refining:
            distance = np.linalg.norm(target - position)
            if distance < 1e-6 and abs(angle_error) < 1e-6:
                self.phase = "failed"
                self.failure_reason = "pose_aligned_but_success_unmet"
                return
            preferred = "translate" if distance > 0.002 else "rotate"
            alternatives = (preferred, "rotate" if preferred == "translate" else "translate")
            self.stage = next(
                (stage for stage in alternatives if stage not in self.refinement_exhausted_stages),
                None,
            )
            if self.stage is None:
                self.phase = "failed"
                self.failure_reason = "refinement_contact_candidates_exhausted"
                return
        stage_changed = self.stage != self.candidate_stage
        if stage_changed:
            self.candidate_stage = self.stage
            if self.stage == "translate" and np.linalg.norm(target - position) < stage_config["far_translate_distance"]:
                self.candidate_index = 2
            else:
                self.candidate_index = self.preferred_candidate[self.stage]
        if self.candidate_index >= 3:
            if self.refining:
                self.refinement_exhausted_stages.add(self.stage)
                self.candidate_stage = None
                self.candidate_index = 0
                self._plan(position, matrix, target, angle_error)
                return
            self.phase = "failed"
            self.failure_reason = f"{self.stage}_contact_candidates_exhausted"
            return

        if self.stage == "translate":
            displacement = target - position
            distance = np.linalg.norm(displacement)
            direction = displacement / max(distance, 1e-9)
            direction_local = matrix.T @ direction
            lateral_local = matrix.T @ np.array([-direction[1], direction[0]])
            lateral_offset = translate_config["lateral_offsets"][self.candidate_index]
            center_lateral = float(np.dot(self.center_of_mass, lateral_local)) + lateral_offset
            candidates = []
            for index, start in enumerate(OUTLINE):
                end = OUTLINE[(index + 1) % len(OUTLINE)]
                start_offset = float(np.dot(start, lateral_local) - center_lateral)
                end_offset = float(np.dot(end, lateral_local) - center_lateral)
                if abs(start_offset) < 1e-9:
                    candidates.append(start)
                if start_offset * end_offset < 0:
                    fraction = start_offset / (start_offset - end_offset)
                    candidates.append(start + fraction * (end - start))
            support = min(candidates, key=lambda point: np.dot(point, direction_local))
            self.contact = position + matrix @ support
            self.push_direction = direction
            if self.refining:
                spec = translate_config["refine"]
            elif distance < stage_config["far_translate_distance"]:
                spec = translate_config["near"]
            else:
                spec = translate_config["far"]
            stroke = float(np.clip(distance * spec["gain"], spec["minimum"], spec["maximum"]))
            stroke *= self.stroke_scale
        else:
            side = -1.0 if angle_error > 0 else 1.0
            # The stem tip gives the largest moment arm and was the only
            # consistently effective rotation contact in the measured runs.
            contact_x = rotate_config["contact_x"][self.candidate_index]
            local_contact = np.array([contact_x, side * 0.0175])
            radius = local_contact - self.center_of_mass
            local_direction = np.array([-radius[1], radius[0]])
            local_direction /= np.linalg.norm(local_direction)
            if angle_error < 0:
                local_direction *= -1
            self.contact = position + matrix @ local_contact
            self.push_direction = matrix @ local_direction
            center_error = np.linalg.norm(target - position)
            if self.refining:
                spec = rotate_config["refine"]
                factor_min = rotate_config["base_center_factor_min"]
            else:
                spec = rotate_config["normal"]
                factor_min = rotate_config["base_center_factor_min"]
                if abs(angle_error) >= np.deg2rad(rotate_config["large_yaw_threshold_degrees"]):
                    factor_min = rotate_config["large_yaw_center_factor_min"]
            center_factor = float(np.clip(
                center_error / rotate_config["center_error_reference"], factor_min, 1.0
            ))
            stroke = float(np.clip(abs(angle_error) * spec["gain"], spec["minimum"], spec["maximum"]))
            stroke *= center_factor * self.stroke_scale

        self.stroke_length = stroke
        self.push_end = self.contact + stroke * self.push_direction
        self.approach = self.contact - 0.07 * self.push_direction
        heading = np.arctan2(self.push_direction[1], self.push_direction[0])
        desired = np.eye(3)
        desired[:2, :2] = rotation_2d(heading + np.pi / 2)
        desired = desired @ np.diag([1, -1, -1])
        site_id = self.environment.robots[0].eef_site_id["right"]
        current = self.environment.sim.data.site_xmat[site_id].reshape(3, 3)
        alternatives = [desired]
        flipped = np.eye(3)
        flipped[:2, :2] = rotation_2d(heading + 3 * np.pi / 2)
        alternatives.append(flipped @ np.diag([1, -1, -1]))
        if stage_changed or self.wrist_variant is None:
            self.wrist_variant = int(np.argmin([
                self._rotation_distance(candidate, current)
                for candidate in alternatives
            ]))
        self.wrist_rotation = alternatives[self.wrist_variant]
        self.stage_at_start = self.stage
        self.metrics_at_start = self.environment.task_metrics()
        self.attempt_contact = False
        self.stroke_index += 1
        self.orientation_stable_steps = 0
        self.phase = "align"
        self.phase_steps = 0

    def _fail_attempt(self, reason):
        self.last_attempt_failure = reason
        self.contact_failure_count += 1
        if self.wrist_variant is not None:
            self.wrist_variant = 1 - self.wrist_variant
        self.candidate_index = (self.candidate_index + 1) % 3
        self.stroke_scale = max(0.35, self.stroke_scale * 0.7)
        if self.contact_failure_count >= 6:
            self.failure_reason = f"{self.stage}_contact_retries_exhausted"
            self.phase = "failed"
            return
        self.phase = "release"
        self.phase_steps = 0

    def _finish_stroke(self):
        before = self.metrics_at_start
        after = self.environment.task_metrics()
        stage = self.stage_at_start
        if stage == "translate":
            primary_improved = after["position_error"] < before["position_error"] - 0.0005
            primary_regressed = after["position_error"] > before["position_error"] + 0.001
        else:
            primary_improved = after["yaw_error_degrees"] < before["yaw_error_degrees"] - 0.25
            primary_regressed = after["yaw_error_degrees"] > before["yaw_error_degrees"] + 0.5
        iou_delta = after["iou"] - before["iou"]
        center_delta = after["position_error"] - before["position_error"]
        yaw_delta = after["yaw_error_degrees"] - before["yaw_error_degrees"]
        if stage == "translate":
            regressed = primary_regressed or (not primary_improved and iou_delta < -0.02)
            improved = primary_improved or iou_delta > 0.01
        else:
            # A useful tangential push may temporarily reduce IoU while it
            # corrects yaw. Keep it unless yaw regresses or the center is
            # displaced materially; otherwise the expert cycles away from
            # the only effective stem-tip contact.
            regressed = primary_regressed or center_delta > 0.006
            improved = primary_improved and center_delta < 0.006
        if regressed:
            self.stroke_scale = max(0.35, self.stroke_scale * 0.6)
            self.candidate_index = (self.candidate_index + 1) % 3
        elif improved:
            self.stroke_scale = min(1.0, self.stroke_scale * 1.05)
            # Keep using the contact candidate that just produced progress.
            # Resetting to candidate 0 made rotation repeatedly revisit a
            # known ineffective side before returning to the useful point.
            self.preferred_candidate[stage] = self.candidate_index
        else:
            self.stroke_scale = max(0.5, self.stroke_scale * 0.85)
            self.candidate_index = (self.candidate_index + 1) % 3
        self.last_stroke_result = {
            "stage": stage,
            "iou_delta": float(iou_delta),
            "position_error_delta": float(center_delta),
            "yaw_error_delta_degrees": float(yaw_delta),
            "stroke_scale": float(self.stroke_scale),
            "regressed": bool(regressed),
        }

    def action(self, observation):
        env = self.environment
        eef = observation["robot0_eef_pos"]
        position, matrix, target, angle_error = self._pose()
        metrics = env.task_metrics()
        site_id = env.robots[0].eef_site_id["right"]
        current_rotation = env.sim.data.site_xmat[site_id].reshape(3, 3)
        desired_rotation = self.wrist_rotation if self.wrist_rotation is not None else current_rotation
        rotation_error = Rotation.from_matrix(
            desired_rotation @ current_rotation.T
        ).as_rotvec()
        self.wrist_orientation_error = self._rotation_distance(desired_rotation, current_rotation)
        contact_now = bool(env.check_contact(env.cube, env.robots[0].gripper["right"]))
        if self.phase == "push":
            self.attempt_contact = self.attempt_contact or contact_now
        elif self.phase in ("align", "approach", "descend") and contact_now:
            self._fail_attempt(f"{self.phase}_premature_contact")
        if metrics["iou"] >= env.overlap_threshold and metrics["upright"] and metrics["on_table"]:
            self.phase = "hold"
            self.failure_reason = None
        elif self.phase == "hold":
            self.phase = "plan"
            self.hold_steps = 0

        if self.phase == "plan":
            self._plan(position, matrix, target, angle_error)

        if self.phase in ("hold", "failed"):
            desired_position = np.r_[eef[:2], self.safe_height]
            if self.phase == "hold":
                self.hold_steps += 1
        elif self.phase == "align":
            desired_position = np.r_[eef[:2], self.safe_height]
            safely_raised = eef[2] > self.safe_height - 0.015
            if safely_raised and self.wrist_orientation_error < self.orientation_tolerance:
                self.orientation_stable_steps += 1
            else:
                self.orientation_stable_steps = 0
            if self.orientation_stable_steps >= 5:
                self.phase = "approach"
                self.phase_steps = 0
            elif self.phase_steps >= 120:
                self._fail_attempt("alignment_timeout")
                desired_position = np.r_[eef[:2], self.safe_height]
        elif self.phase == "approach":
            desired_position = np.r_[self.approach, self.approach_height]
            if self.wrist_orientation_error > self.orientation_abort_threshold:
                self.orientation_stable_steps = 0
                self.phase = "align"
                self.phase_steps = 0
                desired_position = np.r_[eef[:2], self.safe_height]
            elif np.linalg.norm(eef - desired_position) < 0.012:
                self.phase = "descend"
                self.phase_steps = 0
            elif self.phase_steps >= 120:
                self._fail_attempt("approach_timeout")
                desired_position = np.r_[eef[:2], self.safe_height]
        elif self.phase == "descend":
            desired_position = np.r_[self.approach, self.contact_height]
            if self.wrist_orientation_error > self.orientation_abort_threshold:
                self._fail_attempt("orientation_drift_before_push")
                desired_position = np.r_[eef[:2], self.safe_height]
            elif np.linalg.norm(eef - desired_position) < 0.008:
                self.phase = "seek_contact"
                self.phase_steps = 0
            elif self.phase_steps >= 80:
                self._fail_attempt("descend_timeout")
                desired_position = np.r_[eef[:2], self.safe_height]
        elif self.phase == "seek_contact":
            # Approach the planned boundary slowly, then use the actual first
            # contact pose as the origin of the measured push stroke. This
            # accounts for finger geometry without impacting the object at
            # the high transit speed used between poses.
            seek_extension = min(0.020, 0.008 + 0.003 * self.contact_failure_count)
            desired_position = np.r_[
                self.contact + seek_extension * self.push_direction,
                self.contact_height,
            ]
            if self.wrist_orientation_error > self.orientation_abort_threshold:
                self._fail_attempt("orientation_drift_before_contact")
                desired_position = np.r_[eef[:2], self.safe_height]
            elif contact_now:
                self.attempt_contact = True
                self.push_start = eef[:2].copy()
                self.push_end = self.push_start + self.stroke_length * self.push_direction
                self.phase = "push"
                self.phase_steps = 0
                desired_position = np.r_[eef[:2], self.contact_height]
            elif self.phase_steps >= 60:
                self._fail_attempt("contact_seek_timeout")
                desired_position = np.r_[eef[:2], self.safe_height]
        elif self.phase == "push":
            desired_position = np.r_[self.push_end, self.contact_height]
            push_timeout = 70 if self.stage == "translate" else 50
            push_progress = float(np.dot(eef[:2] - self.push_start, self.push_direction))
            if self.wrist_orientation_error > self.orientation_abort_threshold:
                self._fail_attempt("orientation_drift_during_push")
                desired_position = np.r_[eef[:2], self.safe_height]
            elif (
                (self.phase_steps >= 4 and push_progress >= 0.9 * self.stroke_length)
                or self.phase_steps >= push_timeout
            ):
                self.attempt_contact = self.attempt_contact or contact_now
                if not self.attempt_contact:
                    self._fail_attempt("push_without_contact")
                    desired_position = np.r_[eef[:2], self.safe_height]
                else:
                    self.last_attempt_failure = None
                    self.contact_failure_count = 0
                    self.refinement_exhausted_stages.clear()
                    self.phase = "release"
                    self.phase_steps = 0
        else:
            desired_position = np.r_[eef[:2], self.safe_height]
            if self.phase_steps >= 8 or eef[2] > 0.935:
                if self.attempt_contact and self.metrics_at_start is not None:
                    self._finish_stroke()
                self.phase = "plan"
                self.phase_steps = 0

        if self.phase not in ("hold", "plan") and self.phase != "release":
            self.phase_steps += 1
        elif self.phase == "release":
            self.phase_steps += 1

        if self.phase == "align":
            rotation_limit = 0.5
        elif self.phase in ("approach", "descend", "seek_contact", "push"):
            # The wrist target is fixed before contact. Only small feedback is
            # allowed afterwards; larger drift aborts the stroke above.
            rotation_limit = 0.12
        else:
            rotation_limit = 0.0
        rotation = np.clip(rotation_error / 0.5, -rotation_limit, rotation_limit)
        translation_limit = {
            "approach": 0.35,
            "descend": 0.25,
            "seek_contact": 0.12 if self.contact_failure_count == 0 else 0.08,
            "push": 0.10,
        }.get(self.phase, 0.5)
        translation = np.clip(
            (desired_position - eef) * 0.65 / 0.05,
            -translation_limit,
            translation_limit,
        )
        # PandaGripper uses -1 for open and +1 for closed. Keep the fingers
        # closed so the end effector behaves as one predictable pusher instead
        # of straddling the narrow T stem with an open two-finger gap.
        return np.r_[translation, rotation, 1.0]

    def status(self):
        return {
            "stage": self.stage,
            "phase": self.phase,
            "stroke_index": self.stroke_index,
            "hold_steps": self.hold_steps,
            "refining": self.refining,
            "candidate_index": self.candidate_index,
            "last_attempt_failure": self.last_attempt_failure,
            "failure_reason": self.failure_reason,
            "stroke_scale": self.stroke_scale,
            "last_stroke_result": self.last_stroke_result,
            "contact_xy": None if self.contact is None else self.contact.tolist(),
            "push_end_xy": None if self.push_end is None else self.push_end.tolist(),
            "wrist_orientation_error_degrees": float(np.rad2deg(self.wrist_orientation_error)),
            "wrist_variant": self.wrist_variant,
        }
