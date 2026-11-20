"""Probe paired instructions and render the first successful matched pair."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from lift_common import make_environment, render_images, robot_state, synchronized_observation
from push_t_expert import PushTExpert
from shape_instruction_env import default_metadata

DISTURBANCE_LIMIT = 0.01
HOLD_STEPS = 20
HORIZON = 400


def rollout(env, seed, shape, record=False, collect=False):
    env.rng = np.random.default_rng(seed)
    env.reset()
    env.set_instruction(shape)
    observation = synchronized_observation(env)
    initial_state = env.sim.get_state().flatten().copy()
    model_hash = hashlib.sha256(env.sim.model.get_xml().encode()).hexdigest()
    initial_robot = robot_state(observation)
    origins = {item: env.sim.data.body_xpos[body].copy() for item, body in env.object_ids.items()}
    initial_layout = {
        item: dict(object_position=origins[item].tolist(),
                   goal_position=env.sim.data.body_xpos[env.goal_ids[item]].tolist(),
                   color=env.sim.model.geom_rgba[env.object_geom_ids[item][0]].tolist())
        for item in env.shape_set
    }
    maximum_displacement = dict.fromkeys(env.shape_set, 0.0)
    distractor = next(item for item in env.shape_set if item != shape)
    initial_frames = render_images(env, 160) if record else None
    frames = [np.concatenate(initial_frames, axis=1)] if record else []
    trajectory = {"images": [], "state": [], "actions": []}
    expert = PushTExpert(env)
    first_moved = None
    stable = 0
    distractor_contact_steps = 0
    target_contact_steps = 0
    gripper = env.robots[0].gripper["right"]
    for step in range(HORIZON):
        action = expert.action(observation)
        if collect:
            trajectory["images"].append(render_images(env, 160))
            trajectory["state"].append(robot_state(observation))
            trajectory["actions"].append(action.astype(np.float32))
        env.step(action)
        observation = synchronized_observation(env)
        distance = {
            item: float(np.linalg.norm(env.sim.data.body_xpos[body, :2] - origins[item][:2]))
            for item, body in env.object_ids.items()
        }
        if first_moved is None:
            moved = [item for item, displacement in distance.items() if displacement >= DISTURBANCE_LIMIT]
            if moved:
                first_moved = moved
        for item in env.shape_set:
            maximum_displacement[item] = max(maximum_displacement[item], distance[item])
        distractor_contact_steps += bool(env.check_contact(env.objects[distractor], gripper))
        target_contact_steps += bool(env.check_contact(env.objects[shape], gripper))
        metrics = env.task_metrics()
        good = metrics["iou"] >= env.overlap_threshold and metrics["upright"] and metrics["on_table"]
        stable = stable + 1 if good else 0
        if record:
            frames.append(np.concatenate(render_images(env, 160), axis=1))
        if stable >= HOLD_STEPS:
            break
    target_success = stable >= HOLD_STEPS
    result = dict(
        seed=seed, instruction=shape, target_success=target_success, steps=step + 1,
        first_moved=first_moved, selection_correct=first_moved == [shape],
        max_displacement_m=maximum_displacement, distractor=distractor,
        distractor_contact_steps=distractor_contact_steps, target_contact_steps=target_contact_steps,
        final_metrics=metrics, hold_steps=stable, initial_layout=initial_layout,
        initial_model_sha256=model_hash, initial_state_sha256=hashlib.sha256(initial_state.tobytes()).hexdigest(),
        initial_robot_sha256=hashlib.sha256(initial_robot.tobytes()).hexdigest(),
        joint_success=(target_success and first_moved == [shape] and target_contact_steps > 0
                       and maximum_displacement[distractor] < DISTURBANCE_LIMIT),
    )
    if record:
        result["initial_rgb_sha256"] = hashlib.sha256(initial_frames.tobytes()).hexdigest()
    if collect:
        result["initial_rgb_sha256"] = hashlib.sha256(trajectory["images"][0].tobytes()).hexdigest()
        return result, trajectory
    return result, frames


def verify_pair(pair):
    left, right = pair
    for key in ("initial_layout", "initial_model_sha256", "initial_state_sha256", "initial_robot_sha256"):
        if left[key] != right[key]:
            raise RuntimeError(f"Instruction changed the paired initial {key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1600000000)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    metadata = default_metadata()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(metadata=metadata, horizon=HORIZON, minimum_hold_steps=HOLD_STEPS,
                  displacement_threshold_m=DISTURBANCE_LIMIT, pairs=[])
    env = make_environment(metadata, seed=args.seed, render=False)
    try:
        for seed in range(args.seed, args.seed + args.pairs):
            pair = [rollout(env, seed, shape)[0] for shape in env.shape_set]
            verify_pair(pair)
            report["pairs"].append(pair)
            print(json.dumps(pair), flush=True)
    finally:
        env.close()

    selected = next((pair for pair in report["pairs"] if all(result["joint_success"] for result in pair)), None)
    report["video_pair"] = None
    (args.output / "expert-report.json").write_text(json.dumps(report, indent=2) + "\n")
    if selected is None:
        raise RuntimeError("No pair achieved both instructions and kept the distractor still")
    env = make_environment(metadata, seed=selected[0]["seed"])
    try:
        rendered = []
        for original in selected:
            shape = original["instruction"]
            result, frames = rollout(env, original["seed"], shape, record=True)
            if any(result[key] != original[key] for key in ("initial_state_sha256", "initial_model_sha256")) or not result["joint_success"]:
                raise RuntimeError(f"Rendering changed scene or outcome for instruction {shape}")
            video = args.output / f"push-{shape}.mp4"
            imageio.mimsave(video, frames, fps=20, macro_block_size=1, ffmpeg_params=["-movflags", "+faststart"])
            result["video"] = video.name
            rendered.append(result)
        verify_pair(rendered)
        if rendered[0]["initial_rgb_sha256"] != rendered[1]["initial_rgb_sha256"]:
            raise RuntimeError("Instruction changed the initial camera frames")
        report["video_pair"] = rendered
        (args.output / "expert-report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
