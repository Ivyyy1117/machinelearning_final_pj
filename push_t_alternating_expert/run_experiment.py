import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import imageio.v2 as imageio

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lift_common import make_environment, render_images, synchronized_observation
from push_t_env import default_metadata

from expert import AlternatingPushTExpert


def write_summary(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def set_relative_yaw(environment, offset):
    yaw = environment.target_yaw - offset
    qpos = environment.sim.data.get_joint_qpos(environment.cube.joints[0]).copy()
    qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    environment.sim.data.set_joint_qpos(environment.cube.joints[0], qpos)
    environment.sim.forward()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=30000)
    parser.add_argument("--horizon", type=int, default=3000)
    parser.add_argument("--angle", type=float, default=np.pi/3)
    parser.add_argument(
        "--expert-config",
        type=Path,
        default=Path("configs/angle60_relaxed.json"),
        help="Policy configuration, relative to this script when not absolute.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-size", type=int, default=480)
    parser.add_argument("--offset-sign", type=int, choices=(-1, 1))
    args = parser.parse_args()
    if args.episodes < 1 or args.horizon < 1:
        parser.error("episodes and horizon must be positive")

    root = Path(__file__).resolve().parent
    expert_config = args.expert_config
    if not expert_config.is_absolute():
        expert_config = root / expert_config
    if not expert_config.is_file():
        parser.error(f"expert configuration does not exist: {expert_config}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir or root / "results" /"angle60"/ f"run-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    steps_path = output / "steps.jsonl"
    summary_path = output / "summary.json"
    metadata = default_metadata()
    metadata["env_kwargs"]["yaw_range"] = float(np.pi / 6)
    metadata["env_kwargs"]["initial_yaw_error"] = float(args.angle)
    environment = make_environment(metadata, seed=args.seed, render=True)
    environment.hard_reset = True
    episodes = []
    total_contact_steps = 0
    try:
        with steps_path.open("w", buffering=1) as steps_file:
            for episode_index in range(args.episodes):
                seed = args.seed + episode_index
                np.random.seed(seed)
                environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
                environment.unset_ep_meta()
                observation = environment.reset()
                offset_sign = (
                    args.offset_sign
                    if args.offset_sign is not None
                    else (1 if episode_index % 2 == 0 else -1)
                )
                offset = offset_sign * args.angle
                set_relative_yaw(environment, offset)
                observation = synchronized_observation(environment)
                expert = AlternatingPushTExpert(environment, config_path=expert_config)
                initial_metrics = environment.task_metrics()
                initial_state_hash = hashlib.sha256(
                    environment.sim.get_state().flatten().tobytes()
                ).hexdigest()
                initial_xml_hash = hashlib.sha256(
                    environment.sim.model.get_xml().encode()
                ).hexdigest()
                stable_steps = 0
                contact_steps = 0
                best_iou = initial_metrics["iou"]
                first_success_step = None
                failure_reason = "horizon_exhausted"
                video_writer = None
                if args.save_video:
                    video_writer = imageio.get_writer(
                        output / f"episode-seed{seed}.mp4",
                        fps=20,
                        macro_block_size=1,
                    )

                for step in range(args.horizon):
                    action = expert.action(observation)
                    observation, _, _, _ = environment.step(action)
                    observation = synchronized_observation(environment)
                    if video_writer is not None:
                        frame = np.concatenate(render_images(environment, args.video_size), axis=1)
                        video_writer.append_data(frame)
                    metrics = environment.task_metrics()
                    best_iou = max(best_iou, metrics["iou"])
                    contact = bool(environment.check_contact(
                        environment.cube, environment.robots[0].gripper["right"]
                    ))
                    contact_steps += int(contact)
                    successful_pose = (
                        metrics["iou"] >= environment.overlap_threshold
                        and metrics["upright"] and metrics["on_table"]
                    )
                    stable_steps = stable_steps + 1 if successful_pose else 0
                    if successful_pose and first_success_step is None:
                        first_success_step = step + 1
                    status = expert.status()
                    object_position = environment.sim.data.body_xpos[
                        environment.cube_body_id
                    ].copy()
                    object_rotation = environment.sim.data.body_xmat[
                        environment.cube_body_id
                    ].reshape(3, 3)
                    target_position = environment.sim.data.body_xpos[
                        environment.target_body_id
                    ].copy()
                    target_rotation = environment.sim.data.body_xmat[
                        environment.target_body_id
                    ].reshape(3, 3)
                    record = {
                        "episode": episode_index,
                        "seed": seed,
                        "step": step + 1,
                        "relative_yaw_offset_degrees": float(np.rad2deg(offset)),
                        "stage": status["stage"],
                        "phase": status["phase"],
                        "stroke_index": status["stroke_index"],
                        "candidate_index": status["candidate_index"],
                        "refining": status["refining"],
                        "last_attempt_failure": status["last_attempt_failure"],
                        "controller_failure_reason": status["failure_reason"],
                        "stroke_scale": status["stroke_scale"],
                        "last_stroke_result": status["last_stroke_result"],
                        "contact_xy": status["contact_xy"],
                        "push_end_xy": status["push_end_xy"],
                        "wrist_orientation_error_degrees": status[
                            "wrist_orientation_error_degrees"
                        ],
                        "wrist_variant": status["wrist_variant"],
                        "eef_position": observation["robot0_eef_pos"].tolist(),
                        "object_position": object_position.tolist(),
                        "object_yaw_degrees": float(np.rad2deg(np.arctan2(
                            object_rotation[1, 0], object_rotation[0, 0]
                        ))),
                        "target_position": target_position.tolist(),
                        "target_yaw_degrees": float(np.rad2deg(np.arctan2(
                            target_rotation[1, 0], target_rotation[0, 0]
                        ))),
                        "action": action.tolist(),
                        "metrics": metrics,
                        "contact": contact,
                        "stable_steps": stable_steps,
                    }
                    steps_file.write(json.dumps(record, separators=(",", ":")) + "\n")
                    if status["failure_reason"] is not None:
                        failure_reason = status["failure_reason"]
                        break
                    if not metrics["upright"]:
                        failure_reason = "object_not_upright"
                        break
                    if not metrics["on_table"]:
                        failure_reason = "object_off_table"
                        break
                    if stable_steps >= 20:
                        failure_reason = None
                        break

                success = stable_steps >= 20
                if video_writer is not None:
                    video_writer.close()
                result = {
                    "episode": episode_index,
                    "seed": seed,
                    "success": success,
                    "failure_reason": failure_reason,
                    "relative_yaw_offset_degrees": float(np.rad2deg(offset)),
                    "steps": step + 1,
                    "first_success_step": first_success_step,
                    "stable_steps": stable_steps,
                    "contact_steps": contact_steps,
                    "stroke_count": expert.stroke_index,
                    "best_iou": best_iou,
                    "initial_metrics": initial_metrics,
                    "final_metrics": environment.task_metrics(),
                    "initial_state_sha256": initial_state_hash,
                    "initial_model_sha256": initial_xml_hash,
                }
                total_contact_steps += contact_steps
                episodes.append(result)
                print(json.dumps(result), flush=True)
                write_summary(summary_path, {
                    "arguments": vars(args) | {
                        "expert_config": str(args.expert_config),
                        "output_dir": str(output),
                    },
                    "environment": metadata,
                    "expert_config": str(expert_config),
                    "expert": "alternating translation and stem-side rotation, measured after every stroke",
                    "success_definition": "IoU >= 0.85, upright, on table for 20 consecutive control steps",
                    "episodes": episodes,
                    "success_rate": float(np.mean([item["success"] for item in episodes])),
                    "total_contact_steps": total_contact_steps,
                })
    finally:
        environment.close()


if __name__ == "__main__":
    main()
