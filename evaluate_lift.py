import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from lift_common import add_instruction, build_model, make_environment, normalize_images, render_images, robot_state, synchronized_observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/act-lift-50/best.pt")
    parser.add_argument("--output", default="outputs/act-lift-50/eval")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--hold-steps", type=int, default=5)
    parser.add_argument("--video-size", type=int)
    parser.add_argument("--gpu-memory-gb", type=float, default=8)
    parser.add_argument("--seeds-file", help="JSON list of distinct episode seeds")
    parser.add_argument("--task", choices=["checkpoint", "yaw60", "random360"], default="checkpoint")
    parser.add_argument("--metadata-file", help="Explicit environment for controlled diagnostic comparisons")
    parser.add_argument("--diagnostics", action="store_true", help="Record object, gripper and contact trajectories")
    parser.add_argument("--synchronize-observations", action="store_true")
    parser.add_argument("--instruction", help="Target shape for an instruction-conditioned checkpoint")
    args = parser.parse_args()
    if min(args.episodes, args.horizon, args.hold_steps) < 1:
        raise ValueError("Episodes, horizon, and hold steps must be positive")
    if args.video_size is not None and args.video_size < 1:
        raise ValueError("Video size must be positive")
    seeds = (json.loads(Path(args.seeds_file).read_text()) if args.seeds_file
             else list(range(args.seed, args.seed + args.episodes)))
    if (not isinstance(seeds, list) or len(seeds) != args.episodes
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Provide exactly --episodes distinct integer seeds in [0, 2**32)")
    output = Path(args.output)
    if (output / "results.json").exists():
        raise FileExistsError(f"Use a new evaluation directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    free, total = torch.cuda.mem_get_info()
    budget = int(args.gpu_memory_gb * 1024**3)
    if budget <= 0 or free < budget + 2 * 1024**3:
        raise RuntimeError("Insufficient free VRAM for budget plus 2 GiB reserve")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not 1 <= args.execute <= checkpoint["config"]["num_queries"]:
        raise ValueError("Execution length must be within the action chunk")
    classes = checkpoint["config"].get("instruction_classes", [])
    if classes and args.instruction not in classes:
        raise ValueError(f"Pass an instruction from {classes}")
    if args.instruction is not None:
        if not classes:
            raise ValueError("This checkpoint has no instruction input")
        from evaluate_shape_instruction_expert import DISTURBANCE_LIMIT
    model = build_model(checkpoint["config"]).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    statistics = {key: torch.tensor(value, device="cuda") for key, value in checkpoint["statistics"].items()}
    metadata = copy.deepcopy(checkpoint["metadata"])
    if args.task == "yaw60":
        if metadata["env_name"] != "PandaPushT":
            raise ValueError("yaw60 evaluation expects a PandaPushT checkpoint")
        metadata["env_kwargs"]["yaw_range"] = float(np.pi / 3)
    elif args.task == "random360":
        from push_t_random_env import default_metadata
        metadata = default_metadata()
    if args.metadata_file:
        if args.task != "checkpoint":
            raise ValueError("Use metadata-file with the default checkpoint task")
        metadata = json.loads(Path(args.metadata_file).read_text())
    checkpoint_hash = hashlib.sha256()
    with Path(args.checkpoint).open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            checkpoint_hash.update(chunk)
    environment = make_environment(metadata, seed=seeds[0])
    environment.hard_reset = True
    results = []
    started = time.monotonic()
    try:
        for episode, seed in enumerate(seeds):
            np.random.seed(seed)
            environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            environment.unset_ep_meta()
            observation = environment.reset()
            if args.instruction is not None:
                environment.set_instruction(args.instruction)
                observation = synchronized_observation(environment)
                origins = {s: environment.sim.data.body_xpos[i, :2].copy()
                           for s, i in environment.object_ids.items()}
                displacement = dict.fromkeys(origins, 0.0)
                first_moved = None
                initial_rgb_hash = None
            initial_state = environment.sim.get_state().flatten()
            initial_state_hash = hashlib.sha256(initial_state.tobytes()).hexdigest()
            initial_model_hash = hashlib.sha256(environment.sim.model.get_xml().encode()).hexdigest()
            initial_scene = None
            if hasattr(environment, "target_body_id"):
                target_rotation = environment.sim.data.body_xmat[environment.target_body_id].reshape(3, 3)
                initial_scene = dict(object_position=environment.sim.data.body_xpos[environment.cube_body_id].tolist(),
                    target_position=environment.sim.data.body_xpos[environment.target_body_id].tolist(),
                    target_yaw_radians=float(np.arctan2(target_rotation[1, 0], target_rotation[0, 0])))
            frames = []
            consecutive_success = 0
            first_success = None
            success = False
            task_metrics = []
            initial_metrics = environment.task_metrics() if hasattr(environment, "task_metrics") else None
            for step in range(args.horizon):
                if step % args.execute == 0:
                    if args.synchronize_observations:
                        observation = synchronized_observation(environment)
                    images = render_images(environment, checkpoint["size"])
                    if args.instruction is not None and step == 0:
                        initial_rgb_hash = hashlib.sha256(images.tobytes()).hexdigest()
                    if args.video_size is None:
                        frames.append(np.concatenate(images, axis=1))
                    state = torch.from_numpy(robot_state(observation)).cuda()[None]
                    state = (state - statistics["state_mean"]) / statistics["state_std"]
                    if classes:
                        state = add_instruction(state, args.instruction, classes)
                    images = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).cuda()[None]
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        prediction = model(state, normalize_images(images), None)[0][0].float()
                    actions = (prediction * statistics["action_std"] + statistics["action_mean"]).cpu().numpy()
                    if not np.isfinite(actions).all():
                        raise RuntimeError("Policy produced nonfinite actions")
                action = np.clip(actions[step % args.execute], *environment.action_spec)
                if args.video_size is not None:
                    frames.append(np.concatenate(render_images(environment, args.video_size), axis=1))
                observation, reward, done, info = environment.step(action)
                if args.instruction is not None:
                    environment.sim.forward()
                    for shape, body in environment.object_ids.items():
                        distance = float(np.linalg.norm(environment.sim.data.body_xpos[body, :2] - origins[shape]))
                        displacement[shape] = max(displacement[shape], distance)
                    if first_moved is None:
                        first_moved = [s for s, value in displacement.items() if value >= DISTURBANCE_LIMIT] or None
                achieved = bool(environment._check_success())
                if hasattr(environment, "task_metrics"):
                    metrics = environment.task_metrics()
                    if args.diagnostics:
                        metrics.update(object_position=environment.sim.data.body_xpos[environment.cube_body_id].tolist(),
                            eef_position=observation["robot0_eef_pos"].tolist(),
                            contact=bool(environment.check_contact(environment.cube, environment.robots[0].gripper["right"])))
                    task_metrics.append(metrics)
                if achieved and first_success is None:
                    first_success = step + 1
                consecutive_success = consecutive_success + 1 if achieved else 0
                if consecutive_success >= args.hold_steps:
                    success = True
                    break
            frames.append(np.concatenate(render_images(environment, args.video_size or checkpoint["size"]), axis=1))
            imageio.mimsave(output / f"episode-{episode:03d}.mp4", frames,
                            fps=environment.control_freq if args.video_size else environment.control_freq / args.execute,
                            macro_block_size=1)
            result = dict(episode=episode, seed=seed, success=success, initial_scene=initial_scene,
                          initial_state_sha256=initial_state_hash,
                          initial_model_sha256=initial_model_hash,
                          ever_success=first_success is not None, first_success_step=first_success, steps=step + 1)
            if args.instruction is not None:
                selection_correct = first_moved == [args.instruction]
                max_other_displacement = max(value for s, value in displacement.items() if s != args.instruction)
                result.update(instruction=args.instruction, initial_rgb_sha256=initial_rgb_hash,
                              first_moved=first_moved, selection_correct=selection_correct,
                              max_other_displacement_m=max_other_displacement,
                              joint_success=success and selection_correct and max_other_displacement < DISTURBANCE_LIMIT)
            results.append(result)
            if task_metrics:
                result.update(initial_metrics=initial_metrics, final_metrics=task_metrics[-1],
                              max_iou=max(metrics["iou"] for metrics in task_metrics),
                              max_coverage=max(metrics["coverage"] for metrics in task_metrics))
                (output / f"episode-{episode:03d}-metrics.json").write_text(json.dumps(task_metrics) + "\n")
            print(json.dumps(result), flush=True)
            summary = dict(checkpoint=args.checkpoint, training_step=checkpoint["step"],
                           checkpoint_sha256=checkpoint_hash.hexdigest(),
                           evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           arguments=vars(args), episode_seeds=seeds, evaluation_metadata=metadata,
                           training_metadata=checkpoint["metadata"],
                           success_definition=f"{metadata['env_name']} environment success for {args.hold_steps} consecutive control steps ({args.hold_steps / environment.control_freq}s)",
                           reset_protocol="seeded robosuite Generator, full scene reset per episode",
                           success_rate=float(np.mean([result["success"] for result in results])),
                           episodes=results, elapsed_seconds=time.monotonic() - started)
            if args.instruction is not None:
                summary.update(selection_rate=float(np.mean([r["selection_correct"] for r in results])),
                               joint_success_rate=float(np.mean([r["joint_success"] for r in results])),
                               disturbance_threshold_m=DISTURBANCE_LIMIT)
            (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        environment.close()


if __name__ == "__main__":
    main()
