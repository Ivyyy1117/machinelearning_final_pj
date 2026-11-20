import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from lift_common import CAMERAS, STATE_KEYS, make_environment, render_images, robot_state, synchronized_observation
from push_t_env import default_metadata
from push_t_expert import PushTExpert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/push_t/images_50.hdf5")
    parser.add_argument("--train-demos", type=int, default=50)
    parser.add_argument("--valid-demos", type=int, default=10)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--train-seed", type=int, default=100)
    parser.add_argument("--valid-seed", type=int, default=10000)
    parser.add_argument("--action-noise", type=float, default=0)
    parser.add_argument("--task", choices=["basic", "yaw60", "angle360", "wide360", "random360"], default="basic")
    parser.add_argument("--orientation-bins", type=int, default=1)
    parser.add_argument("--full-rotation-expert", action="store_true")
    parser.add_argument("--rollin-checkpoint", help="Execute this frozen policy before collecting expert recovery labels")
    parser.add_argument("--rollin-steps", default="60,90,120,160")
    parser.add_argument("--synchronize-observations", action="store_true")
    parser.add_argument("--metadata-file", help="Explicit single-shape environment metadata")
    parser.add_argument("--rollin-execute", type=int, default=1)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_directory = destination.parent / (destination.stem + "-previews")
    output_directory.mkdir(parents=True, exist_ok=True)
    metadata = default_metadata()
    if args.task == "yaw60":
        metadata["env_kwargs"]["yaw_range"] = float(np.pi / 3)
    elif args.task == "angle360":
        metadata["env_kwargs"]["yaw_range"] = float(np.pi)
    elif args.task in ["wide360", "random360"]:
        from push_t_random_env import default_metadata as random_metadata
        metadata = random_metadata()
        if args.task == "wide360":
            metadata["env_kwargs"]["clutter_count"] = 0
    if args.metadata_file:
        if args.task != "basic":
            raise ValueError("Use metadata-file with default basic task")
        metadata = json.loads(Path(args.metadata_file).read_text())
    if args.orientation_bins < 1:
        raise ValueError("orientation-bins must be positive")
    policy = None
    if args.rollin_checkpoint:
        import torch
        from lift_common import build_model, normalize_images
        torch.set_num_threads(2)
        free, total = torch.cuda.mem_get_info()
        budget = 2 * 1024**3
        if torch.cuda.device_count() != 1 or free < budget + 2 * 1024**3:
            raise RuntimeError("Recovery collection requires one GPU with 4 GiB free")
        torch.cuda.set_per_process_memory_fraction(budget / total)
        checkpoint = torch.load(args.rollin_checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["size"] != args.size:
            raise ValueError("Roll-in image size must match checkpoint")
        if not 1 <= args.rollin_execute <= checkpoint['config']['num_queries']:
            raise ValueError('Roll-in execute must fit action chunk')
        policy = build_model(checkpoint["config"]).cuda().eval()
        policy.load_state_dict(checkpoint["model"])
        statistics = {k: torch.as_tensor(v, device="cuda") for k, v in checkpoint["statistics"].items()}
        rollin_lengths = [int(s) for s in args.rollin_steps.split(",")]
        if not rollin_lengths or min(rollin_lengths) < 1:
            raise ValueError("rollin-steps must be positive")
        checkpoint_hash = hashlib.sha256()
        with Path(args.rollin_checkpoint).open("rb") as stream:
            while chunk := stream.read(8 * 1024**2):
                checkpoint_hash.update(chunk)
        del checkpoint
    environment = make_environment(metadata, seed=args.train_seed)
    splits = {"train": [], "valid": []}
    attempts = []
    started = time.monotonic()
    temporary = destination.with_suffix(".partial.hdf5")
    try:
        with h5py.File(temporary, "w") as output:
            output.attrs["env_args"] = json.dumps(metadata)
            output.attrs["cameras"] = json.dumps(CAMERAS)
            output.attrs["state_keys"] = json.dumps(STATE_KEYS)
            output.attrs["size"] = args.size
            output.attrs["source"] = "Locally generated physics-based scripted Panda demonstrations; not human data"
            output.attrs["collection_arguments"] = json.dumps(vars(args))
            for split, count, base_seed in [("train", args.train_demos, args.train_seed), ("valid", args.valid_demos, args.valid_seed)]:
                attempt = 0
                bins = np.zeros(args.orientation_bins, dtype=int)
                quotas = np.full(args.orientation_bins, count // args.orientation_bins)
                quotas[:count % args.orientation_bins] += 1
                while len(splits[split]) < count:
                    if attempt >= count * 50:
                        raise RuntimeError("Too many failed demonstrations; inspect the expert")
                    seed = base_seed + attempt
                    attempt += 1
                    environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
                    observation = environment.reset()
                    yaw_limit = float(metadata["env_kwargs"]["yaw_range"])
                    orientation_bin = min(args.orientation_bins - 1, int((environment.target_yaw + yaw_limit) / (2 * yaw_limit) * args.orientation_bins))
                    if bins[orientation_bin] >= quotas[orientation_bin]:
                        continue
                    expert = PushTExpert(environment, full_rotation=args.full_rotation_expert)
                    noise_rng = np.random.default_rng(seed + 500000)
                    initial_xml = environment.sim.model.get_xml()
                    initial_metrics = environment.task_metrics()
                    rollin_actions, rollin_states = [], []
                    if policy is not None:
                        # Only the subsequent expert actions are training labels.
                        # Save the policy prefix separately for provenance and replay.
                        for rollin_step in range(rollin_lengths[seed % len(rollin_lengths)]):
                            if args.synchronize_observations:
                                observation = synchronized_observation(environment)
                            rollin_states.append(environment.sim.get_state().flatten())
                            if rollin_step % args.rollin_execute == 0:
                                images = torch.from_numpy(render_images(environment, args.size).copy()).permute(0, 3, 1, 2).cuda()[None]
                                state = torch.from_numpy(robot_state(observation)).cuda()[None]
                                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                                    prediction = policy((state-statistics["state_mean"])/statistics["state_std"], normalize_images(images), None)[0][0].float()
                                chunk = (prediction * statistics["action_std"] + statistics["action_mean"]).cpu().numpy()
                            action = chunk[rollin_step % args.rollin_execute]
                            if not np.isfinite(action).all():
                                raise RuntimeError("Nonfinite roll-in action")
                            action = np.clip(action, *environment.action_spec)
                            rollin_actions.append(action)
                            observation, _, _, _ = environment.step(action)
                    if args.synchronize_observations:
                        observation = synchronized_observation(environment)
                    takeover_metrics = environment.task_metrics()
                    frames, states, actions, executed_actions, simulator_states, metrics = [], [], [], [], [], []
                    contact_steps = 0
                    stable_steps = 0
                    for step in range(args.horizon):
                        if args.synchronize_observations:
                            observation = synchronized_observation(environment)
                        action = expert.action(observation)
                        frames.append(render_images(environment, args.size))
                        states.append(robot_state(observation))
                        actions.append(action)
                        simulator_states.append(environment.sim.get_state().flatten())
                        executed = action.copy()
                        if split == "train" and args.action_noise > 0 and step > 30 and expert.phase != "release":
                            if noise_rng.random() < 0.2:
                                executed[:3] = np.clip(executed[:3] + noise_rng.normal(0, args.action_noise, 3), -0.5, 0.5)
                        observation, _, _, _ = environment.step(executed)
                        executed_actions.append(executed)
                        current_metrics = environment.task_metrics()
                        metrics.append(current_metrics)
                        stable_steps = stable_steps + 1 if environment._check_success() else 0
                        if environment.check_contact(environment.cube, environment.robots[0].gripper["right"]):
                            contact_steps += 1
                        if expert.hold_steps >= 20:
                            break
                    success = stable_steps >= 20 and contact_steps > 0 and initial_metrics["iou"] < 0.1
                    if policy is not None:
                        success = success and takeover_metrics["iou"] < 0.85 and takeover_metrics["upright"] and takeover_metrics["on_table"]
                    result = dict(split=split, seed=seed, success=success, steps=len(actions),
                                  target_yaw=float(environment.target_yaw), orientation_bin=orientation_bin,
                                  contact_steps=contact_steps, initial_metrics=initial_metrics,
                                  final_metrics=metrics[-1], stable_steps=stable_steps)
                    if policy is not None:
                        result.update(rollin_steps=len(rollin_actions), takeover_metrics=takeover_metrics,
                                      rollin_checkpoint_sha256=checkpoint_hash.hexdigest())
                    attempts.append(result)
                    print(json.dumps(result), flush=True)
                    if not success:
                        continue
                    bins[orientation_bin] += 1
                    name = f"demo_{seed}"
                    splits[split].append(name)
                    group = output.create_group(f"{split}/{name}")
                    group.create_dataset("images", data=np.stack(frames), compression="lzf")
                    group.create_dataset("state", data=np.stack(states).astype(np.float32))
                    group.create_dataset("actions", data=np.stack(actions).astype(np.float32))
                    group.create_dataset("executed_actions", data=np.stack(executed_actions).astype(np.float32))
                    group.create_dataset("simulator_states", data=np.stack(simulator_states))
                    if policy is not None:
                        group.create_dataset("rollin_actions", data=np.stack(rollin_actions))
                        group.create_dataset("rollin_simulator_states", data=np.stack(rollin_states))
                    group.attrs["model_file"] = initial_xml
                    group.attrs["seed"] = seed
                    group.attrs["quality"] = json.dumps(result)
                    if len(splits[split]) <= 2:
                        video = [np.concatenate(frame, axis=1) for frame in frames]
                        imageio.mimsave(output_directory / f"expert-{split}-{name}.mp4", video, fps=20)
            output.attrs["splits"] = json.dumps(splits)
    finally:
        environment.close()
    temporary.rename(destination)
    report = dict(metadata=metadata, arguments=vars(args), splits=splits, attempts=attempts,
                  expert_source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                        for name in ["push_t_env.py", "push_t_expert.py"]},
                  elapsed_seconds=time.monotonic() - started,
                  data_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    (output_directory / "data-preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
