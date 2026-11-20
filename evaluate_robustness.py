import argparse
import hashlib
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from lift_common import build_model, make_environment, normalize_images, render_images, robot_state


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
    parser.add_argument("--brightness", type=float, default=1.0)
    parser.add_argument("--noise-std", type=float, default=0.0,
                        help="Per-pixel Gaussian noise standard deviation in 0-255 units")
    parser.add_argument("--drop-camera", choices=["none", "agentview", "wrist"], default="none")
    args = parser.parse_args()
    if min(args.episodes, args.horizon, args.hold_steps) < 1:
        raise ValueError("Episodes, horizon, and hold steps must be positive")
    if args.video_size is not None and args.video_size < 1:
        raise ValueError("Video size must be positive")
    if args.brightness <= 0 or args.noise_std < 0:
        raise ValueError("Brightness must be positive and noise must be non-negative")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not 1 <= args.execute <= checkpoint["config"]["num_queries"]:
        raise ValueError("Execution length must be within the action chunk")
    model = build_model(checkpoint["config"]).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    statistics = {key: torch.tensor(value, device="cuda") for key, value in checkpoint["statistics"].items()}
    environment = make_environment(checkpoint["metadata"], seed=args.seed)
    environment.hard_reset = True
    results = []
    started = time.monotonic()
    try:
        for episode in range(args.episodes):
            np.random.seed(args.seed + episode)
            environment.rng.bit_generator.state = np.random.default_rng(args.seed + episode).bit_generator.state
            environment.unset_ep_meta()
            observation = environment.reset()
            initial_state = environment.sim.get_state().flatten()
            initial_state_hash = hashlib.sha256(initial_state.tobytes()).hexdigest()
            initial_model_hash = hashlib.sha256(environment.sim.model.get_xml().encode()).hexdigest()
            frames = []
            consecutive_success = 0
            first_success = None
            success = False
            task_metrics = []
            initial_metrics = environment.task_metrics() if hasattr(environment, "task_metrics") else None
            corruption_rng = np.random.default_rng(args.seed + episode + 900_000)
            for step in range(args.horizon):
                if step % args.execute == 0:
                    clean_images = render_images(environment, checkpoint["size"])
                    if args.video_size is None:
                        frames.append(np.concatenate(clean_images, axis=1))
                    images = clean_images.astype(np.float32) * args.brightness
                    if args.noise_std:
                        images += corruption_rng.normal(0, args.noise_std, size=images.shape)
                    if args.drop_camera == "agentview":
                        images[0] = 0
                    elif args.drop_camera == "wrist":
                        images[1] = 0
                    images = np.clip(images, 0, 255).astype(np.uint8)
                    state = torch.from_numpy(robot_state(observation)).cuda()[None]
                    state = (state - statistics["state_mean"]) / statistics["state_std"]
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
                achieved = bool(environment._check_success())
                if hasattr(environment, "task_metrics"):
                    task_metrics.append(environment.task_metrics())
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
            result = dict(episode=episode, seed=args.seed + episode, success=success,
                          initial_state_sha256=initial_state_hash,
                          initial_model_sha256=initial_model_hash,
                          ever_success=first_success is not None, first_success_step=first_success, steps=step + 1)
            results.append(result)
            if task_metrics:
                result.update(initial_metrics=initial_metrics, final_metrics=task_metrics[-1],
                              max_iou=max(metrics["iou"] for metrics in task_metrics),
                              max_coverage=max(metrics["coverage"] for metrics in task_metrics))
                (output / f"episode-{episode:03d}-metrics.json").write_text(json.dumps(task_metrics) + "\n")
            print(json.dumps(result), flush=True)
            summary = dict(checkpoint=args.checkpoint, training_step=checkpoint["step"],
                           arguments=vars(args),
                           success_definition=f"{checkpoint['metadata']['env_name']} environment success for {args.hold_steps} consecutive control steps ({args.hold_steps / environment.control_freq}s)",
                           reset_protocol="seeded robosuite Generator, full scene reset per episode",
                           success_rate=float(np.mean([result["success"] for result in results])),
                           episodes=results, elapsed_seconds=time.monotonic() - started)
            (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        environment.close()


if __name__ == "__main__":
    main()
