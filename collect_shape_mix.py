import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from lift_common import CAMERAS, STATE_KEYS, make_environment, render_images, robot_state
from shape_mix_env import default_metadata
from push_t_expert import PushTExpert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/shape_mix/images_90.hdf5")
    parser.add_argument("--train-demos", type=int, default=90)
    parser.add_argument("--valid-demos", type=int, default=18)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=250)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_directory = Path("outputs/shape_mix")
    output_directory.mkdir(parents=True, exist_ok=True)
    metadata = default_metadata()
    environment = make_environment(metadata, seed=100)
    environment.hard_reset = True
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
            for split, count, base_seed in [("train", args.train_demos, 100), ("valid", args.valid_demos, 10000)]:
                attempt = 0
                while len(splits[split]) < count:
                    if attempt >= count * 10:
                        raise RuntimeError("Too many failed demonstrations; inspect the expert")
                    seed = base_seed + attempt
                    attempt += 1
                    environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
                    observation = environment.reset()
                    expert = PushTExpert(environment)
                    initial_xml = environment.sim.model.get_xml()
                    initial_metrics = environment.task_metrics()
                    frames, states, actions, simulator_states, metrics = [], [], [], [], []
                    contact_steps = 0
                    stable_steps = 0
                    for step in range(args.horizon):
                        action = expert.action(observation)
                        frames.append(render_images(environment, args.size))
                        states.append(robot_state(observation))
                        actions.append(action)
                        simulator_states.append(environment.sim.get_state().flatten())
                        observation, _, _, _ = environment.step(action)
                        current_metrics = environment.task_metrics()
                        metrics.append(current_metrics)
                        stable_steps = stable_steps + 1 if environment._check_success() else 0
                        if environment.check_contact(environment.cube, environment.robots[0].gripper["right"]):
                            contact_steps += 1
                        if expert.hold_steps >= 20:
                            break
                    success = stable_steps >= 20 and contact_steps > 0 and initial_metrics["iou"] < 0.1
                    result = dict(split=split, seed=seed, success=success, steps=len(actions),
                                  contact_steps=contact_steps, initial_metrics=initial_metrics,
                                  final_metrics=metrics[-1], stable_steps=stable_steps)
                    attempts.append(result)
                    print(json.dumps(result), flush=True)
                    if not success:
                        continue
                    name = f"demo_{seed}"
                    splits[split].append(name)
                    group = output.create_group(f"{split}/{name}")
                    group.create_dataset("images", data=np.stack(frames), compression="lzf")
                    group.create_dataset("state", data=np.stack(states).astype(np.float32))
                    group.create_dataset("actions", data=np.stack(actions).astype(np.float32))
                    group.create_dataset("simulator_states", data=np.stack(simulator_states))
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
    shape_counts = {
        split: {shape: sum(item["split"] == split and item["success"] and
                           item["initial_metrics"]["shape"] == shape for item in attempts)
                for shape in metadata["env_kwargs"]["shape_set"]}
        for split in splits
    }
    report = dict(metadata=metadata, arguments=vars(args), splits=splits,
                  shape_counts=shape_counts, attempts=attempts,
                  expert_source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                        for name in ["shape_mix_env.py", "push_t_expert.py"]},
                  elapsed_seconds=time.monotonic() - started,
                  data_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    (output_directory / "data-preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
