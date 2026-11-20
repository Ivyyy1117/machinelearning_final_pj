import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from lift_common import CAMERAS, STATE_KEYS, make_environment, render_images, restore_demo, robot_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/lift_ph/low_dim_v15.hdf5")
    parser.add_argument("--output", default="data/lift_ph/images_50.hdf5")
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--train-demos", type=int, default=50)
    parser.add_argument("--valid-demos", type=int, default=10)
    parser.add_argument("--size", type=int, default=84)
    args = parser.parse_args()
    if min(args.train_demos, args.valid_demos, args.size) < 1:
        raise ValueError("Demo counts and image size must be positive")
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial.hdf5")
    started = time.monotonic()
    with h5py.File(args.source, "r") as source:
        metadata = json.loads(source["data"].attrs["env_args"])
        generator = np.random.default_rng(42)
        splits = {}
        for split, count in [("train", args.train_demos), ("valid", args.valid_demos)]:
            available = sorted(name.decode() for name in source[f"mask/{split}"][:])
            if count > len(available):
                raise ValueError(f"Not enough {split} demos")
            splits[split] = generator.permutation(available)[:count].tolist()
        assert not set(splits["train"]) & set(splits["valid"])
        environment = make_environment(metadata)
        replay_results = []
        try:
            with h5py.File(temporary, "w") as output:
                output.attrs["env_args"] = json.dumps(metadata)
                output.attrs["cameras"] = json.dumps(CAMERAS)
                output.attrs["state_keys"] = json.dumps(STATE_KEYS)
                output.attrs["size"] = args.size
                output.attrs["splits"] = json.dumps(splits)
                for split, names in splits.items():
                    for name in names:
                        demo = source[f"data/{name}"]
                        observation = restore_demo(environment, demo)
                        recorded_state = np.concatenate([demo[f"obs/{key}"][0] for key in STATE_KEYS])
                        state_error = float(np.max(np.abs(robot_state(observation) - recorded_state)))
                        if state_error > 1e-5:
                            raise RuntimeError(f"State mismatch in {name}: {state_error}")
                        frames = []
                        for state in demo["states"]:
                            environment.sim.set_state_from_flattened(state)
                            environment.sim.forward()
                            frames.append(render_images(environment, args.size))
                        if not environment._check_success():
                            raise RuntimeError(f"Unsuccessful source demonstration: {name}")
                        group = output.create_group(f"{split}/{name}")
                        group.create_dataset("images", data=np.stack(frames), compression="lzf")
                        group.create_dataset("state", data=np.concatenate([demo[f"obs/{key}"][:] for key in STATE_KEYS], axis=-1).astype(np.float32))
                        group.create_dataset("actions", data=demo["actions"][:].astype(np.float32))
                        if split == "train" and len(replay_results) < 3:
                            restore_demo(environment, demo)
                            video = []
                            for action in demo["actions"]:
                                video.append(np.concatenate(render_images(environment, args.size), axis=1))
                                environment.step(action)
                            success = bool(environment._check_success())
                            replay_results.append(dict(demo=name, success=success, state_error=state_error))
                            if not success:
                                raise RuntimeError(f"Action replay failed: {name}")
                            imageio.mimsave(args.report_dir / f"replay-{name}.mp4", video,
                                            fps=environment.control_freq, macro_block_size=1)
                        print(f"{split}/{name}: {len(frames)} frames", flush=True)
        finally:
            environment.close()
    temporary.rename(destination)
    summary = dict(source=args.source, source_url="https://huggingface.co/datasets/robomimic/robomimic_datasets/blob/main/v1.5/lift/ph/low_dim_v15.hdf5",
                   sha256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
                   output=str(destination), splits=splits, replay_checks=replay_results,
                   elapsed_seconds=time.monotonic() - started)
    (args.report_dir / "data-preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
