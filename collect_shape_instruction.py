"""Collect both directions per layout, and resume from completed pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from evaluate_shape_instruction_expert import rollout, verify_pair
from lift_common import CAMERAS, STATE_KEYS, make_environment
from shape_instruction_env import default_metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=64)
    parser.add_argument("--valid-pairs", type=int, default=12)
    args = parser.parse_args()
    if any(not 4 <= quota <= 1000 or quota % 4 for quota in (args.train_pairs, args.valid_pairs)):
        parser.error("Each split requires a multiple of four pairs between 4 and 1000")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shards = out / "pairs"
    shards.mkdir(exist_ok=True)
    metadata = default_metadata()
    metadata["instruction_classes"] = ["t", "i", "l"]
    splits = {"train": (args.train_pairs, 1610000000), "valid": (args.valid_pairs, 1620000000)}
    configuration = dict(metadata=metadata, splits={k: list(v) for k, v in splits.items()}, size=160)
    configuration_file = out / "collection-config.json"
    if configuration_file.exists() and json.loads(configuration_file.read_text()) != configuration:
        raise ValueError("Existing collection configuration differs")
    configuration_file.write_text(json.dumps(configuration, indent=2) + "\n")
    env = make_environment(metadata, seed=splits["train"][1])
    accepted = {split: [] for split in splits}
    reference = env.shape_set[0]
    try:
        for split, (quota, first_seed) in splits.items():
            counts = Counter()
            for seed in range(first_seed, first_seed + 10 * quota):
                destination = shards / f"{seed}.hdf5"
                if destination.exists():
                    with h5py.File(destination, "r") as file:
                        layout = json.loads(file[reference].attrs["quality"])["initial_layout"][reference]
                    key = (layout["object_position"][1] > 0, layout["color"][2] > 0.5)
                else:
                    env.rng = np.random.default_rng(seed)
                    env.reset()
                    env.sim.forward()
                    body = env.object_ids[reference]
                    geom = env.object_geom_ids[reference][0]
                    key = (bool(env.sim.data.body_xpos[body, 1] > 0),
                           bool(env.sim.model.geom_rgba[geom, 2] > 0.5))
                if counts[key] >= quota // 4:
                    continue
                if not destination.exists():
                    pair = [rollout(env, seed, shape, collect=True) for shape in env.shape_set]
                    results = [result for result, _ in pair]
                    verify_pair(results)
                    layout = results[0]["initial_layout"][reference]
                    recorded_key = (layout["object_position"][1] > 0, layout["color"][2] > 0.5)
                    if recorded_key != key:
                        raise RuntimeError(f"Layout changed between preview and recording for seed {seed}")
                    if results[0]["initial_rgb_sha256"] != results[1]["initial_rgb_sha256"]:
                        raise RuntimeError(f"Initial camera frames differ for seed {seed}")
                    if not all(r["joint_success"] for r in results):
                        print(json.dumps(dict(split=split, rejected_seed=seed, results=results)), flush=True)
                        continue
                    temporary = destination.with_suffix(".partial")
                    with h5py.File(temporary, "w") as file:
                        for result, trajectory in pair:
                            group = file.create_group(result["instruction"])
                            group.attrs["quality"] = json.dumps(result)
                            for key, frames in trajectory.items():
                                group.create_dataset(key, data=np.stack(frames),
                                                     compression="lzf" if key == "images" else None)
                    temporary.replace(destination)
                    print(json.dumps(dict(split=split, accepted_seed=seed, pair=len(accepted[split]) + 1, quota=quota)), flush=True)
                accepted[split].append(seed)
                counts[key] += 1
                if len(accepted[split]) == quota:
                    break
            else:
                raise RuntimeError(f"Insufficient successful {split} pairs")
    finally:
        env.close()

    for shape in metadata["env_kwargs"]["shape_set"]:
        target = out / f"{shape}.hdf5"
        temporary = target.with_suffix(".partial")
        with h5py.File(temporary, "w") as file:
            file.attrs["env_args"] = json.dumps(metadata)
            file.attrs["size"] = 160
            file.attrs["instruction"] = shape
            file.attrs["cameras"] = json.dumps(CAMERAS)
            file.attrs["state_keys"] = json.dumps(STATE_KEYS)
            names = {split: [f"demo_{seed}" for seed in seeds] for split, seeds in accepted.items()}
            file.attrs["splits"] = json.dumps(names)
            for split, seeds in accepted.items():
                group = file.create_group(split)
                for seed in seeds:
                    group[f"demo_{seed}"] = h5py.ExternalLink(f"pairs/{seed}.hdf5", f"/{shape}")
        temporary.replace(target)
    manifest = out / "collection-complete.json"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(accepted, indent=2) + "\n")
    temporary.replace(manifest)


if __name__ == "__main__":
    main()
