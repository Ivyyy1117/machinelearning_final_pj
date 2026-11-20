"""Check aligned T/I demonstrations and independent dataset splits."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    out = parser.parse_args().dataset
    manifest = json.loads((out / "collection-complete.json").read_text())
    configuration = json.loads((out / "collection-config.json").read_text())
    shapes = configuration["metadata"]["env_kwargs"]["shape_set"]
    assert set(manifest["train"]).isdisjoint(manifest["valid"])
    coverage = {}
    frames = {}
    files = {}
    with ExitStack() as stack:
        views = {shape: stack.enter_context(h5py.File(out / f"{shape}.hdf5", "r")) for shape in shapes}
        for shape, view in views.items():
            assert view.attrs["instruction"] == shape and view.attrs["size"] == 160
            assert json.loads(view.attrs["env_args"]) == configuration["metadata"]
        for split, seeds in manifest.items():
            assert len(set(seeds)) == len(seeds) == configuration["splits"][split][0]
            names = [f"demo_{seed}" for seed in seeds]
            assert all(json.loads(view.attrs["splits"])[split] == names for view in views.values())
            coverage[split] = Counter()
            frames[split] = dict.fromkeys(shapes, 0)
            for seed, name in zip(seeds, names):
                groups = [views[shape][f"{split}/{name}"] for shape in shapes]
                reports = [json.loads(group.attrs["quality"]) for group in groups]
                for shape, group, report in zip(shapes, groups, reports):
                    count = report["steps"]
                    assert report["seed"] == seed and report["instruction"] == shape and report["joint_success"]
                    assert group["images"].shape == (count, 2, 160, 160, 3) and group["images"].dtype == np.uint8
                    assert group["state"].shape == (count, 9) and np.isfinite(group["state"][:]).all()
                    assert group["actions"].shape == (count, 7) and np.isfinite(group["actions"][:]).all()
                    actual_rgb = hashlib.sha256(group["images"][0].tobytes()).hexdigest()
                    assert actual_rgb == report["initial_rgb_sha256"]
                    frames[split][shape] += count
                first, second = reports
                keys = ("initial_layout", "initial_model_sha256", "initial_state_sha256", "initial_rgb_sha256")
                assert all(first[key] == second[key] for key in keys)
                assert np.array_equal(groups[0]["state"][0], groups[1]["state"][0])
                layout = first["initial_layout"][shapes[0]]
                coverage[split][(layout["object_position"][1] > 0, tuple(layout["color"]))] += 1
                shard = out / "pairs" / f"{seed}.hdf5"
                with shard.open("rb") as stream:
                    files[str(shard.relative_to(out))] = hashlib.file_digest(stream, "sha256").hexdigest()
            assert sorted(coverage[split].values()) == [len(seeds) // 4] * 4, f"Unbalanced color/position combinations in {split}"
    result = dict(paired_scenes={split: len(seeds) for split, seeds in manifest.items()},
                  frames=frames, color_position_combinations={k: len(v) for k, v in coverage.items()},
                  sha256=files)
    (out / "dataset-acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}))


if __name__ == "__main__":
    main()
