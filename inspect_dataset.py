import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    path = Path(args.dataset)
    with h5py.File(path, "r") as dataset:
        splits = json.loads(dataset.attrs["splits"])
        report = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "metadata": json.loads(dataset.attrs["env_args"]),
            "cameras": json.loads(dataset.attrs["cameras"]),
            "state_keys": json.loads(dataset.attrs["state_keys"]),
            "image_size": int(dataset.attrs["size"]),
            "splits": {},
        }
        for split, names in splits.items():
            lengths = [len(dataset[f"{split}/{name}/actions"]) for name in names]
            first = dataset[f"{split}/{names[0]}"]
            report["splits"][split] = {
                "episodes": len(names),
                "frames": int(sum(lengths)),
                "length_min_mean_max": [min(lengths), float(np.mean(lengths)), max(lengths)],
                "image_shape": list(first["images"].shape),
                "state_shape": list(first["state"].shape),
                "action_shape": list(first["actions"].shape),
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
