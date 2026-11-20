"""Combine disjoint collected shards without copying large image datasets."""
import argparse
import json
import os
from pathlib import Path
import h5py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("shards", nargs="+")
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    splits = {"train": [], "valid": []}
    seen_seeds = set()
    temporary = destination.with_suffix(".partial.hdf5")
    with h5py.File(temporary, "w") as out:
        for shard in args.shards:
            path = Path(shard).resolve()
            with h5py.File(path, "r") as source:
                if not len(splits["train"]):
                    for key, value in source.attrs.items():
                        out.attrs[key] = value
                assert source.attrs["env_args"] == out.attrs["env_args"]
                assert source.attrs["size"] == out.attrs["size"]
                for split, names in json.loads(source.attrs["splits"]).items():
                    for name in names:
                        seed = int(source[f"{split}/{name}"].attrs["seed"])
                        assert seed not in seen_seeds, f"Overlapping episode seed: {seed}"
                        seen_seeds.add(seed)
                        splits[split].append(name)
                        out[f"{split}/{name}"] = h5py.ExternalLink(os.path.relpath(path, destination.parent), f"/{split}/{name}")
        out.attrs["splits"] = json.dumps(splits)
        out.attrs["source_shards"] = json.dumps(args.shards)
    temporary.replace(destination)
    print(json.dumps({split: len(names) for split, names in splits.items()}))


if __name__ == "__main__":
    main()
