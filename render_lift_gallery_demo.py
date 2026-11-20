"""Render one official robomimic Lift demonstration for the video deck."""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from lift_common import make_environment, render_images, restore_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/lift_ph/low_dim_v15.hdf5")
    parser.add_argument("--output", default="outputs/lift_gallery/expert-demo.mp4")
    parser.add_argument("--size", type=int, default=96)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.source, "r") as dataset:
        metadata = json.loads(dataset["data"].attrs["env_args"])
        names = sorted(name.decode() for name in dataset["mask/train"][:])
        name = names[0]
        demo = dataset[f"data/{name}"]
        environment = make_environment(metadata)
        try:
            restore_demo(environment, demo)
            frames = []
            for action in demo["actions"]:
                frames.append(np.concatenate(render_images(environment, args.size), axis=1))
                environment.step(action)
            success = bool(environment._check_success())
        finally:
            environment.close()
    if not success:
        raise RuntimeError(f"Official Lift demonstration {name} did not replay successfully")
    imageio.mimsave(output, frames, fps=20, macro_block_size=1)
    print(json.dumps({"demo": name, "frames": len(frames), "success": success, "output": str(output)}))


if __name__ == "__main__":
    main()
