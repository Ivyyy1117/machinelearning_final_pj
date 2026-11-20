import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import robosuite

from lift_common import CAMERAS, make_environment, render_images, robot_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Use the exact environment metadata from a Lift HDF5")
    parser.add_argument("--output", type=Path, default=Path("outputs/lift-required"))
    args = parser.parse_args()
    metadata = {"env_name": "Lift", "env_kwargs": {"robots": "Panda", "control_freq": 20}}
    if args.source:
        import h5py

        with h5py.File(args.source, "r") as source:
            metadata = json.loads(source["data"].attrs["env_args"])
        if metadata["env_name"] != "Lift":
            raise ValueError("Expected Lift environment metadata")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    environment = make_environment(metadata, seed=123)
    environment.hard_reset = True
    try:
        reset_states = []
        reset_models = []
        positions = []
        for seed in (123, 123, 124):
            environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            observation = environment.reset()
            reset_states.append(environment.sim.get_state().flatten().copy())
            reset_models.append(hashlib.sha256(environment.sim.model.get_xml().encode()).hexdigest())
            positions.append(environment.sim.data.body_xpos[environment.cube_body_id].copy())
        if (not np.array_equal(reset_states[0], reset_states[1])
                or reset_models[0] != reset_models[1] or np.array_equal(positions[0], positions[2])):
            raise RuntimeError("Lift reset is not reproducible or does not vary with the seed")

        before = render_images(environment, 168)
        initial = robot_state(observation)
        low, high = environment.action_spec
        if low.shape != (7,) or initial.shape != (9,):
            raise RuntimeError("Unexpected Lift action or robot state shape")
        action = np.clip(np.array([0.4, 0, 0, 0, 0, 0, -1]), low, high)
        for _ in range(20):
            observation, _, _, _ = environment.step(action)
        after = render_images(environment, 168)
        delta = float(np.linalg.norm(robot_state(observation)[:3] - initial[:3]))
        if (before.shape != (len(CAMERAS), 168, 168, 3)
                or not np.all(before.reshape(len(CAMERAS), -1).std(axis=1) > 0)
                or np.array_equal(before[0], before[1])
                or not np.isfinite(delta) or delta < 1e-3 or np.array_equal(before, after)):
            raise RuntimeError("Lift camera or controller check failed")
    finally:
        environment.close()

    imageio.imwrite(output / "lift-smoke.png",
                    np.concatenate([np.concatenate(before, axis=1), np.concatenate(after, axis=1)]))
    report = dict(mujoco=mujoco.__version__, robosuite=robosuite.__version__,
                  metadata=metadata, metadata_source=str(args.source) if args.source else None,
                  camera_names=CAMERAS, camera_shape=list(before.shape), action_dim=7, state_dim=9,
                  control_steps=20, eef_displacement_m=delta, reset_seeds=[123, 123, 124],
                  reset_cube_positions_m=[point.tolist() for point in positions],
                  reset_state_sha256=[hashlib.sha256(state.tobytes()).hexdigest() for state in reset_states],
                  reset_model_sha256=reset_models)
    (output / "environment-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
