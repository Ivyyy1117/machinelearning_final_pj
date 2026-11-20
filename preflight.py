import importlib
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    required = [
        root / "third_party/act/detr/models/detr_vae.py",
        root / "third_party/robosuite/robosuite/__init__.py",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Clone fixed upstream sources first; missing: {missing}")
    text = required[0].read_text()
    if 'getattr(args, "action_dim", state_dim)' not in text:
        raise RuntimeError("ACT variable-dimension patch is not applied")
    modules = ["torch", "torchvision", "numpy", "mujoco", "h5py", "shapely", "robosuite"]
    versions = {}
    for name in modules:
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "unknown")
    import torch
    from lift_common import make_environment
    from push_t_env import default_metadata
    environment = make_environment(default_metadata(), seed=123)
    try:
        observation = environment.reset()
        metrics = environment.task_metrics()
        image = environment.sim.render(height=96, width=96, camera_name="agentview")
    finally:
        environment.close()
    print(json.dumps({
        "python": sys.version,
        "versions": versions,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "observation_keys": sorted(observation),
        "initial_metrics": metrics,
        "render_shape": list(image.shape),
    }, indent=2))


if __name__ == "__main__":
    main()
