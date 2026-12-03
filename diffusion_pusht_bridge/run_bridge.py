"""Development rollout of the frozen official image Push-T diffusion policy."""
import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=95000, type=int)
    parser.add_argument("--pose", choices=["vision", "xy", "truth"], default="vision")
    parser.add_argument("--lift", action="store_true")
    parser.add_argument("--full-horizon", action="store_true", help="Continue the lift controller after success through step 300.")
    args = parser.parse_args()
    allowed = Path(os.environ["EXPERIMENT_ROOT"])
    output = args.output.resolve()
    if not output.is_relative_to(allowed.resolve()) or output.exists():
        raise ValueError("Choose a new output directory under chenzimeng")
    output.mkdir()
    import dill
    import hydra
    ck = torch.load(args.checkpoint, map_location="cpu", pickle_module=dill, weights_only=False)
    policy = hydra.utils.instantiate(ck["cfg"].policy)
    policy.load_state_dict(ck["state_dicts"]["ema_model"], strict=True)
    del ck
    policy.cuda().eval()
    sys.path.insert(0, str(Path(os.environ["PANDA_PROJECT"]) / "tools/pusht_transfer"))
    import bootstrap
    os.environ["NUMBA_CACHE_DIR"] = str(output / "numba")
    os.environ["MPLCONFIGDIR"] = str(output / "matplotlib")
    from adaptation import normalized_frame
    from arm_env import pixels, world, Z, CENTER, Rotation, mujoco
    import vision
    from plane_robot import PlaneScene
    scene = PlaneScene()
    try:
        scene.top.close()
        scene.top = mujoco.Renderer(scene.model, height=384, width=384)
        vision.NCAM = 384
        camera = scene.sim.model.camera_name2id("agentview")
        eye = np.array([.45, -.45, 1.55])
        z = eye - np.r_[CENTER, .815]
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1.], z)
        x /= np.linalg.norm(x)
        quat = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat()
        scene.model.cam_pos[camera] = eye
        scene.model.cam_quat[camera] = quat[[3, 0, 1, 2]]
        scene.model.cam_fovy[camera] = 45
        scene.reset(args.seed)
        perception = vision.Vision(scene)
        history = deque(maxlen=2)
        queue = deque()
        trace = []
        lift_xy = None
        streak = 0
        torch.manual_seed(args.seed)
        for step in range(300):
            if lift_xy is None:
                xy = pixels(scene.tip()[:2])
                if not queue or len(queue) == 1:
                    if args.pose == "truth":
                        bid = scene.env.cube_body_id
                        rot = scene.data.xmat[bid].reshape(3, 3)
                        estimate = (scene.data.xpos[bid, :2].copy(), np.arctan2(rot[1, 0], rot[0, 0]), 0.)
                    else:
                        estimate = perception.read()
                    if estimate is None:
                        history.clear()
                    else:
                        center, yaw, _ = estimate
                        if args.pose == "xy":
                            center = scene.data.xpos[scene.env.cube_body_id, :2].copy()
                        image = normalized_frame(pixels(center), -yaw, xy)
                        history.append((image.transpose(2, 0, 1) / 255., xy.copy()))
                if not queue:
                    if history:
                        if len(history) == 1:
                            history.append(history[0])
                        obs = {k: torch.tensor(np.stack(v)[None], device="cuda").float()
                               for k, v in zip(("image", "agent_pos"), zip(*history))}
                        with torch.inference_mode():
                            actions = policy.predict_action(obs)["action"][0].cpu().numpy()
                        if not np.isfinite(actions).all():
                            raise ValueError("Nonfinite diffusion output")
                        queue.extend(actions)
                    else:
                        queue.append(xy)
                command = np.r_[world(np.clip(queue.popleft(), 0, 512)), Z]
            else:
                command = np.r_[lift_xy, Z + .05]
            contacts = sum(scene.servo(command) for _ in range(2))
            m = scene.env.task_metrics()
            trace.append(dict(step=step, iou=float(m["iou"]), coverage=float(m["coverage"]),
                              valid=bool(m["on_table"] and m["upright"]), contacts=int(contacts)))
            ok = bool(m['on_table'] and m['upright'] and m['iou'] >= .85)
            streak = streak+1 if ok else 0
            z = float(scene.data.site_xpos[scene.site,2])
            trace[-1].update(eef_z=z,streak=streak,lifting=lift_xy is not None,success=bool(streak>=10 and z>=.895))
            if args.lift and not args.full_horizon and (trace[-1]['success'] or not trace[-1]['valid']):
                break
            if args.lift and ok and lift_xy is None:
                lift_xy = scene.tip()[:2].copy()
                queue.clear()
        (output / "trace.json").write_text(json.dumps(trace))
    finally:
        scene.close()


if __name__ == "__main__":
    main()
