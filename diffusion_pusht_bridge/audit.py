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
        video = None
        if args.seed in (96002, 96006):
            import cv2
            video = cv2.VideoWriter(str(output/'physical.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (384,384))
            assert video.isOpened()
        torch.manual_seed(args.seed)
        for step in range(300):
            xy = pixels(scene.tip()[:2])
            vis = {}
            pre_iou = float(scene.env.task_metrics()['iou'])
            if not queue or len(queue) == 1:
                estimate = perception.read()
                vis['seen'] = estimate is not None
                if estimate is not None:
                    bid = scene.env.cube_body_id
                    actual = scene.data.xpos[bid,:2]
                    rot = scene.data.xmat[bid].reshape(3,3)
                    dyaw = estimate[1] - np.arctan2(rot[1,0],rot[0,0])
                    vis.update(pos_mm=float(np.linalg.norm(estimate[0]-actual)*1000), yaw_deg=float(abs(np.rad2deg(np.arctan2(np.sin(dyaw),np.cos(dyaw))))))
                if estimate is None:
                    history.clear()
                else:
                    center, yaw, _ = estimate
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
            raw = queue.popleft()
            command = np.r_[world(np.clip(raw, 0, 512)), Z]
            travel = float(np.linalg.norm(command[:2]-scene.tip()[:2])*1000)
            contacts = sum(scene.servo(command) for _ in range(2))
            m = scene.env.task_metrics()
            tip = scene.tip()
            if video is not None:
                scene.top.update_scene(scene.data, camera='agentview')
                frame=cv2.cvtColor(scene.top.render(),cv2.COLOR_RGB2BGR)
                cv2.putText(frame,f'{args.seed}  step {step}  IoU {m["iou"]:.3f}',(5,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
                video.write(frame)
            trace.append(dict(step=step, **vis, pre_iou=pre_iou, travel_mm=travel, clip=bool(np.any(raw!=np.clip(raw,0,512))), xy_mm=float(np.linalg.norm(command[:2]-tip[:2])*1000), z_mm=float(abs(command[2]-tip[2])*1000), iou=float(m["iou"]), coverage=float(m["coverage"]),
                              valid=bool(m["on_table"] and m["upright"]), contacts=int(contacts)))
        if video is not None:
            video.release()
        (output / "trace.json").write_text(json.dumps(trace))
    finally:
        scene.close()


if __name__ == "__main__":
    main()
