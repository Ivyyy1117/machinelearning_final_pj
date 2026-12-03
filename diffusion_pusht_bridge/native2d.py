from pathlib import Path
import os,sys,json
from collections import deque
import numpy as np
import torch

from diffusion_policy.env.pusht.pusht_image_env import PushTImageEnv
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely
import dill,hydra
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("checkpoint",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--full-horizon", action="store_true", help="Continue after first success to measure consecutive IoU hold steps.")
parser.add_argument("--lock-on-alignment", action="store_true", help="Hold the measured pusher XY after IoU reaches .85 and simulate all 300 steps.")
args=parser.parse_args()
assert args.output.resolve().is_relative_to(Path(os.environ["EXPERIMENT_ROOT"]).resolve()) and not args.output.exists()
cases=json.loads((Path(__file__).parent/"results/native2d_result.json").read_text(encoding="utf-8-sig"))
ck=torch.load(args.checkpoint,map_location='cpu',pickle_module=dill,weights_only=False)
model=hydra.utils.instantiate(ck['cfg'].policy)
model.load_state_dict(ck['state_dicts']['ema_model'])
del ck
model.cuda().eval()
results=[]
for case in cases:
 seed=case["seed"]
 agent=np.asarray(case["agent"]);origin=np.asarray(case["origin"]);yaw=case["yaw"]
 env=PushTImageEnv(legacy=False,render_size=96)
 env.reset_to_state=np.r_[agent,origin,yaw]
 obs=env.reset()
 err=max(np.linalg.norm(obs['agent_pos']-agent),np.linalg.norm(np.asarray(env.block.position)-origin))
 assert err<.01 and abs(env.block.angle-yaw)<1e-5 and np.allclose(env.goal_pose,[256,256,np.pi/4]),(seed,err)
 history=deque([obs,obs],maxlen=2);queue=deque();scores=[];done=False
 torch.manual_seed(seed)
 streak = longest = 0
 locked = None
 while len(scores)<300 and (args.full_horizon or args.lock_on_alignment or not done):
  if locked is None and not queue:
   x={k:torch.as_tensor(np.stack([v[k] for v in history])[None],device='cuda').float() for k in obs}
   with torch.inference_mode():queue.extend(model.predict_action(x)['action'][0].cpu().numpy())
  obs,_,done,_=env.step(locked if locked is not None else queue.popleft())
  history.append(obs)
  goal=pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose),env.block.shapes)
  block=pymunk_to_shapely(env.block,env.block.shapes)
  intersection = goal.intersection(block).area
  scores.append(intersection/goal.area)
  iou = intersection / goal.union(block).area
  if args.lock_on_alignment and locked is None and iou >= .85:
   locked = obs['agent_pos'].copy()
   queue.clear()
  streak = streak + 1 if iou >= .85 else 0
  longest = max(longest, streak)
 env.close()
 results.append(dict(seed=seed,success=max(scores)>.95,steps=len(scores),peak=max(scores),reset_error_px=float(err),max_hold=longest,final_iou=iou))
args.output.write_text(json.dumps(results,indent=2))
