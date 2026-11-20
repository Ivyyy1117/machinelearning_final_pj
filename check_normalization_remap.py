"""CPU regression: state encoder, action encoder, and physical action head."""
import copy
import json
import torch
from mixture_training import remap_normalization

torch.manual_seed(9)
model = torch.nn.Module()
model.input_proj_robot_state = torch.nn.Linear(9, 32)
model.encoder_joint_proj = torch.nn.Linear(9, 32)
model.encoder_action_proj = torch.nn.Linear(7, 32)
model.action_head = torch.nn.Linear(32, 7)
original = copy.deepcopy(model)
old, new = {}, {}
for prefix, size in [("state", 9), ("action", 7)]:
    old[prefix + "_mean"] = torch.randn(size)
    old[prefix + "_std"] = .1 + torch.rand(size)
    new[prefix + "_mean"] = 3 * torch.randn(size)
    new[prefix + "_std"] = .5 + 2 * torch.rand(size)
remap_normalization(model, old, new)
errors = {}
for name, prefix, size in [("input_proj_robot_state", "state", 9), ("encoder_joint_proj", "state", 9),
                           ("encoder_action_proj", "action", 7)]:
    raw = torch.randn(8, size)
    before = getattr(original, name)((raw - old[prefix + "_mean"]) / old[prefix + "_std"])
    after = getattr(model, name)((raw - new[prefix + "_mean"]) / new[prefix + "_std"])
    errors[name] = float((before - after).abs().max().detach())
    assert torch.allclose(before, after, atol=1e-5, rtol=1e-5), name
hidden = torch.randn(8, 32)
before = original.action_head(hidden) * old["action_std"] + old["action_mean"]
after = model.action_head(hidden) * new["action_std"] + new["action_mean"]
errors["physical_action_head"] = float((before - after).abs().max().detach())
assert torch.allclose(before, after, atol=1e-5, rtol=1e-5)
print(json.dumps(dict(passed=True, maximum_errors=errors)))
