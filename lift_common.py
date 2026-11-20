import copy
import json
from types import SimpleNamespace

import numpy as np
import torch

CAMERAS = ["agentview", "robot0_eye_in_hand"]
STATE_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]


def make_environment(metadata, seed=None, *, render=True):
    import robosuite

    if metadata["env_name"] == "PandaPushT":
        import push_t_env
    elif metadata["env_name"] == "PandaPushTRandom":
        import push_t_random_env
    elif metadata["env_name"] == "ShapeMixPush":
        import shape_mix_env
    elif metadata["env_name"] == "ShapeInstructionPush":
        import shape_instruction_env

    options = copy.deepcopy(metadata["env_kwargs"])
    options.update(has_renderer=False, has_offscreen_renderer=render,
                   use_camera_obs=False, hard_reset=False, ignore_done=True)
    if seed is not None:
        options["seed"] = seed
    return robosuite.make(metadata["env_name"], **options)


def restore_demo(environment, demo):
    environment.set_ep_meta(json.loads(demo.attrs.get("ep_meta", "{}")))
    environment.reset()
    environment.reset_from_xml_string(environment.edit_model_xml(demo.attrs["model_file"]))
    environment.sim.reset()
    environment.sim.set_state_from_flattened(demo["states"][0])
    environment.sim.forward()
    return environment._get_observations(force_update=True)


def render_images(environment, size):
    return np.stack([
        environment.sim.render(height=size, width=size, camera_name=camera)[::-1]
        for camera in CAMERAS
    ])


def robot_state(observation):
    return np.concatenate([observation[key] for key in STATE_KEYS], axis=-1).astype(np.float32)


def synchronized_observation(environment):
    # mj_step advances qpos after computing some derived site/body quantities.
    # Refresh them before pairing RGB, robot state, and an expert action.
    environment.sim.forward()
    return environment._get_observations(force_update=True)


def model_config(chunk_size, instruction_classes=()):
    config = dict(state_dim=9, action_dim=7, num_queries=chunk_size,
                camera_names=CAMERAS, backbone="resnet18", lr_backbone=1e-5,
                masks=False, dilation=False, position_embedding="sine",
                hidden_dim=256, dropout=0.1, nheads=8, dim_feedforward=1024,
                enc_layers=4, dec_layers=4, pre_norm=False)
    if instruction_classes:
        config["instruction_classes"] = list(instruction_classes)
        config["state_dim"] += len(instruction_classes)
    return config


def add_instruction(state, instruction, classes):
    label = classes.index(instruction)
    one_hot = state.new_zeros((*state.shape[:-1], len(classes)))
    one_hot[..., label] = 1
    return torch.cat((state, one_hot), dim=-1)


def build_model(config):
    from detr.models.detr_vae import build

    return build(SimpleNamespace(**config))


def normalize_images(images):
    images = images.float().div(255)
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
    return (images - mean) / std


def losses(model, states, images, actions, padding, kl_weight):
    predicted, _, (mean, logvar) = model(states, images, None, actions, padding)
    valid = (~padding).unsqueeze(-1)
    reconstruction = ((predicted - actions).abs() * valid).sum() / (valid.sum() * actions.shape[-1])
    divergence = (-0.5 * (1 + logvar - mean.square() - logvar.exp())).sum(-1).mean()
    return reconstruction + kl_weight * divergence, reconstruction, divergence
