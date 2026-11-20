"""Domain-balanced demonstration replay and normalization-preserving warm start."""
import json
from pathlib import Path
import h5py
import numpy as np
import torch


def mixture_statistics(spec):
    moments = []
    for domain in spec["domains"]:
        with h5py.File(domain["path"], "r") as data:
            names = json.loads(data.attrs["splits"])["train"]
            if "train" in domain.get("limits", {}):
                names = names[:domain["limits"]["train"]]
            moments.append({key: np.concatenate([data[f"train/{name}/{key}"][:] for name in names]).astype(np.float64)
                            for key in ["state", "actions"]})
    weights = np.asarray(spec["statistics_weights"], dtype=float)
    assert len(weights) == len(moments) and np.all(weights > 0)
    weights /= weights.sum()
    result = {}
    for name, key in [("state", "state"), ("action", "actions")]:
        mean = sum(w * group[key].mean(0) for w, group in zip(weights, moments))
        second = sum(w * np.square(group[key]).mean(0) for w, group in zip(weights, moments))
        result[name + "_mean"] = mean.astype(np.float32)
        result[name + "_std"] = np.maximum(np.sqrt(np.maximum(second - mean**2, 0)), .01).astype(np.float32)
    return result


class MixtureDemonstrations:
    def __init__(self, config, split, device, dataset_class, statistics=None):
        self.spec = json.loads(Path(config).read_text())
        self.statistics = mixture_statistics(self.spec) if statistics is None else statistics
        self.datasets = [dataset_class(d["path"], split, device, limit=d.get("limits", {}).get(split), statistics=self.statistics)
                         for d in self.spec["domains"]]
        self.names = [d["name"] + "/" + name for d, data in zip(self.spec["domains"], self.datasets) for name in data.names]
        self.size = self.datasets[0].size
        assert all(d.size == self.size for d in self.datasets)
        self.metadata = self.datasets[0].metadata
        if any(d.classes != self.datasets[0].classes for d in self.datasets):
            raise ValueError("Mixed datasets must share the instruction vocabulary")
        self.states = torch.cat([d.states for d in self.datasets])
        self.split = split
        self.step = 0

    def set_step(self, step):
        self.step = step

    def sample(self, batch_size, chunk_size, generator):
        if self.split == "valid":
            weights = [1.] * len(self.datasets)
        else:
            phase = next(p for p in self.spec["phases"] if self.step <= p["until_step"])
            weights = phase["weights"]
        weights = torch.tensor(weights, device=self.states.device, dtype=torch.float32)
        assert len(weights) == len(self.datasets) and (weights >= 0).all() and weights.sum() > 0
        if self.spec.get("balanced_batches"):
            if batch_size % len(self.datasets) or not torch.all(weights == weights[0]):
                raise ValueError("Balanced batches require equal weights and batch size divisible by domain count")
            counts = [batch_size // len(self.datasets)] * len(self.datasets)
        else:
            domains = torch.multinomial(weights, batch_size, replacement=True, generator=generator)
            counts = torch.bincount(domains, minlength=len(self.datasets)).tolist()
        batches = [data.sample(count, chunk_size, generator)
                   for data, count in zip(self.datasets, counts) if count]
        permutation = torch.randperm(batch_size, device=self.states.device, generator=generator)
        return tuple(torch.cat([batch[i] for batch in batches])[permutation] for i in range(4))


@torch.no_grad()
def remap_normalization(model, old, new):
    """Preserve the physical-state -> physical-action function when stats change."""
    def adjust_input(layer, prefix):
        mean0 = torch.as_tensor(old[prefix + "_mean"], device=layer.weight.device, dtype=layer.weight.dtype)
        std0 = torch.as_tensor(old[prefix + "_std"], device=layer.weight.device, dtype=layer.weight.dtype)
        mean1 = torch.as_tensor(new[prefix + "_mean"], device=layer.weight.device, dtype=layer.weight.dtype)
        std1 = torch.as_tensor(new[prefix + "_std"], device=layer.weight.device, dtype=layer.weight.dtype)
        columns = layer.weight[:, :len(mean0)]
        weight = columns.clone()
        layer.bias.add_(weight @ ((mean1 - mean0) / std0))
        columns.mul_((std1 / std0)[None])
    adjust_input(model.input_proj_robot_state, "state")
    adjust_input(model.encoder_joint_proj, "state")
    adjust_input(model.encoder_action_proj, "action")
    layer = model.action_head
    std0 = torch.as_tensor(old["action_std"], device=layer.weight.device, dtype=layer.weight.dtype)
    std1 = torch.as_tensor(new["action_std"], device=layer.weight.device, dtype=layer.weight.dtype)
    shift = (torch.as_tensor(old["action_mean"], device=layer.weight.device, dtype=layer.weight.dtype)
             - torch.as_tensor(new["action_mean"], device=layer.weight.device, dtype=layer.weight.dtype)) / std1
    layer.weight.mul_((std0 / std1)[:, None])
    layer.bias.mul_(std0 / std1).add_(shift)
