import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from lift_common import add_instruction, build_model, losses, model_config, normalize_images


class Demonstrations:
    def __init__(self, path, split, device, limit=None, statistics=None, image_size=None):
        with h5py.File(path, "r") as dataset:
            self.metadata = json.loads(dataset.attrs["env_args"])
            self.size = int(dataset.attrs["size"])
            self.instruction = dataset.attrs.get("instruction")
            self.classes = self.metadata.get("instruction_classes", [])
            if bool(self.classes) != (self.instruction is not None):
                raise ValueError("Instruction-conditioned data requires a class label")
            names = json.loads(dataset.attrs["splits"])[split]
            if limit is not None:
                if not 1 <= limit <= len(names):
                    raise ValueError(f"Requested {limit} demos from a split with {len(names)} demos")
                names = names[:limit]
            self.names = names
            groups = [dataset[f"{split}/{name}"] for name in names]
            states = np.concatenate([group["state"][:] for group in groups])
            actions = np.concatenate([group["actions"][:] for group in groups])
            images = np.concatenate([group["images"][:] for group in groups])
            lengths = [len(group["actions"]) for group in groups]
        if image_size is not None and image_size != self.size:
            import cv2
            images = np.stack([np.stack([cv2.resize(camera, (image_size, image_size), interpolation=cv2.INTER_AREA)
                                        for camera in frame]) for frame in images])
            self.size = image_size
        if statistics is None:
            statistics = dict(state_mean=states.mean(0), state_std=np.maximum(states.std(0), 0.01),
                              action_mean=actions.mean(0), action_std=np.maximum(actions.std(0), 0.01))
        self.statistics = {key: np.asarray(value, dtype=np.float32) for key, value in statistics.items()}
        states = (states - self.statistics["state_mean"]) / self.statistics["state_std"]
        actions = (actions - self.statistics["action_mean"]) / self.statistics["action_std"]
        self.states = torch.tensor(states, device=device)
        if self.classes:
            self.states = add_instruction(self.states, self.instruction, self.classes)
        self.actions = torch.tensor(actions, device=device)
        # Keep the large image array in host RAM; only a sampled batch uses VRAM.
        self.images = torch.from_numpy(images).permute(0, 1, 4, 2, 3).contiguous()
        self.ends = torch.tensor(np.repeat(np.cumsum(lengths) - 1, lengths), device=device)

    def sample(self, batch_size, chunk_size, generator):
        indices = torch.randint(len(self.states), (batch_size,), device=self.states.device, generator=generator)
        future = indices[:, None] + torch.arange(chunk_size, device=indices.device)[None]
        padding = future > self.ends[indices, None]
        future = torch.minimum(future, self.ends[indices, None])
        images = self.images[indices.cpu()].to(indices.device)
        return self.states[indices], normalize_images(images), self.actions[future], padding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/lift_ph/images_50.hdf5")
    parser.add_argument("--output", default="outputs/act-lift-50")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--train-demos", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kl-weight", type=float, default=10)
    parser.add_argument("--resume")
    parser.add_argument("--initialize", help="Warm start weights on new data, with fresh optimizer and remapped normalization")
    parser.add_argument("--mixture-config", help="JSON domain replay/curriculum configuration")
    parser.add_argument("--backbone-learning-rate", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gpu-memory-gb", type=float, default=8)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--validation-batches", type=int, default=20)
    parser.add_argument("--validation-every", type=int, default=500)
    parser.add_argument("--best-metric", choices=["validation_loss", "inference_l1"], default="validation_loss")
    parser.add_argument("--image-size", type=int)
    args = parser.parse_args()
    if args.resume and args.initialize:
        raise ValueError("Use either resume or initialize, not both")
    if min(args.steps, args.batch_size, args.chunk_size) < 1:
        raise ValueError("Steps, batch size, and chunk size must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and not args.resume:
        raise FileExistsError("Use a new output directory or --resume")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    budget = int(args.gpu_memory_gb * 1024**3)
    if budget <= 0 or free < budget + 2 * 1024**3:
        raise RuntimeError("Insufficient free VRAM for the requested budget plus 2 GiB reserve")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    if args.mixture_config:
        from mixture_training import MixtureDemonstrations
        train = MixtureDemonstrations(args.mixture_config, "train", device, Demonstrations)
        valid = MixtureDemonstrations(args.mixture_config, "valid", device, Demonstrations, statistics=train.statistics)
    else:
        train = Demonstrations(args.data, "train", device, args.train_demos, image_size=args.image_size)
        valid = Demonstrations(args.data, "valid", device, statistics=train.statistics, image_size=args.image_size)
    classes = train.metadata.get("instruction_classes", [])
    config = model_config(args.chunk_size, classes)
    model = build_model(config).to(device)
    if args.initialize:
        from mixture_training import remap_normalization
        initialization = torch.load(args.initialize, map_location="cpu", weights_only=False)
        previous_config = initialization["config"]
        weights = initialization["model"]
        if classes and previous_config == model_config(args.chunk_size):
            # Zero instruction columns preserve the checkpoint's initial policy.
            for key in ("input_proj_robot_state.weight", "encoder_joint_proj.weight"):
                weights[key] = torch.nn.functional.pad(weights[key], (0, len(classes)))
        elif previous_config != config:
            raise ValueError("Initialization architecture mismatch")
        if initialization["size"] != train.size:
            raise ValueError("Initialization image size mismatch")
        model.load_state_dict(weights)
        model.eval()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            sample_state, sample_images, _, _ = train.sample(2, args.chunk_size, torch.Generator(device=device).manual_seed(777))
            old = {k: torch.as_tensor(v, device=device) for k, v in initialization["statistics"].items()}
            new = {k: torch.as_tensor(v, device=device) for k, v in train.statistics.items()}
            dim = len(new["state_mean"])
            raw_state = sample_state[:, :dim] * new["state_std"] + new["state_mean"]
            previous_input = torch.cat(((raw_state - old["state_mean"]) / old["state_std"],
                                        sample_state[:, dim:]), dim=-1)
            before = model(previous_input, sample_images, None)[0]
            before = before * old["action_std"] + old["action_mean"]
            remap_normalization(model, initialization["statistics"], train.statistics)
            after = model(sample_state, sample_images, None)[0] * new["action_std"] + new["action_mean"]
            error = float((before - after).abs().max())
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            if error > 2e-5:
                raise RuntimeError(f"Normalization remapping changed physical actions: {error}")
        (output / "initialization.json").write_text(json.dumps(dict(source=args.initialize,
            source_step=initialization["step"], maximum_physical_action_change=error, optimizer_reset=True), indent=2) + "\n")
        del initialization, weights, old, new, before, after, sample_state, sample_images, raw_state, previous_input
    optimizer = torch.optim.AdamW([
        {"params": [parameter for name, parameter in model.named_parameters() if "backbones" not in name]},
        {"params": [parameter for name, parameter in model.named_parameters() if "backbones" in name], "lr": 1e-5},
    ], lr=1e-4, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    validation_generator = torch.Generator(device=device)
    best = float("inf")
    best_step = 0
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["config"] != config or checkpoint["train_names"] != train.names:
            raise ValueError("Resume configuration or dataset mismatch")
        if args.mixture_config and checkpoint.get("mixture_spec") != train.spec:
            raise ValueError("Resume mixture/curriculum configuration mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        if args.steps < start_step:
            raise ValueError(f"Checkpoint is already at step {start_step}, beyond requested step {args.steps}")
        best = checkpoint["best_validation"]
        best_step = checkpoint.get("best_step", 0)
        generator.set_state(checkpoint["sampler_rng"].cpu())
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
        if "python_rng" in checkpoint:
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        optimizer.param_groups[0]["lr"] = args.learning_rate
        optimizer.param_groups[1]["lr"] = args.learning_rate * 0.1
    if args.backbone_learning_rate is not None:
        if args.backbone_learning_rate <= 0:
            raise ValueError("Backbone learning rate must be positive")
        optimizer.param_groups[1]["lr"] = args.backbone_learning_rate
    run = dict(arguments=vars(args), config=config, train_names=train.names, valid_names=valid.names,
               train_frames=len(train.states), valid_frames=len(valid.states), gpu=torch.cuda.get_device_name())
    if args.mixture_config:
        run["mixture_spec"] = train.spec
    (output / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    import swanlab
    import atexit
    atexit.register(swanlab.finish)
    os.environ.setdefault("SWANLAB_ROOT", str(Path(".swanlab").resolve()))
    tracker = swanlab.init(project="PJ7-PushT", experiment_name=output.name,
                           mode="offline", logdir=str(output / "swanlog"), config=run)
    (output / "tracking.json").write_text(json.dumps({"mode": "offline", "run_id": tracker.id,
                                                    "resume_parent": args.resume}) + "\n")
    base_lrs = (checkpoint["base_lrs"] if args.resume and args.learning_rate is None
                and "base_lrs" in checkpoint else [group["lr"] for group in optimizer.param_groups])
    started = time.monotonic()
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        if args.mixture_config:
            train.set_step(step)
        factor = min(1.0, step / max(1, args.warmup))
        if args.cosine:
            progress = max(0.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            factor *= 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * factor
        batch = train.sample(args.batch_size, args.chunk_size, generator)
        if args.augment:
            state, images, actions, padding = batch
            # Mild photometric changes preserve pixel geometry and action labels.
            gain = 0.9 + 0.2 * torch.rand((len(images), 2, 1, 1, 1), device=device)
            images = images * gain
            batch = state, images, actions, padding
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, reconstruction, divergence = losses(model, *batch, args.kl_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            record = dict(step=step, loss=loss.item(), l1=reconstruction.item(), kl=divergence.item(),
                          elapsed_seconds=time.monotonic() - started, lr=optimizer.param_groups[0]["lr"],
                          grad_norm=float(grad_norm), peak_gpu_gb=torch.cuda.max_memory_allocated() / 1024**3)
            if step == 1 or step % args.validation_every == 0 or step == args.steps:
                model.eval()
                validation_generator.manual_seed(1234)
                validation_losses = []
                inference_losses = []
                with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(1234)
                    for batch_index in range(args.validation_batches):
                        validation_batch = valid.sample(args.batch_size, args.chunk_size, validation_generator)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            validation_losses.append(losses(model, *validation_batch, args.kl_weight)[0].item())
                            state, images, actions, padding = validation_batch
                            predicted = model(state, images, None)[0]
                            mask = (~padding).unsqueeze(-1)
                            inference_losses.append((((predicted - actions).abs() * mask).sum()
                                                     / (mask.sum() * actions.shape[-1])).item())
                validation = float(np.mean(validation_losses))
                record["validation_loss"] = validation
                record["inference_l1"] = float(np.mean(inference_losses))
                selection_score = record[args.best_metric]
                improved = selection_score < best
                best = min(best, selection_score)
                checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  config=config, statistics={key: value.tolist() for key, value in train.statistics.items()},
                                  metadata=train.metadata, size=train.size, step=step, best_validation=best,
                                  train_names=train.names, valid_names=valid.names,
                                  sampler_rng=generator.get_state(), torch_rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state(), python_rng=random.getstate(),
                                  numpy_rng=np.random.get_state(), arguments=vars(args),
                                  base_lrs=base_lrs, best_step=step if improved else best_step)
                if args.mixture_config:
                    checkpoint["mixture_spec"] = train.spec
                temporary = output / "checkpoint.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / "last.pt")
                if improved:
                    best_step = step
                    torch.save(checkpoint, output / "best.tmp")
                    (output / "best.tmp").replace(output / "best.pt")
            print(json.dumps(record), flush=True)
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            swanlab.log(record, step=step)
    swanlab.finish()
    print(f"Training finished: {output}", flush=True)


if __name__ == "__main__":
    main()
