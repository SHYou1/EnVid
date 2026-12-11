"""Train EnVid or the DiffLoss baseline from a CSV of captioned clips."""

import argparse
import json
import math
import os
import random
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from filelock import FileLock, Timeout
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .checkpoint import check_caption_prefix
from .data import VideoDataset
from .encoders import FrozenEncoders, prefix_checksum, read_caption_prefix
from .model import EnVid, ModelConfig


@dataclass
class TrainingConfig:
    """Defaults from the EnVid training run. The learning rate is absolute."""

    epochs: int = 60
    batch_size: int = 2
    lr: float = 1e-4
    min_lr: float = 0.0
    warmup_epochs: float = 2.0
    weight_decay: float = 0.02
    score_lr_scale: float = 0.25
    ema_rate: float = 0.999
    grad_clip: float = 1.0
    workers: int = 8
    seed: int = 1
    val_seed: int = 1234
    val_samples: int = 1024
    snapshot_every: int = 5
    log_every: int = 100

    def __post_init__(self):
        if not all(math.isfinite(value) for value in asdict(self).values()):
            raise ValueError("Training options must be finite")
        if min(self.epochs, self.batch_size, self.grad_clip, self.lr, self.score_lr_scale) <= 0:
            raise ValueError("epochs, batch size, clip norm, LR and head LR scale must be positive")
        if min(self.workers, self.val_samples, self.snapshot_every, self.log_every,
               self.weight_decay, self.warmup_epochs) < 0:
            raise ValueError("Counts, weight decay and warmup must be non-negative")
        if not (0 <= self.min_lr <= self.lr and 0 <= self.ema_rate < 1):
            raise ValueError("Require 0 <= min_lr <= lr and 0 <= ema_rate < 1")


def make_optimizer(model, cfg):
    no_decay, head, backbone = [], [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            # EnVid uses the base learning rate for energy-head biases and 1D parameters.
            if parameter.ndim == 1 or name.endswith(".bias") or name.startswith("diffloss."):
                no_decay.append(parameter)
            elif name.startswith("energy_head."):
                head.append(parameter)
            else:
                backbone.append(parameter)
    groups = [{"params": no_decay, "weight_decay": 0.0, "lr_scale": 1.0}]
    if head:
        groups.append({"params": head, "weight_decay": 0.0, "lr_scale": cfg.score_lr_scale})
    groups.append({"params": backbone, "weight_decay": cfg.weight_decay, "lr_scale": 1.0})
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


def adjust_lr(optimizer, epoch, cfg):
    if epoch < cfg.warmup_epochs:
        lr = cfg.lr * epoch / cfg.warmup_epochs
    else:
        progress = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1e-12)
        lr = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1)
    return lr


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def batch_loss(model, encoders, video, captions, device, dtype):
    with torch.no_grad():
        sample, mean, logvar = encoders.encode_video(video.to(device, non_blocking=True))
        text, text_mask = encoders.encode_text(list(captions))
        # Teacher-force a prefix, predict one later latent frame per batch.
        frame_index = random.randint(1, sample.shape[1] - 1)
    with torch.autocast(device.type, enabled=dtype == torch.bfloat16, dtype=torch.bfloat16):
        return model(sample, text, text_mask, mean, logvar, frame_index)


@torch.no_grad()
def update_ema(shadow, model, rate):
    for name, parameter in model.named_parameters():
        shadow[name].mul_(rate).add_(parameter, alpha=1 - rate)


def save_atomic(payload, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-",
                                     suffix=".tmp", delete=False) as file:
        tmp = Path(file.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def get_loaders(dataset, cfg, device, rank, world_size):
    val_size = min(cfg.val_samples, len(dataset) // 5)
    train_size = len(dataset) - val_size
    train_indices = range(train_size)
    val_indices = range(train_size, len(dataset))
    if hasattr(dataset, "subset"):
        train_set = dataset.subset(train_indices, retry=True)
        val_set = dataset.subset(val_indices, retry=True)
        if isinstance(train_set, VideoDataset):
            train_set.check_disjoint(val_set)
    else:
        train_set = Subset(dataset, train_indices)
        val_set = Subset(dataset, val_indices)
    sampler = DistributedSampler(train_set, world_size, rank, shuffle=True)
    loader = DataLoader(train_set, batch_size=cfg.batch_size, sampler=sampler,
                        num_workers=cfg.workers, pin_memory=device.type == "cuda", drop_last=True)
    if not len(loader):
        raise ValueError("No complete training batch. Supply more clips or lower --batch-size.")
    # The CSV tail is held out. Disjoint shards avoid duplicating val clips
    # when their count is not divisible by the number of processes.
    validation = Subset(val_set, range(rank, len(val_set), world_size))
    val_loader = DataLoader(validation, batch_size=cfg.batch_size, num_workers=min(4, cfg.workers),
                            pin_memory=device.type == "cuda")
    return loader, val_loader


@torch.no_grad()
def validation_loss(model, encoders, loader, device, dtype):
    model.eval()
    stats = torch.zeros(2, device=device, dtype=torch.float64)
    for video, captions in loader:
        loss = batch_loss(model, encoders, video, captions, device, dtype)
        stats[0] += loss.detach().double() * len(captions)
        stats[1] += len(captions)
    if dist.is_initialized():
        dist.all_reduce(stats)
    total, count = stats.tolist()
    if not math.isfinite(total):
        raise FloatingPointError("Non-finite validation loss")
    return total / count if count else None


def _check_output(out, resume):
    latest = out / "checkpoint-last.pth"
    if latest.exists():
        if resume is None or not latest.samefile(resume):
            raise FileExistsError(f"Existing run in {out}: resume from {latest} or use a new output directory.")
    elif (out / "metrics.jsonl").exists() or any(out.glob("checkpoint-ep[0-9]*.pth")):
        raise FileExistsError(f"Found previous training outputs in {out} without {latest.name}. "
                              "Use a new output directory.")


def train(args, device, rank, world_size):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Only rank zero writes files. All ranks must agree on whether to start.
        error = [None]
        if rank == 0:
            try:
                stack.enter_context(FileLock(out / ".envid-train.lock", timeout=0))
                _check_output(out, args.resume)
            except Timeout:
                error[0] = FileExistsError(f"Another process is already training in {out}.")
            except OSError as exc:
                error[0] = exc
        if world_size > 1:
            dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise error[0]
        _train(args, device, rank, world_size)


def _train(args, device, rank, world_size):
    out = args.output_dir
    latest = out / "checkpoint-last.pth"
    checkpoint = {}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if "training_config" not in checkpoint or "optimizer" not in checkpoint:
            raise ValueError("--resume requires a full checkpoint from envid.train")
    prefix = read_caption_prefix(args.prefix_file)
    prefix_hash = prefix_checksum(prefix)
    check_caption_prefix(checkpoint, prefix_hash)
    model_settings = dict(checkpoint.get("model_config", {}))
    if args.model_config:
        model_settings.update(json.loads(args.model_config.read_text()))
    if args.variant is not None:
        if "variant" in model_settings and model_settings["variant"] != args.variant:
            raise ValueError("--variant conflicts with the model configuration")
        model_settings["variant"] = args.variant
    model_cfg = ModelConfig(**model_settings)
    # Pre-variant native checkpoints omit fields added after the first release.
    if checkpoint and model_cfg != ModelConfig(**checkpoint["model_config"]):
        raise ValueError("Model configuration must match the checkpoint for resume")
    if model_cfg.latent_frames < 2:
        raise ValueError("Video training needs at least two latent frames")
    settings = {"batch_size": 4} if model_cfg.variant == "diffloss" else {}
    settings.update(checkpoint.get("training_config", {}))
    settings.update({k: v for k, v in vars(args).items() if k in TrainingConfig.__dataclass_fields__})
    cfg = TrainingConfig(**settings)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
             "auto": torch.bfloat16 if device.type == "cuda" else torch.float32}[args.dtype]
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA bfloat16 is unavailable on this device. Use --dtype float32.")

    seed_rng(cfg.seed + rank)
    dataset = VideoDataset(args.csv, args.video_root, frames=4 * (model_cfg.latent_frames - 1) + 1,
                           height=16 * model_cfg.latent_height, width=16 * model_cfg.latent_width)
    loader, val_loader = get_loaders(dataset, cfg, device, rank, world_size)
    start_epoch = checkpoint.get("epoch", -1) + 1
    if start_epoch >= cfg.epochs:
        raise ValueError(f"Next epoch is {start_epoch}. --epochs must exceed this 0-based index.")
    global_step = checkpoint.get("global_step", 0)
    encoders = FrozenEncoders(args.vae, args.text_encoder, device=device, dtype=dtype, prefix=prefix)
    model = EnVid(model_cfg).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)
    wrapped = model
    if world_size > 1:
        device_ids = [device.index] if device.type == "cuda" else None
        wrapped = DistributedDataParallel(model, device_ids=device_ids)
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and dtype == torch.bfloat16)
    if checkpoint:
        # Allow explicit CLI overrides for the new schedule and decay groups.
        original_groups = [(g["weight_decay"], g.get("lr_scale", 1)) for g in optimizer.param_groups]
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group, (decay, scale) in zip(optimizer.param_groups, original_groups):
            group.update(weight_decay=decay, lr_scale=scale)
        if scaler.is_enabled() and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
    shadow = {}
    if rank == 0:
        for name, parameter in model.named_parameters():
            if checkpoint:
                shadow[name] = checkpoint["model_ema"][name].to(parameter, copy=True)
            else:
                shadow[name] = parameter.detach().clone()
        print(f"train={len(loader.dataset)} val={len(dataset) - len(loader.dataset)} "
              f"batch/rank={cfg.batch_size} ranks={world_size} steps/epoch={len(loader)}", flush=True)
    del checkpoint

    for epoch in range(start_epoch, cfg.epochs):
        started = time.monotonic()
        # Each epoch has its own RNG streams, including DataLoader worker seeds.
        # Resuming an epoch boundary reproduces sampling under the same setup.
        seed_rng(cfg.seed + rank + epoch * world_size)
        loader.sampler.set_epoch(epoch)
        wrapped.train()
        total = 0.0
        for step, (video, captions) in enumerate(loader):
            lr = adjust_lr(optimizer, epoch + step / len(loader), cfg)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(wrapped, encoders, video, captions, device, dtype)
            reported = loss.detach().float().clone()
            if world_size > 1:
                dist.all_reduce(reported)
            value = reported.item() / world_size
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip,
                                           error_if_nonfinite=not scaler.is_enabled())
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                global_step += 1
                if rank == 0:
                    update_ema(shadow, model, cfg.ema_rate)
            total += value
            if rank == 0 and cfg.log_every and step % cfg.log_every == 0:
                print(f"epoch={epoch} batch={step}/{len(loader)} loss={value:.6g} lr={lr:.5g}", flush=True)

        seed_rng(cfg.val_seed)
        val_loss = validation_loss(model, encoders, val_loader, device, dtype)
        if rank == 0:
            # Buffers (if present) come from the current model. EMA tracks its parameters.
            snapshot = dict(model=model.state_dict(), model_ema={**model.state_dict(), **shadow},
                            model_config=asdict(model_cfg), epoch=epoch, prefix_sha256=prefix_hash)
            full = dict(snapshot, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        training_config=asdict(cfg), global_step=global_step)
            save_atomic(full, latest)
            if cfg.snapshot_every and (epoch % cfg.snapshot_every == 0 or epoch + 1 == cfg.epochs):
                save_atomic(snapshot, out / f"checkpoint-ep{epoch}.pth")
            record = dict(epoch=epoch, global_step=global_step, train_loss=total / len(loader),
                          val_loss=val_loss, seconds=round(time.monotonic() - started, 2))
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        if world_size > 1:
            dist.barrier()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="CSV with video and caption columns")
    parser.add_argument("--video-root", required=True, type=Path)
    parser.add_argument("--vae", required=True, help="HunyuanVideo-1.5 VAE path")
    parser.add_argument("--text-encoder", required=True, help="Qwen text encoder path")
    parser.add_argument("--prefix-file", type=Path, help="UTF-8 caption prefix (default: the release instruction)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path, help="Full checkpoint-last.pth from envid.train")
    parser.add_argument("--variant", choices=["envid", "diffloss"],
                        help="Training head. Defaults to EnVid for new runs and the saved head on resume.")
    parser.add_argument("--model-config", type=Path, help="JSON overrides for ModelConfig")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "auto"], default="auto",
                        help="auto selects bfloat16 on CUDA and float32 on CPU")
    for name, default in asdict(TrainingConfig()).items():
        default_help = "2 for EnVid, 4 for DiffLoss" if name == "batch_size" else str(default)
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=argparse.SUPPRESS,
                            help=f"Default {default_help}. Resuming uses the checkpoint value unless overridden.")
    args = parser.parse_args(argv)
    device_type = args.device
    if device_type == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if device_type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group("nccl" if device_type == "cuda" else "gloo")
    try:
        train(args, device, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
