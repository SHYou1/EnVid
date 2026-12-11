"""Load EnVid and DiffLoss generator weights from native and historical checkpoints."""

import argparse
from pathlib import Path

import torch

from .model import EnVid, ModelConfig


def _legacy_config(args):
    if not isinstance(args, argparse.Namespace):
        raise ValueError("Expected a native model_config or historical checkpoint args")
    loss_type = getattr(args, "loss_type", None)
    if loss_type not in {"diffusion", "energy_hybrid", "energy_dist"}:
        raise ValueError(f"Unsupported legacy loss_type {loss_type!r}")
    if getattr(args, "model", None) != "videomar" or getattr(args, "vae_type", None) != "hunyuan15":
        raise ValueError("Expected the VideoMAR backbone and HunyuanVideo 1.5 VAE")
    if loss_type == "diffusion":
        head = dict(variant="diffloss", diffusion_width=args.diffloss_w,
                    diffusion_depth=args.diffloss_d, diffusion_batch_mul=args.diffusion_batch_mul,
                    denoising_steps=args.num_sampling_steps)
    else:
        head = dict(noise_size=args.noise_size, energy_layers=args.energy_mlp_layers,
                    num_model_samples=args.num_model_samples, score_batch_mul=args.score_batch_mul,
                    n_y=args.n_y, beta=args.beta, train_temperature=args.train_temperature)
    return ModelConfig(
        latent_frames=(args.num_frames - 1) // args.vae_tempotal_stride + 1,
        latent_channels=args.vae_embed_dim,
        latent_height=args.img_size_h // args.vae_spatial_stride,
        latent_width=args.img_size_w // args.vae_spatial_stride,
        patch_size=args.patch_size,
        mask_ratio_min=args.mask_ratio_min,
        label_drop_prob=args.label_drop_prob,
        # The historical DiffLoss checkpoint omits this setting.
        # Both models used a ±5 latent range during generation.
        latent_clip_range=getattr(args, "latent_clip_range", ModelConfig.latent_clip_range),
        **head,
    )


def check_caption_prefix(checkpoint, prefix_hash):
    recorded = checkpoint.get("prefix_sha256")
    if recorded is not None and prefix_hash is not None and recorded != prefix_hash:
        raise ValueError("Caption prefix differs from training. Supply the matching UTF-8 --prefix-file.")


def load_generator(path: Path, *, weights="ema", device="cpu", prefix_hash=None):
    """Return the eval-mode generator and its config. Missing weights are an error."""
    if weights not in {"raw", "ema"}:
        raise ValueError("weights must be 'raw' or 'ema'")
    # The historical snapshot stores its training options as argparse.Namespace.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check_caption_prefix(checkpoint, prefix_hash)
    if "model_config" in checkpoint:
        config = ModelConfig(**checkpoint["model_config"])
    else:
        config = _legacy_config(checkpoint.get("args"))
    state = checkpoint.get("model_ema" if weights == "ema" else "model")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint has no {weights.upper()} generator weights")
    # Construct shapes only; the snapshot supplies every parameter. This avoids
    # allocating and initializing a second full copy of the generator.
    with torch.device("meta"):
        model = EnVid(config)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval(), config
