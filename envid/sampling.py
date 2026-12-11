"""Frame-by-frame generation with cosine masked-token reveals."""

import math

import torch
from torch import Tensor

from .diffusion_schedule import parse_denoising_steps
from .model import EnVid, ModelConfig, spatial_orders


def resolve_denoising_steps(config: ModelConfig, override: int | str | None) -> int | str | None:
    """Return the DiffLoss timestep grid selected by the checkpoint or caller."""
    if config.variant == "diffloss":
        return parse_denoising_steps(config.denoising_steps if override is None else override)
    if override is not None:
        raise ValueError("--denoising-steps applies only to a DiffLoss checkpoint")
    return None


@torch.inference_mode()
def sample_latents(model: EnVid, context: Tensor, text: Tensor, text_mask: Tensor, *,
                   steps: int = 64, cfg: float = 3., temperature: float = 1.,
                   temp_schedule: str = "constant", temp_min: float = 0.9,
                   denoising_steps: int | str | None = None) -> Tensor:
    """Complete an encoded context [B,T,C,H,W] and return the full scaled latent clip.

    The model must be in eval mode. Seed NumPy (reveal order) and PyTorch (head
    noise) to repeat a sample. Each sample owns its frame cache for this call.
    `steps` sets spatial reveals per frame. `denoising_steps` overrides the
    DiffLoss checkpoint's timestep grid within each reveal.
    """
    if model.training:
        raise ValueError("Call model.eval() before sampling to enable inference temperature")
    if steps < 1 or temp_schedule not in {"constant", "constant_low", "progressive"}:
        raise ValueError("Use positive steps and a constant, constant_low, or progressive temperature schedule")
    if context.ndim != 5 or not 1 <= context.shape[1] <= model.config.latent_frames:
        raise ValueError("Supply one or more conditioning frames within the configured clip length")
    if context.shape[0] != text.shape[0]:
        raise ValueError("Text and video batch sizes must match")
    denoising_steps = resolve_denoising_steps(model.config, denoising_steps)

    batch, given = context.shape[:2]
    spatial = model.spatial_tokens
    prefix = model.patchify(context)
    tokens = prefix.new_zeros(batch, model.config.latent_frames * spatial, model.token_dim)
    tokens[:, :given * spatial] = prefix
    conditional = model.project_text(text, text_mask)
    text = torch.cat((conditional, model.fake_latent.to(conditional.dtype).expand(batch, -1, -1)))
    text_mask = torch.cat((text_mask, text_mask))
    cache = [None] * len(model.decoder_blocks)

    def encode_frame(frame, masked, index, *, commit=False):
        return model.encode_tokens(
            torch.cat((frame, frame)), torch.cat((masked, masked)), text, text_mask,
            first_frame=index, frame_cache=cache, commit=commit
        )

    visible = torch.zeros(batch, spatial, dtype=torch.bool, device=context.device)
    for index in range(model.config.latent_frames):
        frame = tokens[:, index * spatial:(index + 1) * spatial]
        if index >= given:
            order = spatial_orders(batch, spatial, context.device)
            masked = torch.ones_like(visible)
            remaining = spatial
            frame_temperature = temperature
            if temp_schedule == "constant_low":
                frame_temperature = temp_min
            elif temp_schedule == "progressive":
                frame_temperature = temp_min + (temperature - temp_min) * 10. ** (given - index)

            for step in range(steps):
                ratio = math.cos(math.pi / 2 * (step + 1) / steps)
                next_count = max(1, min(remaining - 1, math.floor(spatial * ratio)))
                # Keep one token for the last reveal, including its guidance weight.
                next_mask = torch.zeros_like(masked).scatter_(1, order[:, -next_count:], True)
                reveal = masked if step + 1 == steps else masked ^ next_mask
                if step + 1 == steps or next_count < remaining:
                    hidden = encode_frame(frame, masked, index)
                    cond, uncond = hidden.chunk(2)
                    cond, uncond = cond[reveal], uncond[reveal]
                    # Keep the reference's one-element FP32 guidance tensor under autocast.
                    progress = cond.new_tensor([spatial - next_count], dtype=torch.float32)
                    strength = 1. + (cfg - 1.) * progress / spatial
                    if denoising_steps is not None:
                        # DiffLoss guides the predicted noise inside every reverse step.
                        z = torch.cat((cond, uncond))
                        samples = model.diffloss.sample(z, temperature=frame_temperature,
                                                        cfg=strength, steps=denoising_steps)
                        prediction = samples.chunk(2)[0]
                    else:
                        noise = torch.rand((len(cond), model.config.noise_size),
                                           device=cond.device, dtype=cond.dtype) - .5
                        guided = (uncond + strength * (cond - uncond)).to(cond.dtype)
                        prediction = model.energy_head.sample(guided, noise, frame_temperature)
                    prediction = prediction.to(frame.dtype)
                    if index > given:
                        prediction = prediction.clamp(-model.config.latent_clip_range, model.config.latent_clip_range)
                    frame[reveal] = prediction
                masked = next_mask
                remaining = next_count
        if index + 1 < model.config.latent_frames:
            encode_frame(frame, visible, index, commit=True)
    return model.unpatchify(tokens)
