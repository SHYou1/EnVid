"""EnVid's frame-causal masked transformer for scaled video VAE latents."""

from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np
import torch
from torch import Tensor, nn

from .attention import VideoBlock, frame_attention_mask
from .diffusion_schedule import parse_denoising_steps
from .diffloss import DiffLoss
from .energy import EnergyHead, initialize_linear, posterior_energy_loss


@dataclass(frozen=True)
class ModelConfig:
    """The defaults correspond to 25 RGB frames at 256 × 256 with HunyuanVideo 1.5."""

    latent_frames: int = 7
    latent_channels: int = 32
    latent_height: int = 16
    latent_width: int = 16
    patch_size: int = 1
    width: int = 1536
    depth: int = 36
    heads: int = 24
    text_dim: int = 1536
    text_length: int = 300
    mask_ratio_min: float = 0.7
    label_drop_prob: float = 0.1
    noise_size: int = 64
    energy_layers: int = 4
    num_model_samples: int = 2
    score_batch_mul: int = 2
    n_y: int = 32
    beta: float = 1.0
    train_temperature: float = 1.0
    latent_clip_range: float = 5.0
    variant: str = "envid"
    diffusion_width: int = 1280
    diffusion_depth: int = 3
    diffusion_batch_mul: int = 4
    denoising_steps: int | str = 100

    def __post_init__(self):
        if self.variant not in {"envid", "diffloss"}:
            raise ValueError("variant must be 'envid' or 'diffloss'")
        diffusion_sizes = (self.diffusion_width, self.diffusion_depth, self.diffusion_batch_mul)
        if any(type(size) is not int or size < 1 for size in diffusion_sizes):
            raise ValueError("Diffusion width, depth and batch multiplier must be positive integers")
        object.__setattr__(self, "denoising_steps", parse_denoising_steps(self.denoising_steps))
        sizes = (self.latent_frames, self.latent_channels, self.latent_height, self.latent_width,
                 self.patch_size, self.width, self.depth, self.heads, self.text_dim,
                 self.text_length, self.noise_size, self.energy_layers, self.score_batch_mul, self.n_y)
        if min(sizes) < 1 or self.num_model_samples < 2:
            raise ValueError("Dimensions and sample counts must be positive with at least two model draws")
        if self.width % (8 * self.heads):
            raise ValueError("Each head needs a multiple of eight channels for 3D rotary positions")
        if self.latent_height % self.patch_size or self.latent_width % self.patch_size:
            raise ValueError("Latent height and width must be divisible by patch_size")
        if not (0 <= self.mask_ratio_min <= 1 and 0 <= self.label_drop_prob <= 1):
            raise ValueError("Mask and label-drop probabilities must fall in [0, 1]")
        if self.beta <= 0 or self.latent_clip_range <= 0:
            raise ValueError("The energy exponent and clipping range must be positive")


def spatial_orders(batch: int, tokens: int, device: torch.device) -> Tensor:
    """Uniform reveal permutations, one per sample. The original sampler seeds NumPy."""
    return torch.from_numpy(np.stack([np.random.permutation(tokens) for _ in range(batch)])).to(device)


class EnVid(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.grid = (config.latent_frames, config.latent_height // config.patch_size,
                     config.latent_width // config.patch_size)
        self.spatial_tokens = self.grid[1] * self.grid[2]
        self.token_dim = config.latent_channels * config.patch_size ** 2

        self.context_embed = nn.Linear(config.text_dim, config.width)
        # Learned unconditional text embedding for caption dropout and classifier-free guidance.
        self.fake_latent = nn.Parameter(torch.empty(1, config.text_length, config.width))
        self.z_proj = nn.Linear(self.token_dim, config.width)
        self.mask_token = nn.Parameter(torch.empty(1, 1, config.width))
        self.decoder_blocks = nn.ModuleList(VideoBlock(config.width, config.heads) for _ in range(config.depth))
        self.decoder_norm = nn.LayerNorm(config.width, eps=1e-6)
        nn.init.normal_(self.fake_latent, std=.02)
        nn.init.normal_(self.mask_token, std=.02)
        self.apply(initialize_linear)
        if config.variant == "diffloss":
            self.diffloss = DiffLoss(self.token_dim, config.width,
                                     config.diffusion_depth, config.diffusion_width)
        else:
            self.energy_head = EnergyHead(config.width, self.token_dim, config.noise_size, config.energy_layers)

    def patchify(self, latents: Tensor) -> Tensor:
        """Map [B,T,C,H,W] to [B,T*rows*cols,C*p*p] in raster order."""
        cfg = self.config
        if latents.ndim != 5 or latents.shape[2:] != (cfg.latent_channels, cfg.latent_height, cfg.latent_width):
            raise ValueError("Expected [B,T,C,H,W] with the configured latent channels, height, and width")
        batch, frames, channels = latents.shape[:3]
        _, rows, cols = self.grid
        p = cfg.patch_size
        tiles = latents.reshape(batch, frames, channels, rows, p, cols, p)
        return tiles.permute(0, 1, 3, 5, 2, 4, 6).reshape(batch, frames * rows * cols, self.token_dim)

    def unpatchify(self, tokens: Tensor) -> Tensor:
        cfg = self.config
        _, rows, cols = self.grid
        batch, length, _ = tokens.shape
        frames = length // self.spatial_tokens
        p = cfg.patch_size
        tiles = tokens.reshape(batch, frames, rows, cols, cfg.latent_channels, p, p)
        return tiles.permute(0, 1, 4, 2, 5, 3, 6).reshape(
            batch, frames, cfg.latent_channels, cfg.latent_height, cfg.latent_width
        )

    def project_text(self, text: Tensor, text_mask: Tensor) -> Tensor:
        if text.ndim != 3 or text.shape[1:] != (self.config.text_length, self.config.text_dim):
            raise ValueError("Expected [B,text_length,text_dim] text embeddings")
        if text_mask.shape != text.shape[:2]:
            raise ValueError("Expected [B,text_length] text_mask")
        return self.context_embed(text)

    def encode_tokens(self, tokens: Tensor, hidden_mask: Tensor, text: Tensor, text_mask: Tensor,
                      *, first_frame: int = 0, frame_cache: list | None = None, commit: bool = False) -> Tensor:
        """Encode a prefix in parallel, or one frame against per-layer cached keys and values."""
        x = self.z_proj(tokens)
        x = torch.where(hidden_mask[..., None], self.mask_token.expand_as(x).to(x.dtype), x)
        frames = tokens.shape[1] // self.spatial_tokens
        frame_mask = frame_attention_mask(frames, self.spatial_tokens, x.device) if frames > 1 else None
        cross_mask = text_mask[:, None, None, :].bool()
        for i, block in enumerate(self.decoder_blocks):
            previous = None if frame_cache is None else frame_cache[i]
            x, kv = block(x, text, cross_mask, self.grid, first_frame, frame_mask, previous)
            if commit:
                frame_cache[i] = kv
        return self.decoder_norm(x)

    def _training_mask(self, tokens: Tensor) -> Tensor:
        batch = tokens.shape[0]
        order = spatial_orders(batch, self.spatial_tokens, tokens.device)
        # Inverse CDF of N(1, 0.25^2) truncated to [mask_ratio_min, 1].
        # Draw after shuffling to preserve the historical NumPy seed sequence.
        normal = NormalDist()
        lower = normal.cdf((self.config.mask_ratio_min - 1.) / .25)
        rate = 1. + .25 * normal.inv_cdf(np.random.uniform(lower, .5))
        count = max(1, math.ceil(self.spatial_tokens * rate))
        mask = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return mask.scatter_(1, order[:, -count:] + tokens.shape[1] - self.spatial_tokens, True)

    def forward(self, latents: Tensor, text: Tensor, text_mask: Tensor, mean: Tensor | None,
                logvar: Tensor | None, frame_index: int) -> Tensor:
        """Train on masked tokens of one frame. All VAE inputs use the same scaled coordinates."""
        if not 0 <= frame_index < min(latents.shape[1], self.config.latent_frames):
            raise ValueError("frame_index lies outside the input or the configured clip")
        stop = frame_index + 1
        prefix = latents[:, :stop]
        if self.config.variant == "envid" and (
            mean is None or logvar is None or
            mean[:, :stop].shape != prefix.shape or logvar[:, :stop].shape != prefix.shape
        ):
            raise ValueError("Posterior statistics must cover the latent prefix")
        tokens = self.patchify(prefix)
        mask = self._training_mask(tokens)
        text = self.project_text(text, text_mask)
        if text.shape[0] != latents.shape[0]:
            raise ValueError("Text and video batch sizes must match")
        if self.training:
            # Training drew prompt dropout on CPU in the reference implementation.
            drop = (torch.rand(len(tokens), device="cpu") < self.config.label_drop_prob).to(text.device)
            text = torch.where(drop[:, None, None], self.fake_latent, text)
        hidden = self.encode_tokens(tokens, mask, text, text_mask)
        if self.config.variant == "diffloss":
            # The reference draws timesteps and noise for the entire repeated
            # prefix. The head reduces the loss over hidden sites afterwards.
            repeats = self.config.diffusion_batch_mul
            return self.diffloss(target=tokens.detach().flatten(0, 1).repeat(repeats, 1),
                                 z=hidden.flatten(0, 1).repeat(repeats, 1),
                                 mask=mask.flatten().repeat(repeats))
        repeats = self.config.score_batch_mul
        hidden = hidden[mask].repeat(repeats, 1).unsqueeze(0).expand(self.config.num_model_samples, -1, -1)
        samples = self.energy_head.sample(hidden.contiguous())
        mean = self.patchify(mean[:, :stop])[mask].repeat(repeats, 1)
        logvar = self.patchify(logvar[:, :stop])[mask].repeat(repeats, 1)
        return posterior_energy_loss(samples, mean, logvar, self.config.n_y,
                                     self.config.beta, self.config.train_temperature)
