"""Frozen HunyuanVideo 1.5 and Qwen encoders used to train and sample EnVid."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

import torch


_SYSTEM_PROMPT = (
    "Rewrite the user's caption as a vivid visual description. Keep the subject and action "
    "recognizable. Add concrete details about the scene, such as lighting, color, or the "
    "arrangement of objects.\n\n"
    "Caption: A bicycle by a wall.\n"
    "Enhanced Prompt: A blue bicycle leans against a brick wall. Afternoon light casts the "
    "shadow of its front wheel across the pavement.\n\n"
    "Caption: A person pouring tea.\n"
    "Enhanced Prompt: A person tilts a ceramic teapot over a white cup. A thin stream of "
    "amber tea catches the light above the rim.\n\n"
    'Return only the description, beginning with "Enhanced Prompt:".\n\n'
    "User caption:\n"
)


def read_caption_prefix(path: Path | None) -> str:
    """Read the exact UTF-8 instruction, including its terminal whitespace."""
    return _SYSTEM_PROMPT if path is None else path.read_bytes().decode("utf-8")


def prefix_checksum(prefix: str) -> str:
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()


class FrozenEncoders:
    """Load a Diffusers pipeline (or local VAE directory) and a Qwen text model.

    All public video tensors use [batch, time, channels, height, width]. The VAE
    and returned embeddings use `dtype`. Qwen computes its hidden states in FP32
    as in EnVid training. Neither encoder participates in backpropagation.
    """

    def __init__(self, vae_path: str | Path, text_path: str | Path, *, device, dtype, prefix: str = _SYSTEM_PROMPT):
        from diffusers import AutoencoderKLHunyuanVideo15
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.dtype = dtype
        vae_subfolder = None if (Path(vae_path) / "config.json").is_file() else "vae"
        self.vae = AutoencoderKLHunyuanVideo15.from_pretrained(
            str(vae_path), subfolder=vae_subfolder, torch_dtype=dtype,
        ).to(device).eval().requires_grad_(False)
        self.vae.enable_slicing()
        self.vae.enable_tiling()
        self.scale = float(self.vae.config.scaling_factor)
        self.shift = float(getattr(self.vae.config, "shift_factor", None) or 0.0)
        self.tokenizer = AutoTokenizer.from_pretrained(str(text_path))
        self.text_model = AutoModel.from_pretrained(
            str(text_path), torch_dtype=torch.float32,
        ).to(device).eval().requires_grad_(False)
        self.prefix_ids = self.tokenizer(
            prefix, max_length=300, truncation=True, return_tensors="pt",
        ).input_ids.to(device)

    def _posterior(self, video):
        if video.ndim != 5 or video.shape[2] != 3:
            raise ValueError("Expected normalized RGB video [B, T, 3, H, W]")
        _, frames, _, height, width = video.shape
        temporal = self.vae.config.temporal_compression_ratio
        spatial = self.vae.config.spatial_compression_ratio
        if frames < 1 or (frames - 1) % temporal:
            raise ValueError(f"Expected {temporal}*n+1 frames, got {frames}")
        if min(height, width) < spatial or height % spatial or width % spatial:
            raise ValueError(f"Height and width must be positive multiples of {spatial}")
        channels_first = video.transpose(1, 2).to(self.device, self.dtype).contiguous()
        return self.vae.encode(channels_first).latent_dist

    def _scaled(self, value):
        return ((value - self.shift) * self.scale).transpose(1, 2).contiguous()

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample the training latent and return its Gaussian mean and log variance.

        Input pixels are in [-1, 1]. All three outputs are in EnVid's scaled
        latent coordinates and share shape [B, latent_T, C, latent_H, latent_W].
        """
        posterior = self._posterior(video)
        sample = self._scaled(posterior.sample())
        mean = self._scaled(posterior.mean)
        logvar = (posterior.logvar + 2 * math.log(self.scale)).transpose(1, 2).contiguous()
        return sample, mean, logvar

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode [B, 3, H, W] RGB in [-1, 1] using the deterministic posterior mode."""
        if image.ndim != 4:
            raise ValueError("Expected normalized RGB image [B, 3, H, W]")
        return self._scaled(self._posterior(image.unsqueeze(1)).mode())

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return final hidden states [B, 300, D] and a Boolean user-token mask."""
        if isinstance(prompts, str) or not prompts:
            raise ValueError("Pass a nonempty sequence of caption strings")
        ids = self.tokenizer(
            list(prompts), padding="max_length", max_length=300, truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        mask = ids.ne(self.tokenizer.pad_token_id)
        prefix = self.prefix_ids.expand(ids.shape[0], -1)
        tokens = torch.cat((prefix, ids), dim=1)
        full_mask = torch.cat((torch.ones_like(prefix, dtype=torch.bool), mask), dim=1)
        with torch.autocast(self.device.type, enabled=False):
            hidden_states = self.text_model(
                tokens, attention_mask=full_mask, use_cache=False,
            ).last_hidden_state
        return hidden_states[:, prefix.shape[1]:].to(self.dtype).contiguous(), mask

    @torch.no_grad()
    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents to time-first RGB in the VAE's nominal [-1, 1] range."""
        if latents.ndim != 5 or latents.shape[2] != self.vae.config.latent_channels:
            raise ValueError("Expected scaled VAE latents [B, T, C, H, W]")
        channels_first = latents.transpose(1, 2).to(self.device, self.dtype).contiguous()
        samples = self.vae.decode(channels_first / self.scale + self.shift).sample
        return samples.transpose(1, 2).contiguous()
