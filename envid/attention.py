"""Frame-causal attention with 3D rotary position embeddings.

The Step-Video transformer architecture is copyright (c) 2025 stepfun-ai.
"""

from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """Compute the RMS in float32 before applying the learned scale."""

    def __init__(self, size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)
        return normalized.to(x.dtype) * self.weight


@lru_cache(maxsize=8)
@torch.inference_mode(False)  # Cached tensors are also used during backward.
def frame_attention_mask(frames: int, spatial_tokens: int, device: torch.device) -> Tensor:
    ids = torch.arange(frames, device=device).repeat_interleave(spatial_tokens)
    return ids[:, None] >= ids[None, :]


@lru_cache(maxsize=8)
@torch.inference_mode(False)  # Cached tensors are also used during backward.
def _rotary_tables(grid: tuple, head_dim: int, device: torch.device, dtype: torch.dtype,
                   autocast_dtype: torch.dtype | None):
    """Rotary cosines/sines in temporal, row, column order, shared across layers."""
    axes = [torch.arange(size, device=device) for size in grid]
    positions = torch.cartesian_prod(*axes)
    cosines, sines = [], []
    for axis, size in enumerate((head_dim // 2, head_dim // 4, head_dim // 4)):
        exponents = torch.arange(0, size, 2, device=device, dtype=torch.float32) / size
        inv_freq = 1. / (10000. ** exponents)
        # CUDA autocast runs this outer product at reduced precision before
        # converting back to the Q/K dtype. Checkpoints rely on these phases.
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            angles = torch.einsum("i,j->ij", axes[axis].float(), inv_freq).to(dtype)
        angles = torch.cat((angles, angles), dim=-1)
        cosines.append(angles.cos()[positions[:, axis]])
        sines.append(angles.sin()[positions[:, axis]])
    return torch.cat(cosines, -1)[None, :, None, :], torch.cat(sines, -1)[None, :, None, :]


def _rotate(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    d = x.shape[-1]
    rotated = []
    for axis in x.split((d // 2, d // 4, d // 4), dim=-1):
        a, b = axis.chunk(2, dim=-1)
        rotated.extend((-b, a))
    return x * cosine + torch.cat(rotated, dim=-1) * sine


def _attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    )
    return output.transpose(1, 2).flatten(2)


class SelfAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.wqkv = nn.Linear(width, 3 * width, bias=False)
        self.wo = nn.Linear(width, width, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, grid, first_frame, mask, previous):
        # Each head owns a contiguous Q,K,V triplet in the checkpoint.
        qkv = self.wqkv(x).unflatten(-1, (self.heads, 3 * self.head_dim))
        q, k, v = qkv.chunk(3, dim=-1)
        q, k = self.q_norm(q), self.k_norm(k)
        amp_dtype = torch.get_autocast_dtype(q.device.type) if torch.is_autocast_enabled(q.device.type) else None
        cos, sin = _rotary_tables(grid, self.head_dim, q.device, q.dtype, amp_dtype)
        offset = first_frame * grid[1] * grid[2]
        span = slice(offset, offset + x.shape[1])
        q = _rotate(q, cos[:, span], sin[:, span])
        k = _rotate(k, cos[:, span], sin[:, span])
        if previous is not None:
            k = torch.cat((previous[0], k), dim=1)
            v = torch.cat((previous[1], v), dim=1)
        return self.wo(_attend(q, k, v, mask)), (k, v)


class CrossAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.wq = nn.Linear(width, width, bias=False)
        self.wkv = nn.Linear(width, 2 * width, bias=False)
        self.wo = nn.Linear(width, width, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, text, mask):
        q = self.wq(x).unflatten(-1, (self.heads, self.head_dim))
        kv = self.wkv(text).unflatten(-1, (self.heads, 2 * self.head_dim))
        k, v = kv.chunk(2, dim=-1)
        return self.wo(_attend(self.q_norm(q), self.k_norm(k), v, mask))


class _GELUProjection(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, 4 * width, bias=False)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        # Index 2 is the output projection in the released weight layout.
        self.net = nn.Sequential(
            _GELUProjection(width), nn.Identity(), nn.Linear(4 * width, width, bias=False)
        )

    def forward(self, x):
        return self.net(x)


class VideoBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-5)
        self.attn1 = SelfAttention(width, heads)
        self.norm2 = nn.LayerNorm(width, eps=1e-5)
        self.attn2 = CrossAttention(width, heads)
        self.ff = FeedForward(width)

    def forward(self, x, text, text_mask, grid, first_frame, frame_mask, previous):
        update, kv = self.attn1(self.norm1(x), grid, first_frame, frame_mask, previous)
        x = update + x
        x = self.attn2(x, text, text_mask) + x
        return self.ff(self.norm2(x)) + x, kv
