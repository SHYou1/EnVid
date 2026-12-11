"""Noise-conditioned MLP head and posterior-aware energy loss for EnVid."""

import torch
from torch import Tensor, nn


def initialize_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class EnergyBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.in_ln = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))

    def forward(self, x: Tensor, noise: Tensor, temperature: float) -> Tensor:
        shift, scale, gate = self.adaLN_modulation(noise).chunk(3, dim=-1)
        if not self.training:
            shift = temperature * shift
        return x + gate * self.mlp(self.in_ln(x) * (1 + scale) + shift)


class FinalLayer(nn.Module):
    def __init__(self, width: int, output_size: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(width, output_size)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x: Tensor, noise: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(noise).chunk(2, dim=-1)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class EnergyHead(nn.Module):
    def __init__(self, width: int, output_size: int, noise_size: int, layers: int):
        super().__init__()
        self.noise_size = noise_size
        self.input_proj = nn.Linear(width, width)
        self.noise_embed = nn.Linear(noise_size, width)
        self.res_blocks = nn.ModuleList(EnergyBlock(width) for _ in range(layers))
        self.final_layer = FinalLayer(width, output_size)
        self.apply(initialize_linear)
        # The first residual block is active from initialization.
        zero_layers = [block.adaLN_modulation[-1] for block in self.res_blocks[1:]]
        zero_layers.extend((self.final_layer.adaLN_modulation[-1], self.final_layer.linear))
        for layer in zero_layers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def sample(self, hidden: Tensor, noise: Tensor | None = None, infer_temperature: float = 1.) -> Tensor:
        if noise is None:
            noise = torch.rand((*hidden.shape[:-1], self.noise_size),
                               device=hidden.device, dtype=hidden.dtype) - 0.5
        noise = self.noise_embed(noise)
        x = self.input_proj(hidden)
        for block in self.res_blocks:
            x = block(x, noise, infer_temperature)
        return self.final_layer(x, noise)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Historical PyTorch checkpoints registered the same ModuleList twice.
        alias_prefix = prefix + "mlp_blocks."
        for alias in [key for key in state_dict if key.startswith(alias_prefix)]:
            canonical = prefix + "res_blocks." + alias[len(alias_prefix):]
            # Historical EMA snapshots kept online weights under the alias.
            alias_value = state_dict.pop(alias)
            state_dict.setdefault(canonical, alias_value)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)


def _distance(delta: Tensor, exponent: float) -> Tensor:
    norm = torch.linalg.vector_norm(delta, dim=-1)
    if exponent < 1:
        # Coincident samples are common at initialization. Define their
        # contribution and subgradient as zero before taking a fractional power.
        zero = norm == 0
        return norm.masked_fill(zero, 1).pow(exponent).masked_fill(zero, 0)
    return norm.pow(exponent)


def posterior_energy_loss(samples: Tensor, mean: Tensor, logvar: Tensor, n_y: int,
                          beta: float, train_temperature: float) -> Tensor:
    """Model draws [N,K,D] and posterior parameters [K,D] in scaled VAE space."""
    n_x = samples.shape[0]
    pairwise = _distance(samples[:, None] - samples[None, :], beta)
    spread = pairwise.sum(dim=(0, 1)) / (n_x * (n_x - 1))
    eps = torch.randn((n_y, *mean.shape), device=mean.device, dtype=mean.dtype)
    targets = mean + eps * torch.exp(logvar * 0.5)
    distances = _distance(samples[:, None] - targets[None, :], beta)
    return (2 * distances.mean(dim=(0, 1)) - train_temperature * spread).mean()
