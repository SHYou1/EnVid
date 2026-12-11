"""Learned-variance diffusion head for the DiffLoss baseline."""

from functools import lru_cache
import math

import torch
from torch import Tensor, nn

from .diffusion_schedule import TRAIN_STEPS, cosine_schedule, parse_denoising_steps
from .energy import EnergyBlock, FinalLayer, initialize_linear


@lru_cache(maxsize=8)
def _time_frequencies(device: torch.device) -> Tensor:
    # The reference computes these float32 frequencies on the CPU.
    with torch.inference_mode(False):
        indices = torch.arange(128, device="cpu")
        return torch.exp(-math.log(10000) * indices / 128).to(device)


class TimestepEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, timestep: Tensor) -> Tensor:
        angles = timestep[:, None] * _time_frequencies(timestep.device)
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))


class DenoisingMLP(nn.Module):
    def __init__(self, token_dim: int, context_width: int, depth: int, width: int):
        super().__init__()
        self.time_embed = TimestepEmbedding(width)
        self.cond_embed = nn.Linear(context_width, width)
        self.input_proj = nn.Linear(token_dim, width)
        self.res_blocks = nn.ModuleList(EnergyBlock(width) for _ in range(depth))
        self.final_layer = FinalLayer(width, 2 * token_dim)
        self.apply(initialize_linear)
        nn.init.normal_(self.time_embed.mlp[0].weight, std=.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=.02)
        for layer in [block.adaLN_modulation[-1] for block in self.res_blocks] + [
            self.final_layer.adaLN_modulation[-1], self.final_layer.linear
        ]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, noisy: Tensor, timestep: Tensor, context: Tensor) -> Tensor:
        x = self.input_proj(noisy)
        condition = self.time_embed(timestep) + self.cond_embed(context)
        for block in self.res_blocks:
            x = block(x, condition, temperature=1.)
        return self.final_layer(x, condition)


def _decoder_nll(target: Tensor, mean: Tensor, log_variance: Tensor) -> Tensor:
    """Discretized Gaussian likelihood at t=0 with 8-bit bins on [-1, 1]."""
    def cdf(x):
        return .5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + .044715 * x.pow(3))))

    deviation = target - mean
    inverse_std = torch.exp(-(.5 * log_variance))
    upper = cdf(inverse_std * (deviation + 1 / 255))
    lower = cdf(inverse_std * (deviation - 1 / 255))
    probability = torch.where(target < -.999, upper, torch.where(target > .999, 1 - lower, upper - lower))
    return -probability.clamp_min(1e-12).log()


class DiffLoss(nn.Module):
    def __init__(self, token_dim: int, context_width: int, depth: int, width: int):
        super().__init__()
        self.in_channels = token_dim
        self.net = DenoisingMLP(token_dim, context_width, depth, width)

    def forward(self, target: Tensor, z: Tensor, mask: Tensor) -> Tensor:
        """Masked epsilon MSE plus the learned-variance bound, over flattened tokens."""
        t = torch.randint(TRAIN_STEPS, (len(target),), device=target.device)
        noise = torch.randn_like(target, dtype=torch.bfloat16)
        coeff = cosine_schedule(TRAIN_STEPS, target.device).at(t)
        noisy = coeff.signal * target + coeff.noise * noise
        epsilon, variance = self.net(noisy, t, z).chunk(2, dim=-1)
        mse = (noise - epsilon).square().mean(dim=-1)

        # Train the variance channels with the bound. Only MSE directly
        # supervises the epsilon channels.
        mean = coeff.reverse_mean(noisy, epsilon.detach())
        true_mean = coeff.posterior_mean(target, noisy)
        log_var = coeff.log_variance(variance)
        true_log_var = coeff.min_log_variance
        kl = .5 * (-1 + log_var - true_log_var + (true_log_var - log_var).exp()
                   + (true_mean - mean).square() * (-log_var).exp())
        nll = _decoder_nll(target, mean, log_var)
        bound = torch.where(t == 0, nll.mean(dim=-1), kl.mean(dim=-1)) / math.log(2.)
        # EnVid keeps its visibility mask as bool. The baseline reduces with
        # a float32 mask, including in bfloat16 training.
        mask = mask.float()
        return ((mse + bound) * mask).sum() / mask.sum() * 10

    @torch.no_grad()
    def sample(self, z: Tensor, *, temperature: float = 1., cfg: float | Tensor = 1.,
               steps: int | str = 100) -> Tensor:
        """Denoise paired conditional/unconditional contexts with ancestral DDPM."""
        if z.ndim != 2 or len(z) % 2:
            raise ValueError("Expected paired conditional and unconditional contexts [2N, width]")
        schedule = cosine_schedule(parse_denoising_steps(steps), z.device)
        # Initial noise uses the CPU RNG, while transition noise uses the
        # model device's RNG, including the draw at the final timestep.
        first = torch.randn(len(z) // 2, self.in_channels, dtype=torch.float32, device="cpu").to(z.device)
        x = torch.cat((first, first))
        for i in reversed(range(len(schedule.timesteps))):
            t = torch.full((len(z),), schedule.timesteps[i], dtype=torch.long, device=z.device)
            shared = x[:len(z) // 2]
            prediction = self.net(torch.cat((shared, shared)), t, z)
            epsilon, variance = prediction.chunk(2, dim=-1)
            conditional, unconditional = epsilon.chunk(2)
            guided = unconditional + cfg * (conditional - unconditional)
            # The reference concatenates guided epsilon and branch-specific
            # variance into one tensor, promoting both to the same dtype.
            epsilon = torch.cat((guided, guided))
            variance = variance.to(epsilon.dtype)
            coeff = schedule.at(i)
            mean = coeff.reverse_mean(x, epsilon)
            std = (.5 * coeff.log_variance(variance)).exp()
            noise = torch.randn_like(x)
            x = mean + (i != 0) * std * noise * temperature
        return x
