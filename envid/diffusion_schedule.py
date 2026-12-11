"""Cosine DDPM coefficients and timestep respacing for DiffLoss.

The forward/reverse coefficients and respacing follow OpenAI improved-diffusion
(MIT). The baseline uses bfloat16 coefficients even when the network runs in
float32. Construct them in float64 before rounding.
"""

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor


TRAIN_STEPS = 1000


@lru_cache(maxsize=32)
def _timestep_indices(steps: int | str) -> tuple[int, ...]:
    if isinstance(steps, str) and steps.startswith("ddim"):
        count = int(steps[4:])
        for stride in range(1, TRAIN_STEPS):
            indices = range(0, TRAIN_STEPS, stride)
            if len(indices) == count:
                return tuple(indices)
        raise ValueError(f"{steps} has no integer stride on the {TRAIN_STEPS}-step training schedule")

    counts = [int(part) for part in str(steps).split(",")]
    if min(counts) < 1 or sum(counts) < 2:
        raise ValueError("Diffusion sampling requires at least two timesteps and positive section counts")
    size, extra = divmod(TRAIN_STEPS, len(counts))
    selected = []
    start = 0
    for section, count in enumerate(counts):
        length = size + (section < extra)
        if count > length:
            raise ValueError(f"Requested {count} timesteps from a section of length {length}")
        stride = (length - 1) / max(1, count - 1)
        offset = 0.
        for _ in range(count):
            selected.append(start + round(offset))
            offset += stride
        start += length
    return tuple(selected)


def parse_denoising_steps(value: int | str) -> int | str:
    """Accept counts, comma-separated section counts, and 'ddimN' integer strides.

    All three select timesteps for the same ancestral DDPM update.
    """
    if type(value) not in (int, str):
        raise ValueError("Denoising steps must be an integer or timestep respacing string")
    spec = str(value).strip()
    if spec.startswith("ddim"):
        count = int(spec[4:])
        normalized = f"ddim{count}"
    else:
        counts = [int(part) for part in spec.split(",")]
        normalized = counts[0] if len(counts) == 1 else ",".join(map(str, counts))
    _timestep_indices(normalized)
    return normalized


class Coefficients(NamedTuple):
    signal: Tensor
    noise: Tensor
    reciprocal_signal: Tensor
    noise_to_signal: Tensor
    clean_weight: Tensor
    noisy_weight: Tensor
    min_log_variance: Tensor
    max_log_variance: Tensor

    def posterior_mean(self, clean: Tensor, noisy: Tensor) -> Tensor:
        return self.clean_weight * clean + self.noisy_weight * noisy

    def reverse_mean(self, noisy: Tensor, epsilon: Tensor) -> Tensor:
        clean = self.reciprocal_signal * noisy - self.noise_to_signal * epsilon
        return self.posterior_mean(clean, noisy)

    def log_variance(self, prediction: Tensor) -> Tensor:
        fraction = (prediction + 1) / 2
        return fraction * self.max_log_variance + (1 - fraction) * self.min_log_variance


class Schedule(NamedTuple):
    timesteps: tuple[int, ...]
    table: Tensor

    def at(self, index: int | Tensor) -> Coefficients:
        return Coefficients(*self.table[index].split(1, dim=-1))


@lru_cache(maxsize=32)
def cosine_schedule(steps: int | str, device: torch.device) -> Schedule:
    """Cache a small coefficient table per device outside the model state dict."""
    indices = _timestep_indices(steps)
    cosine = np.array([math.cos((i / TRAIN_STEPS + .008) / 1.008 * math.pi / 2) ** 2
                       for i in range(TRAIN_STEPS + 1)])
    original_betas = np.minimum(1 - cosine[1:] / cosine[:-1], .999)
    retained = np.cumprod(1 - original_betas)[list(indices)]
    betas = 1 - retained / np.append(1., retained[:-1])
    alphas = 1 - betas
    cumulative = np.cumprod(alphas)
    previous = np.append(1., cumulative[:-1])
    posterior_var = betas * (1 - previous) / (1 - cumulative)
    # The first posterior is deterministic. Use the next log variance as the
    # learned-range lower bound at t=0, including for the decoder NLL.
    posterior_var[0] = posterior_var[1]
    columns = np.stack([
        np.sqrt(cumulative), np.sqrt(1 - cumulative),
        np.sqrt(1 / cumulative), np.sqrt(1 / cumulative - 1),
        betas * np.sqrt(previous) / (1 - cumulative),
        (1 - previous) * np.sqrt(alphas) / (1 - cumulative),
        np.log(posterior_var), np.log(betas),
    ], axis=1)
    # The first caller may be an inference run. Training can reuse the table.
    with torch.inference_mode(False):
        table = torch.tensor(columns, device=device, dtype=torch.bfloat16)
    return Schedule(indices, table)
