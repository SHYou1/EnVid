"""Time one image and caption through either generator and print a JSON report."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from envid.checkpoint import load_generator
from envid.data import load_image
from envid.encoders import FrozenEncoders, prefix_checksum, read_caption_prefix
from envid.sampling import resolve_denoising_steps, sample_latents


class Timings:
    """Accumulate synchronized wall time and invocation counts on the selected device."""

    def __init__(self, device):
        self.device = device
        self.sections = {}
        self.denoiser_evaluations = 0

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, name):
        self.synchronize()
        start = perf_counter()
        yield
        self.synchronize()
        seconds = perf_counter() - start
        section = self.sections.setdefault(name, {"seconds": 0.0, "calls": 0})
        section["seconds"] += seconds
        section["calls"] += 1

    def wrap(self, name, method):
        @wraps(method)
        def timed(*args, **kwargs):
            with self.measure(name):
                return method(*args, **kwargs)
        return timed


@contextmanager
def profile_model_calls(model, timers):
    # The sampler invokes these bound methods directly, bypassing nn.Module forward hooks.
    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "encode_tokens", timers.wrap("backbone", model.encode_tokens)))
        if model.config.variant == "diffloss":
            head = model.diffloss
            name = "diffloss_head"
            forward = head.net.forward

            @wraps(forward)
            def count_denoiser(*args, **kwargs):
                # Count real evaluations without a device synchronization per diffusion timestep.
                timers.denoiser_evaluations += 1
                return forward(*args, **kwargs)

            stack.enter_context(patch.object(head.net, "forward", count_denoiser))
        else:
            head = model.energy_head
            name = "energy_head"
        stack.enter_context(patch.object(head, "sample", timers.wrap(name, head.sample)))
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument("--vae", required=True, help="HunyuanVideo 1.5 VAE or pipeline directory/model ID")
    parser.add_argument("--text-encoder", required=True, help="Qwen text model directory/model ID")
    parser.add_argument("--prefix-file", type=Path, help="UTF-8 caption prefix (default: the release instruction)")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=64, help="Requested reveals per generated latent frame")
    parser.add_argument("--denoising-steps", metavar="GRID",
                        help="DiffLoss timestep grid per reveal (e.g. 100, ddim25, ddim10). "
                             "Defaults to the checkpoint setting.")
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or args.steps < 1:
        parser.error("Use an unsigned 32-bit seed and positive reveal steps")
    if not all(math.isfinite(value) and value >= 0 for value in (args.cfg, args.temperature)):
        parser.error("cfg and temperature must be finite and nonnegative")

    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"}:
        parser.error("The synchronized profiler supports CUDA and CPU")
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    cuda_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.dtype == "bfloat16" and device.type == "cuda" and not cuda_bf16:
        parser.error("This GPU requires --dtype float32")
    use_bf16 = args.dtype == "bfloat16" or (args.dtype == "auto" and cuda_bf16)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    prefix = read_caption_prefix(args.prefix_file)
    model, config = load_generator(args.checkpoint, weights=args.weights, device=device,
                                   prefix_hash=prefix_checksum(prefix))
    try:
        denoising_steps = resolve_denoising_steps(config, args.denoising_steps)
    except ValueError as exc:
        parser.error(str(exc))
    encoders = FrozenEncoders(args.vae, args.text_encoder, device=device, dtype=dtype, prefix=prefix)
    timers = Timings(device)

    with torch.inference_mode(), profile_model_calls(model, timers), timers.measure("end_to_end"):
        with timers.measure("image_load_and_transfer"):
            image = load_image(args.image, config.latent_height * 16, config.latent_width * 16)
            image = image.unsqueeze(0).to(device=device, dtype=dtype)
        with timers.measure("vae_encode_image"):
            context = encoders.encode_image(image)
        with timers.measure("text_encode"):
            text, mask = encoders.encode_text([args.prompt])
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        with (
            timers.measure("sampling_and_decode"),
            torch.autocast(device.type, enabled=use_bf16, dtype=torch.bfloat16),
        ):
            latents = sample_latents(model, context, text, mask, steps=args.steps,
                                     cfg=args.cfg, temperature=args.temperature,
                                     denoising_steps=denoising_steps)
            with timers.measure("vae_decode"):
                video = encoders.decode_video(latents)

    if not torch.isfinite(video).all():
        raise FloatingPointError("Non-finite decoded pixels")
    # A checkpoint with no future latent frames legitimately makes zero model calls.
    head_section = "diffloss_head" if config.variant == "diffloss" else "energy_head"
    for name in ("backbone", head_section):
        timers.sections.setdefault(name, {"seconds": 0.0, "calls": 0})
    report = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "dtype": str(dtype),
        "weights": args.weights,
        "seed": args.seed,
        "variant": config.variant,
        "reveal_steps_per_generated_frame": args.steps,
        "denoising_steps": denoising_steps,
        "denoiser_evaluations": timers.denoiser_evaluations,
        "cfg": args.cfg,
        "temperature": args.temperature,
        "prefix_tokens": encoders.prefix_ids.shape[1],
        "latent_frames": latents.shape[1],
        "decoded_shape_btchw": list(video.shape),
        "sections": timers.sections,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
