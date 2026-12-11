"""Generate an MP4 from one image and caption or a CSV of image/prompt pairs."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_generator
from .data import load_image, write_video
from .encoders import FrozenEncoders, prefix_checksum, read_caption_prefix
from .filenames import generation_stem
from .sampling import resolve_denoising_steps, sample_latents


def _inputs(args):
    if args.image is not None:
        if args.skip_existing:
            raise ValueError("--skip-existing applies to CSV batches")
        if args.image_root is not None:
            raise ValueError("--image-root applies to CSV image paths")
        if args.samples != 1 or args.output.suffix.lower() != ".mp4":
            raise ValueError("Single-image generation needs one sample and an .mp4 output")
        pairs = [(args.image, args.prompt or "", args.output)]
    else:
        if args.prompt is not None:
            raise ValueError("--pairs reads the prompt from the CSV")
        root = args.image_root if args.image_root is not None else args.pairs.parent
        pairs = []
        with args.pairs.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"image", "prompt"}.issubset(reader.fieldnames or ()):
                raise ValueError("Pair CSV needs image and prompt columns")
            for row in reader:
                if not (row.get("image") or "").strip():
                    raise ValueError(f"Empty image at CSV line {reader.line_num}")
                img = root / row["image"].strip()
                prompt = (row.get("prompt") or "").strip()
                pairs.append((img, prompt, args.output / generation_stem(img, prompt)))
    if not pairs:
        raise ValueError("Pair CSV has no images")
    outputs = set()
    jobs = []
    for image, prompt, path in pairs:
        if not image.is_file():
            raise FileNotFoundError(image)
        targets = []
        for i in range(args.samples):
            dest = path if args.image is not None else path.with_name(f"{path.name}-{i}.mp4")
            if dest in outputs:
                raise FileExistsError(f"Output already exists or collides with another sample: {dest}")
            outputs.add(dest)
            if args.skip_existing and dest.is_file():
                continue
            if dest.exists():
                raise FileExistsError(dest)
            targets.append((args.seed + i, dest))
        if targets:
            jobs.append((image, prompt, targets))
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--pairs", type=Path, help="CSV with image,prompt columns")
    parser.add_argument("--prompt", help="Caption for --image")
    parser.add_argument("--image-root", type=Path, help="Root for CSV image paths (default: CSV directory)")
    parser.add_argument("--samples", type=int, default=1, help="Samples per CSV row")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Resume a CSV batch by skipping existing MP4 filenames")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vae", required=True, help="HunyuanVideo 1.5 VAE directory or pipeline ID")
    parser.add_argument("--text-encoder", required=True, help="Qwen2-1.5B text encoder directory or model ID")
    parser.add_argument("--prefix-file", type=Path, help="UTF-8 caption prefix (default: the release instruction)")
    parser.add_argument("--output", type=Path, required=True, help="MP4 for an image, directory for a CSV")
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=64, help="Reveal steps per generated latent frame")
    parser.add_argument("--denoising-steps", metavar="GRID",
                        help="DiffLoss timestep grid per reveal (e.g. 100, ddim25, ddim10). "
                             "Defaults to the checkpoint setting.")
    parser.add_argument("--cfg", type=float, default=3.)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float32"), default="auto",
                        help="auto selects CUDA bfloat16 when supported, otherwise float32")
    args = parser.parse_args(argv)
    if min(args.steps, args.samples, args.fps) < 1:
        parser.error("steps, samples and fps must be positive")
    if not (0 <= args.seed and args.seed + args.samples <= 2**32):
        parser.error("each sample seed must fit an unsigned 32-bit integer")
    if not all(math.isfinite(v) and v >= 0 for v in (args.cfg, args.temperature)):
        parser.error("cfg and temperature must be finite and nonnegative")
    jobs = _inputs(args)
    if not jobs:
        print("All requested MP4s already exist.")
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    cuda_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.dtype == "bfloat16" and device.type == "cuda" and not cuda_bf16:
        parser.error("This GPU does not support bfloat16. Select float32.")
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

    with torch.inference_mode():
        for image, prompt, targets in jobs:
            pixels = load_image(image, config.latent_height * 16, config.latent_width * 16)
            context = encoders.encode_image(pixels.unsqueeze(0).to(device=device, dtype=dtype))
            text, mask = encoders.encode_text([prompt])
            for seed, output in targets:
                torch.manual_seed(seed)
                np.random.seed(seed)
                with torch.autocast(device.type, enabled=use_bf16, dtype=torch.bfloat16):
                    latents = sample_latents(model, context, text, mask, steps=args.steps,
                                             cfg=args.cfg, temperature=args.temperature,
                                             denoising_steps=denoising_steps)
                    video = encoders.decode_video(latents)[0]
                if not torch.isfinite(video).all():
                    raise FloatingPointError("VAE produced a non-finite frame")
                output.parent.mkdir(parents=True, exist_ok=True)
                write_video(output, video, args.fps)
                print(f"{output} ({len(video)} frames, seed {seed}, {args.weights} weights)", flush=True)


if __name__ == "__main__":
    main()
