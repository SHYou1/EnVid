"""Compute 16-frame RGB I3D FVD with cd-fvd under an explicit sampling protocol."""

import argparse
import glob
import math
import random
from collections import deque
from importlib.metadata import version
from pathlib import Path

from .prepare import write_new_json

SEQUENCE_LENGTH = 16
RESOLUTION = 256
VIDEO_SUFFIXES = (".avi", ".mp4", ".webm", ".mov", ".mkv", ".m4v")
PAPER_GENERATED_WINDOWS = 2048


def video_files(directory, *, paper_order=False):
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    if paper_order:
        # Keep cd-fvd 0.1.1's per-extension recursive glob, including its
        # native traversal order within nested folders.
        root = Path(glob.escape(str(directory)))
        paths = [Path(name) for suffix in VIDEO_SUFFIXES
                 for name in glob.glob(str(root / "**" / f"*{suffix}"), recursive=True)
                 if Path(name).is_file()]
    else:
        paths = sorted(p for p in directory.rglob("*")
                       if p.suffix.lower() in VIDEO_SUFFIXES and p.is_file())
    paths = [p.resolve() for p in paths]
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate video paths under {directory}")
    if len(paths) < 2:
        raise ValueError(f"FVD needs at least two video files under {directory}")
    return paths


def sample_window(frames, length, rng):
    """Uniformly sample one contiguous window without trusting container frame counts."""
    recent = deque(maxlen=length)
    chosen = None
    for index, frame in enumerate(frames, 1):
        recent.append(frame)
        if index >= length and rng.randrange(index - length + 1) == 0:
            chosen = list(recent)
    if chosen is None:
        raise ValueError(f"Decoded {len(recent)} frames, expected at least {length}")
    return chosen


def read_clip(path, rng):
    import av
    import numpy as np
    import torch
    from cdfvd.utils.data_utils import preprocess

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("Container has no video stream")
            frames = sample_window(container.decode(video=0), SEQUENCE_LENGTH, rng)
            rgb = np.stack([frame.to_ndarray(format="rgb24") for frame in frames])
        # Use the package's own shorter-side resize, antialiasing and center crop.
        tensor = preprocess(torch.from_numpy(rgb), resolution=RESOLUTION)["video"]
        return (tensor * 255).byte().permute(1, 2, 3, 0).contiguous().numpy()
    except Exception as exc:
        raise ValueError(f"Failed to prepare {path}: {exc}") from exc


def add_clips(paths, add_stats, batch_size, seed):
    import numpy as np

    rng = random.Random(seed)
    for start in range(0, len(paths), batch_size):
        clips = [read_clip(path, rng) for path in paths[start:start + batch_size]]
        add_stats(np.stack(clips))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New score JSON")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--protocol", choices=("one-per-file", "paper"), default="one-per-file")
    parser.add_argument("--batch-size", type=int, help="One-per-file batch size (default 4); paper uses 16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size must be positive")
    paper = args.protocol == "paper"
    if paper and args.batch_size not in (None, 16):
        parser.error("--protocol paper requires batch size 16")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must fit an unsigned 32-bit integer")
    batch_size = args.batch_size or (16 if paper else 4)
    if args.output.exists():
        raise FileExistsError(args.output)
    real = video_files(args.reference_dir, paper_order=paper)
    generated = video_files(args.generated_dir, paper_order=paper)
    if set(real) & set(generated):
        raise ValueError("Generated and reference directories contain shared video paths")
    from cdfvd.fvd import cdfvd

    backend_version = version("cd-fvd")
    if paper and backend_version != "0.1.1":
        raise ValueError("The paper protocol uses cd-fvd==0.1.1")
    generated_windows = PAPER_GENERATED_WINDOWS if paper else len(generated)
    metric = cdfvd("i3d", n_real="full" if paper else len(real), n_fake=generated_windows,
                   device=args.device, seed=args.seed)
    if paper:
        from .paper_fvd import paper_loader

        metric.compute_real_stats(paper_loader(real))
        metric.compute_fake_stats(paper_loader(generated))
    else:
        add_clips(real, metric.add_real_stats, batch_size, args.seed)
        add_clips(generated, metric.add_fake_stats, batch_size, args.seed)
    observed = (metric.real_stats.num_items, metric.fake_stats.num_items)
    if observed != (len(real), generated_windows):
        raise RuntimeError(f"I3D feature counts differ from requested sampling protocol: {observed}")
    score = float(metric.compute_fvd_from_stats())
    if not math.isfinite(score):
        raise ValueError("cd-fvd returned a non-finite FVD")
    write_new_json(args.output, {
        "fvd": score, "feature_extractor": "cd-fvd/i3d", "reference_clips": observed[0],
        "generated_clips": observed[1], "resolution": RESOLUTION, "frames": SEQUENCE_LENGTH,
        "temporal_sampling": ("cd-fvd shuffled contiguous windows to the 2048 generated-window budget"
                              if paper else "one uniformly selected contiguous window per file"),
        "reference_files": len(real), "generated_files": len(generated), "protocol": args.protocol,
        "cd_fvd_version": backend_version, "batch_size": batch_size, "seed": args.seed,
    })
    print(f"FVD {score:.4f} ({observed[0]} real, {observed[1]} generated windows) -> {args.output}")


if __name__ == "__main__":
    main()
