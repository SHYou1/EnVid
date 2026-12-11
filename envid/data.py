"""RGB image conditioning, OpenVid training clips, and decoded video export."""

from __future__ import annotations

import csv
import os
import random
import stat
import warnings
from copy import copy
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate
from torch.utils.data import Dataset


def load_image(path: str | Path, height: int, width: int) -> torch.Tensor:
    """Resize the full conditioning image to [3, H, W] in [-1, 1]."""
    with Image.open(path) as source:
        image = source.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    return (pixels.float() / 255.0 - 0.5) / 0.5


def write_video(path: str | Path, video: torch.Tensor, fps: float) -> None:
    """Publish a complete RGB MP4 from [T, 3, H, W] pixels, preserving existing files."""
    if video.ndim != 4 or video.shape[1] != 3 or not video.shape[0]:
        raise ValueError("Expected RGB video [T, 3, H, W] with at least one frame")
    if fps <= 0:
        raise ValueError("fps must be positive")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = ((video.detach() + 1) / 2 * 255).clamp_(0, 255).to(torch.uint8)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=".mp4", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        imageio.mimsave(temporary, frames.permute(0, 2, 3, 1).cpu().numpy(), fps=fps)
        if not temporary.stat().st_size:
            raise OSError(f"Video encoder produced an empty MP4 for {path}")
        # A competing writer may finish between the early check and publication.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_window(path: Path, frames: int) -> np.ndarray:
    """Read a uniformly selected, contiguous window of RGB frames."""
    try:
        from decord import VideoReader, cpu
    except ImportError:
        from imageio_ffmpeg import count_frames_and_secs

        # FFmpeg is also used for MP4 export. Read in presentation order so the
        # window stays indexed by frames even when input timestamps vary.
        total, _ = count_frames_and_secs(str(path))
        if total < frames:
            raise ValueError(f"{path} contains {total} frames, expected at least {frames}")
        start = random.randint(0, total - frames)
        try:
            reader = imageio.get_reader(str(path), format="FFMPEG",
                                        output_params=["-fps_mode", "passthrough"])
        except OSError as error:
            if "Unrecognized option 'fps_mode'" not in str(error):
                raise
            reader = imageio.get_reader(str(path), format="FFMPEG", output_params=["-vsync", "0"])
        with reader:
            window = list(islice(reader, start, start + frames))
            if len(window) != frames:
                raise ValueError(f"Could only decode {len(window)} of {frames} frames from {path}")
            return np.stack(window)
    reader = VideoReader(str(path), ctx=cpu(0))
    total = len(reader)
    if total < frames:
        raise ValueError(f"{path} contains {total} frames, expected at least {frames}")
    start = random.randint(0, total - frames)
    return reader.get_batch(list(range(start, start + frames))).asnumpy()


def _file_id(path: Path):
    """Identify a regular file across path aliases, or return None if missing."""
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_dev, info.st_ino) if info.st_ino else path.resolve()


class VideoDataset(Dataset):
    """Sample RGB clips [T, 3, H, W] and captions from an OpenVid CSV.

    The required CSV columns are `video` and `caption`; other metadata is
    ignored. Training uses a random window with stride one, a center crop to the
    target aspect ratio, and antialiased bilinear resizing to the requested size.
    Missing files are filtered before splitting. A standalone dataset raises on
    unreadable clips. Partition views can retry using rows from that split.
    """

    def __init__(self, csv_path: str | Path, video_root: str | Path, *,
                 frames: int, height: int, width: int):
        if min(frames, height, width) < 1:
            raise ValueError("frames, height and width must be positive")
        root = Path(video_root)
        self.frames = frames
        self.size = (height, width)
        self.entries = []
        self._file_ids = []
        self.retry = False
        missing = 0
        sources = {}
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not {"video", "caption"}.issubset(rows.fieldnames or ()):
                raise ValueError(f"Expected video and caption columns in {csv_path}")
            for row in rows:
                name = (row["video"] or "").strip()
                caption = (row["caption"] or "").strip()
                if not name or not caption:
                    continue
                name = Path(name)
                requested = root / name
                path = requested
                identity = _file_id(path)
                if identity is None and not name.is_absolute() and name.parent != Path("."):
                    path = root / name.name
                    identity = _file_id(path)
                if identity is None:
                    missing += 1
                    continue
                flattened = path != requested
                previous, was_flattened = sources.setdefault(identity, (requested, flattened))
                if ((flattened or was_flattened) and previous != requested
                        and previous.resolve() != requested.resolve()):
                    raise ValueError(f"Ambiguous video paths: {previous} and {requested} both map to {path}")
                self.entries.append((path, caption))
                self._file_ids.append(identity)
        if not self.entries:
            raise ValueError(f"No usable video-caption pairs in {csv_path} under {root} ({missing} missing files)")
        if missing:
            warnings.warn(f"Skipped {missing} rows with missing video files in {csv_path}", stacklevel=2)

    def __len__(self) -> int:
        return len(self.entries)

    def subset(self, indices, *, retry: bool = False) -> VideoDataset:
        """Restrict rows and the replacement pool to the same partition."""
        view = copy(self)
        view.entries = []
        view._file_ids = []
        for i in indices:
            view.entries.append(self.entries[i])
            view._file_ids.append(self._file_ids[i])
        view.retry = retry
        return view

    def check_disjoint(self, other: VideoDataset) -> None:
        """Reject physical files shared by the training and validation partitions."""
        if not other.entries:
            return

        held_out = {identity: path for identity, (path, _) in zip(other._file_ids, other.entries)}
        for identity, (path, _) in zip(self._file_ids, self.entries):
            alias = held_out.get(identity)
            if alias is not None:
                raise ValueError(f"Video shared by training and validation: {path} and {alias}")

    def _candidates(self, index):
        yield index
        if self.retry:
            # After a failed read, sample alternatives without replacement.
            # Match the EnVid training loader's limit of 20 attempts per clip request.
            count = min(19, len(self) - 1)
            for other in random.sample(range(len(self) - 1), count):
                yield other if other < index else other + 1

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        original, _ = self.entries[index]
        index = index % len(self)
        for attempt, candidate in enumerate(self._candidates(index), start=1):
            path, caption = self.entries[candidate]
            try:
                window = _read_window(path, self.frames)
                break
            except Exception as error:
                if not self.retry:
                    raise RuntimeError(f"Cannot read clip {path}: {error}") from error
                if attempt == 1 and len(self) > 1:
                    reason = str(error).splitlines()[0] if str(error) else type(error).__name__
                    warnings.warn(f"Replacing unreadable {path} within this split ({reason})", stacklevel=2)
                last_error = error
        else:
            raise RuntimeError(f"No readable clip in {attempt} attempts starting at {original}") from last_error
        pixels = torch.from_numpy(window).permute(0, 3, 1, 2)
        clip = pixels.float() / 255.0
        h, w = clip.shape[-2:]
        ratio = self.size[0] / self.size[1]
        crop_h, crop_w = (int(w * ratio), w) if h / w > ratio else (h, int(h / ratio))
        top = round((h - crop_h) / 2)
        left = round((w - crop_w) / 2)
        crop = clip[..., top:top + crop_h, left:left + crop_w]
        resized = interpolate(crop, size=self.size, mode="bilinear", align_corners=True, antialias=True)
        return 2.0 * resized - 1.0, caption
