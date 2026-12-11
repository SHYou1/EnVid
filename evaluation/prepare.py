"""Prepare explicit image, prompt, and video groups for VBench-I2V."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

DIMENSIONS = (
    "i2v_subject", "i2v_background", "subject_consistency", "background_consistency",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
)


def _rows(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        if manifest.suffix.lower() == ".csv":
            reader = csv.DictReader(stream)
            if not {"image", "prompt", "video"}.issubset(reader.fieldnames or []):
                raise ValueError("CSV needs image,prompt,video columns")
            yield from reader
            return
        if manifest.suffix.lower() != ".json":
            raise ValueError("Use a pairing CSV or generation manifest JSON")
        data = json.load(stream)
    rows = data.get("videos") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("Generation manifest needs a list of videos")
    if isinstance(data, dict) and data.get("n_videos", len(rows)) != len(rows):
        raise ValueError("n_videos differs from the number of manifest entries")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a video record in the generation manifest")
        yield {**row, "video": row.get("out_path")}


def _generated_rows(pairs, generated_dir, image_root, samples):
    from envid.filenames import generation_stem

    if samples is None:
        raise ValueError("--pairs needs --samples-per-pair to match generation's --samples")
    root = Path(image_root) if image_root is not None else pairs.parent
    with pairs.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "prompt"}.issubset(reader.fieldnames or []):
            raise ValueError("Generation CSV needs image,prompt columns")
        for row in reader:
            name = (row.get("image") or "").strip()
            if not name:
                raise ValueError(f"Missing image at CSV line {reader.line_num}")
            image = root / name
            prompt = (row.get("prompt") or "").strip()
            stem = generation_stem(image, prompt)
            for index in range(samples):
                video = Path(generated_dir) / f"{stem}-{index}.mp4"
                yield {"image": str(image.absolute()), "prompt": prompt, "video": str(video.absolute())}


def build_info(manifest, samples_per_pair=None, *, generated_dir=None, image_root=None):
    """Resolve file paths at the CSV/JSON location and group by both image and prompt."""
    from PIL import Image

    manifest = Path(manifest)
    if samples_per_pair is not None and samples_per_pair < 1:
        raise ValueError("samples_per_pair must be positive")
    groups = {}
    videos = set()
    checked_images = set()
    rows = (_rows(manifest) if generated_dir is None else
            _generated_rows(manifest, generated_dir, image_root, samples_per_pair))
    for i, row in enumerate(rows, 1):
        if not all(isinstance(row.get(key), str) for key in ("image", "prompt", "video")):
            raise ValueError(f"Record {i} needs image, prompt and video strings")
        if not row["image"].strip() or not row["video"].strip():
            raise ValueError(f"Missing image or video path in record {i}")
        image = (manifest.parent / row["image"].strip()).resolve(strict=True)
        video = (manifest.parent / row["video"].strip()).resolve(strict=True)
        if not image.is_file() or not video.is_file():
            raise ValueError(f"Expected regular files in record {i}")
        if video.suffix != ".mp4":
            raise ValueError(f"VBench expects a .mp4 video in record {i}: {video}")
        if video in videos:
            raise ValueError(f"Duplicate video in record {i}: {video}")
        videos.add(video)
        if image not in checked_images:
            with Image.open(image) as im:
                if im.mode != "RGB":
                    raise ValueError(f"VBench-I2V needs an RGB conditioning image: {image}")
                im.verify()
            checked_images.add(image)
        groups.setdefault((image, row["prompt"]), []).append(str(video))
    if not groups:
        raise ValueError("Manifest contains no videos")
    info = []
    for (image, prompt), files in groups.items():
        if samples_per_pair is not None and len(files) != samples_per_pair:
            raise ValueError(f"{image} has {len(files)} samples for its prompt, expected {samples_per_pair}")
        info.append({"image_name": str(image), "prompt_en": prompt, "video_list": files,
                     "dimension": list(DIMENSIONS)})
    return info


def write_new_json(path, data):
    path = Path(path)
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as stream:
        stream.write(content)
        stream.flush()
        os.link(stream.name, path)


def add_pair_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="CSV with image,prompt,video or legacy generation JSON")
    source.add_argument("--pairs", type=Path, help="The image,prompt CSV used by envid-generate")
    parser.add_argument("--generated-dir", type=Path, help="Batch output folder for --pairs")
    parser.add_argument("--image-root", type=Path, help="Image root used for batch generation")
    parser.add_argument("--samples-per-pair", type=int, help="Expected videos per condition (required with --pairs)")


def inputs_from_args(args, parser):
    if args.pairs is not None and args.generated_dir is None:
        parser.error("--pairs requires --generated-dir")
    if args.manifest is not None and (args.generated_dir is not None or args.image_root is not None):
        parser.error("--generated-dir and --image-root apply to --pairs")
    return build_info(args.pairs or args.manifest, args.samples_per_pair,
                      generated_dir=args.generated_dir, image_root=args.image_root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_pair_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="New local VBench metadata JSON")
    args = parser.parse_args(argv)
    info = inputs_from_args(args, parser)
    write_new_json(args.output, info)
    count = sum(len(group["video_list"]) for group in info)
    print(f"{len(info)} image-prompt pairs, {count} videos -> {args.output}")


if __name__ == "__main__":
    main()
