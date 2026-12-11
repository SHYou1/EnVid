"""Pair two VBench subject-consistency runs and export five-sample means."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .diagnostics import COLLAPSE_FIELDS


def normalized_score(value):
    # This VBench dimension returns a bounded float. JSON booleans are invalid.
    return type(value) in (int, float) and 0 <= value <= 1


def read_run(directory):
    metadata = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, list) or not metadata:
        raise ValueError(f"{directory}: expected a nonempty list of conditioning groups")

    groups, videos = {}, set()
    for index, group in enumerate(metadata, 1):
        if not isinstance(group, dict):
            raise ValueError(f"{directory}: invalid conditioning group {index}")
        image, prompt, paths = group.get("image_name"), group.get("prompt_en"), group.get("video_list")
        if not isinstance(image, str) or not image.strip() or not isinstance(prompt, str):
            raise ValueError(f"{directory}: missing image or prompt in group {index}")
        if (image, prompt) in groups:
            raise ValueError(f"{directory}: duplicate image and prompt in group {index}")
        if not isinstance(paths, list) or len(paths) != 5:
            raise ValueError(f"{directory}: group {index} requires exactly five video paths")
        for path in paths:
            if not isinstance(path, str) or not path.strip() or path in videos:
                raise ValueError(f"{directory}: invalid or repeated video path in group {index}")
            videos.add(path)
        groups[image, prompt] = paths

    raw = json.loads((directory / "subject_consistency_eval_results.json").read_text(encoding="utf-8"))
    result = raw.get("subject_consistency") if isinstance(raw, dict) else None
    if (not isinstance(result, list) or len(result) != 2 or
            not normalized_score(result[0]) or not isinstance(result[1], list)):
        raise ValueError(f"{directory}: expected a subject_consistency score and a per-video list")
    scores = {}
    for index, detail in enumerate(result[1], 1):
        if not isinstance(detail, dict):
            raise ValueError(f"{directory}: invalid per-video record {index}")
        path, score = detail.get("video_path"), detail.get("video_results")
        if not isinstance(path, str) or path not in videos or path in scores:
            raise ValueError(f"{directory}: unlisted or duplicate scored video in record {index}")
        if not normalized_score(score):
            raise ValueError(f"{directory}: expected a finite subject-consistency score in [0, 1] in record {index}")
        scores[path] = score
    if scores.keys() != videos:
        raise ValueError(f"{directory}: only {len(scores)} of {len(videos)} input videos have scores")
    return {key: math.fsum(scores[path] for path in paths) / len(paths) for key, paths in groups.items()}


def pair_runs(baseline_dir, envid_dir, output):
    baseline = read_run(baseline_dir)
    envid = read_run(envid_dir)
    if baseline.keys() != envid.keys():
        raise ValueError("The runs have different image and prompt pairs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLLAPSE_FIELDS)
        for number, key in enumerate(sorted(baseline), 1):
            writer.writerow((f"clip_{number:03d}", baseline[key], envid[key]))
        stream.flush()
        os.link(stream.name, output)
    return len(baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="diffusion baseline VBench result directory")
    parser.add_argument("--envid", type=Path, required=True, help="EnVid VBench result directory")
    parser.add_argument("--output", type=Path, required=True, help="new paired-score CSV")
    args = parser.parse_args()
    try:
        pairs = pair_runs(args.baseline, args.envid, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote five-sample means for {pairs} paired conditions to {args.output}")


if __name__ == "__main__":
    main()
