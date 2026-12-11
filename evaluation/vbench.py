"""Evaluate the paper's eight VBench-I2V dimensions on explicitly paired samples."""

import argparse
import json
import math
from pathlib import Path

from .prepare import DIMENSIONS, add_pair_arguments, inputs_from_args, write_new_json


def checked_score(result, expected_paths):
    """Accept a score only when VBench returned one result for every input clip."""
    score, details = result
    if not math.isfinite(score):
        raise ValueError("VBench returned a non-finite dimension score")
    if len(details) != len(expected_paths) or {d["video_path"] for d in details} != expected_paths:
        raise ValueError("VBench per-video coverage differs from the manifest")
    if any(not math.isfinite(d["video_results"]) for d in details):
        raise ValueError("VBench returned a non-finite per-video score")
    return float(score)


def evaluate(info, output, dimensions, device, local_models):
    import torch
    from vbench2_beta_i2v import VBenchI2V

    # Upstream's default metadata builder reconstructs names from the prompt and
    # probes suffixes -0 to -4. Supply the already paired list to its metric code.
    class PairedVBench(VBenchI2V):
        def build_full_info_json(self, *args, **kwargs):
            return self.full_info_dir

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = output / "inputs.json"
    write_new_json(metadata, info)
    paths = {path for group in info for path in group["video_list"]}
    summary = {"pairs": len(info), "videos": len(paths), "dimensions": list(dimensions),
               "scores": {}, "errors": {}}
    scorer = PairedVBench(torch.device(device), str(metadata), str(output))
    for name in dimensions:
        try:
            scorer.evaluate(videos_path=str(output), name=name, dimension_list=[name],
                            resolution="1-1", local=local_models)
            raw = json.loads((output / f"{name}_eval_results.json").read_text(encoding="utf-8"))
            summary["scores"][name] = checked_score(raw[name], paths)
        except Exception as exc:
            summary["errors"][name] = f"{type(exc).__name__}: {exc}"
            print(f"{name} failed: {exc}", flush=True)
        partial = output / "summary.tmp"
        partial.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        partial.replace(output / "summary.json")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_pair_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--dimensions", nargs="+", choices=DIMENSIONS, default=DIMENSIONS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--local-models", action="store_true", help="Use upstream VBench local model layout")
    args = parser.parse_args(argv)
    if len(set(args.dimensions)) != len(args.dimensions):
        parser.error("dimensions must be unique")
    if args.device == "cpu" and "i2v_background" in args.dimensions:
        cpu_dims = " ".join(name for name in DIMENSIONS if name != "i2v_background")
        parser.error(f"i2v_background initializes DreamSim on CUDA. For CPU use --dimensions {cpu_dims}")
    info = inputs_from_args(args, parser)
    result = evaluate(info, args.output, args.dimensions, args.device, args.local_models)
    print(f"{len(result['scores'])}/{len(args.dimensions)} dimensions -> {args.output / 'summary.json'}")
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
