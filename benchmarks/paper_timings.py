"""Summarize the paper's archived inference measurements and optionally plot sampler budgets."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main_timing(path):
    times = {"baseline": {}, "envid": {}}
    for row in read_csv(path):
        model = row["model"]
        key = row["clip_id"], int(row["sample_index"])
        if key in times[model]:
            raise ValueError(f"Duplicate sample in {model}: {key}")
        seconds = float(row["infer_sec"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid inference time for {model}: {key}")
        times[model][key] = int(row["seed"]), seconds

    pairs = {model: {(key, seed) for key, (seed, _) in samples.items()}
             for model, samples in times.items()}
    if not pairs["baseline"] or pairs["baseline"] != pairs["envid"]:
        raise ValueError("The comparison needs paired clip IDs, sample indices and seeds")

    report = {}
    for model, samples in times.items():
        seconds = [value for _, value in samples.values()]
        report[model] = {
            "clips": len({clip for clip, _ in samples}),
            "videos": len(samples),
            "mean_sec": fmean(seconds),
            "min_sec": min(seconds),
            "max_sec": max(seconds),
        }
    report["speedup"] = report["baseline"]["mean_sec"] / report["envid"]["mean_sec"]
    return report


def plot_budget(rows, path):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "envid-sampler-budget", "font.size": 10}):
        fig = Figure(figsize=(7.4, 4.4))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.13, right=0.96, bottom=0.24, top=0.85)
        ax.set_title("Quality and latency at tested sampler budgets", loc="left", pad=16, weight="bold")
        for model, title, color, marker, line in (
            ("baseline", "Diffusion baseline", "#215886", "o", "-"),
            ("envid", "EnVid", "#a23c22", "D", "none"),
        ):
            points = sorted((row for row in rows if row["model"] == model),
                            key=lambda row: row["head_evals_per_reveal_step"])
            ax.plot([row["time_per_video_mean_sec"] for row in points],
                    [row["fvd"] for row in points], label=title, color=color, marker=marker,
                    linestyle=line, markersize=7, linewidth=1.8)
            for row in points:
                budget = row["head_evals_per_reveal_step"]
                label = f"K={budget}" if model == "baseline" else f"{budget} evaluation"
                if row["divergence_percent"]:
                    label += f" ({row['divergence_percent']:g}% diverged)"
                ax.annotate(label, (row["time_per_video_mean_sec"], row["fvd"]),
                            xytext=(7, 7), textcoords="offset points", color=color)
        ax.set_xlabel("Generation time (seconds per video)")
        ax.set_ylabel("OpenVid FVD (lower is better)")
        ax.margins(x=0.15, y=0.15)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=False)
        fig.text(0.13, 0.06, "FVD uses valid generations from 350 attempts per setting.", fontsize=9)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="svg", metadata={
            "Title": "EnVid sampler budget comparison",
            "Description": "Measured OpenVid FVD and generation time by diffusion and energy-head budget.",
            "Date": None,
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/paper")
    parser.add_argument("--figure", type=Path, metavar="FILE.svg",
                        help="Also save the sampler-budget plot as SVG (requires Matplotlib)")
    args = parser.parse_args(argv)
    if args.figure is not None and args.figure.suffix.lower() != ".svg":
        parser.error("--figure needs an .svg destination")
    components = {}
    for row in read_csv(args.data_dir / "component_breakdown.csv"):
        components[row["component"]] = {"baseline": float(row["baseline_sec"]),
                                        "envid": float(row["envid_sec"])}
    budgets = [
        {"model": row["model"], "head_evals_per_reveal_step": int(row["head_evals_per_reveal_step"]),
         "fvd": float(row["fvd"]), "divergence_percent": float(row["divergence_percent"]),
         "time_per_video_mean_sec": float(row["time_per_video_mean_sec"])}
        for row in read_csv(args.data_dir / "sampler_budget.csv")
    ]
    report = {
        "main_timing": main_timing(args.data_dir / "timing.csv"),
        "component_profile": {"videos_per_model": 5, "seconds_per_video": components},
        "sampler_budget": budgets,
    }
    if args.figure is not None:
        plot_budget(budgets, args.figure)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
