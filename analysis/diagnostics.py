"""Reproduce the paired collapse table and plot the archived conditioning-frame means."""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import NamedTuple


PAPER = Path(__file__).resolve().parents[1] / "data" / "paper"
THRESHOLDS = (0.75, 0.80, 0.85, 0.90)
COLLAPSE_FIELDS = ("clip_id", "baseline_subject_consistency_mean5", "envid_subject_consistency_mean5")
DRIFT_FIELDS = ("frame_index", "baseline_dino_cos_sim", "envid_dino_cos_sim")


class CollapseRow(NamedTuple):
    kappa: float
    both_coherent: int
    baseline_only: int
    envid_only: int
    both_collapsed: int
    chi2: float
    p_value: float


def records(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        header = rows.fieldnames or []
        if len(set(header)) != len(header) or not set(fields).issubset(header):
            raise ValueError(f"{path}: expected unique columns including {', '.join(fields)}")
        for row in rows:
            values = [(row[key] or "").strip() for key in fields]
            if not all(values) or None in row:
                raise ValueError(f"{path}:{rows.line_num}: incomplete or malformed record")
            yield values


def read_clips(path):
    clips = {}
    for clip_id, baseline, envid in records(path, COLLAPSE_FIELDS):
        if clip_id in clips:
            raise ValueError(f"{path}: duplicate clip ID {clip_id!r}")
        try:
            scores = float(baseline), float(envid)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid score for {clip_id!r}") from exc
        if not all(0 <= score <= 1 for score in scores):
            raise ValueError(f"{path}: expected subject consistency in [0, 1] for {clip_id!r}")
        clips[clip_id] = scores
    if not clips:
        raise ValueError(f"{path}: expected at least one paired clip")
    return list(clips.values())


def read_drift(path):
    frames = {}
    for index, baseline, envid in records(path, DRIFT_FIELDS):
        try:
            frame = int(index)
            scores = float(baseline), float(envid)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid frame or similarity at {index!r}") from exc
        if frame < 0 or frame in frames:
            raise ValueError(f"{path}: expected a unique nonnegative frame index, got {frame}")
        if not all(-1 <= score <= 1 for score in scores):
            raise ValueError(f"{path}: expected cosine similarity in [-1, 1] at frame {frame}")
        frames[frame] = scores
    if not frames:
        raise ValueError(f"{path}: expected at least one frame")
    return [(index, *frames[index]) for index in sorted(frames)]


def collapse_table(clips):
    table = []
    for kappa in THRESHOLDS:
        # Index rows by baseline collapse and columns by EnVid collapse.
        counts = [[0, 0], [0, 0]]
        for baseline, envid in clips:
            counts[baseline < kappa][envid < kappa] += 1
        both_coherent, envid_only = counts[0]
        baseline_only, both_collapsed = counts[1]
        discordant = baseline_only + envid_only
        difference = max(abs(baseline_only - envid_only) - 1, 0)
        chi2 = difference**2 / discordant if discordant else 0.0
        p_value = math.erfc(math.sqrt(chi2 / 2))
        table.append(CollapseRow(kappa, both_coherent, baseline_only, envid_only, both_collapsed, chi2, p_value))
    return table


def render_figure(path, drift, table, n_clips):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    # Keep the SVG portable and reproducible when rebuilt with the same Matplotlib.
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#63727a", "axes.labelcolor": "#253742",
        "xtick.color": "#384852", "ytick.color": "#384852",
        "text.color": "#182d38", "font.size": 11, "svg.fonttype": "none",
        "svg.hashsalt": "envid-conditioning-collapse",
    })
    baseline_color, envid_color = "#ae4a24", "#147168"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.83, bottom=0.18, wspace=0.37)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is left else "x", color="#dae2e5", lw=0.8)

    frames, baseline, envid = zip(*drift)
    left.set_title("Conditioning-frame retention", loc="left", fontweight="bold", pad=12)
    for scores, label, color, marker, style, offset in [
        (baseline, "Diffusion baseline", baseline_color, "s", "--", -8),
        (envid, "EnVid", envid_color, "o", "-", 6),
    ]:
        left.plot(frames, scores, label=label, color=color, marker=marker,
                  linestyle=style, lw=2.2, ms=6, markeredgecolor="white", markeredgewidth=0.8)
        left.annotate(f"{scores[-1]:.3f}", (frames[-1], scores[-1]),
                      xytext=(5, offset), textcoords="offset points", color=color, fontsize=10)
    span = max(1, frames[-1] - frames[0])
    left.set_xlim(frames[0] - span * 0.04, frames[-1] + span * 0.17)
    left.set_ylim(-1.05 if min(*baseline, *envid) < 0 else -0.03, 1.07)
    left.set_xticks(frames)
    left.set_xlabel("Generated frame index")
    left.set_ylabel("Mean DINO cosine similarity")
    left.legend(frameon=False, loc="upper right", fontsize=10)

    right.set_title("Clips where only one model collapsed", loc="left", fontweight="bold", pad=12)
    positions = list(range(len(table)))
    for field, color, offset in [("baseline_only", baseline_color, -0.17), ("envid_only", envid_color, 0.17)]:
        values = [getattr(row, field) for row in table]
        bars = right.barh([y + offset for y in positions], values, height=0.28, color=color)
        right.bar_label(bars, fmt="%d", padding=4, fontsize=10, color=color)
    right.set_yticks(positions, labels=[f"{row.kappa:.2f}" for row in table])
    right.invert_yaxis()
    largest_cell = max(max(row.baseline_only, row.envid_only) for row in table)
    right.set_xlim(0, max(1, largest_cell * 1.15))
    right.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
    right.set_xlabel(f"Paired clips (of {n_clips})")
    right.set_ylabel("Subject-consistency threshold κ")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None, "Title": "Conditioning-frame retention and paired collapse"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collapse-csv", type=Path,
                        help="paired five-sample mean subject-consistency scores")
    parser.add_argument("--drift-csv", type=Path,
                        help="per-frame DINO cosine similarity means for the optional figure")
    parser.add_argument("--figure", type=Path, metavar="OUTPUT.svg", help="also save a two-panel SVG")
    args = parser.parse_args()
    if args.figure and args.figure.suffix.lower() != ".svg":
        parser.error("--figure must be an SVG path")
    if args.drift_csv and not args.figure:
        parser.error("--drift-csv is used with --figure")
    if args.figure and bool(args.collapse_csv) != bool(args.drift_csv):
        parser.error("supply both CSV paths for a custom figure, or omit both for the paper data")
    try:
        clips = read_clips(args.collapse_csv or PAPER / "collapse_per_clip.csv")
        table = collapse_table(clips)
        if args.figure:
            drift = read_drift(args.drift_csv or PAPER / "drift_dino_similarity.csv")
            render_figure(args.figure, drift, table, len(clips))
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.error("install matplotlib to use --figure")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(CollapseRow._fields)
    for row in table:
        writer.writerow([f"{row.kappa:.2f}", *row[1:5], f"{row.chi2:.8g}", f"{row.p_value:.8g}"])


if __name__ == "__main__":
    main()
