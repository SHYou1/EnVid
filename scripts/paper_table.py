"""Reproduce the paper summary or the poster's per-domain quality comparison."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean


DATA = Path(__file__).resolve().parents[1] / "data" / "paper"
DIMENSIONS = {
    "i2v_subject": "I2V subject",
    "i2v_background": "I2V background",
    "subject_consistency": "Subject consistency",
    "background_consistency": "Background consistency",
    "motion_smoothness": "Motion smoothness",
    "dynamic_degree": "Dynamic degree",
    "aesthetic_quality": "Aesthetic quality",
    "imaging_quality": "Imaging quality",
}


def read_rows(directory, filename):
    with (directory / filename).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def one_row(rows, **filters):
    matches = [row for row in rows if all(row[key] == value for key, value in filters.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one measurement for {filters}, found {len(matches)}")
    return matches[0]


def dimension_values(row):
    values = [float(row[key]) for key in DIMENSIONS]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError(f"Invalid dimension score for {row['model']}")
    return values


def main_scores(scores, model, domain):
    return dimension_values(one_row(scores, model=model, domain=domain, temperature="1.0",
                                    cfg_scale="3", samples_per_prompt="5"))


def main_table(directory):
    scores = read_rows(directory, "vbench_scores.csv")
    fvd = read_rows(directory, "fvd.csv")
    budget = read_rows(directory, "sampler_budget.csv")
    lines = [
        "| Model | Stock-image VBench ↑ | OpenVid VBench ↑ | OpenVid FVD ↓ | Seconds/video ↓ | Head evaluations/reveal |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, label, calls in (("baseline", "Diffusion baseline", 100), ("envid", "EnVid", 1)):
        means = [fmean(main_scores(scores, model, domain)) for domain in ("ood", "in_dist")]
        distance = float(one_row(fvd, model=model, resolution="256", seq_len="16",
                                 n_reference_clips="512")["fvd"])
        operating_point = one_row(budget, model=model, head_evals_per_reveal_step=str(calls))
        seconds = float(operating_point["time_per_video_mean_sec"])
        if not (math.isfinite(distance) and distance >= 0 and math.isfinite(seconds) and seconds > 0):
            raise ValueError(f"Invalid FVD or time measurement for {model}")
        lines.append(f"| {label} | {means[0]:.3f} | {means[1]:.3f} | {distance:.1f} | {seconds:.1f} | {calls} |")
    return "\n".join(lines)


def quantitative_table(directory):
    scores = read_rows(directory, "vbench_scores.csv")
    fvd = read_rows(directory, "fvd.csv")
    ucf = read_rows(directory, "ucf101_scores.csv")
    domains = ("in_dist", "ood", "ucf101")
    columns = []
    for domain in domains:
        for model in ("baseline", "envid"):
            distance = None
            if domain == "ucf101":
                row = one_row(ucf, model=model)
                values = dimension_values(row)
                distance = float(row["fvd"])
            else:
                values = main_scores(scores, model, domain)
                if domain == "in_dist":
                    distance = float(one_row(fvd, model=model, resolution="256", seq_len="16",
                                             n_reference_clips="512")["fvd"])
            if distance is not None and not (math.isfinite(distance) and distance >= 0):
                raise ValueError(f"Invalid FVD for {model} in {domain}")
            columns.append([fmean(values), *values, distance])

    labels = ["VBench mean", *DIMENSIONS.values(), "FVD"]
    lines = [
        "<table>",
        '<thead><tr><th rowspan="2">Metric</th><th colspan="2">OpenVid</th>'
        '<th colspan="2">VBench-I2V (stock)</th><th colspan="2">UCF-101</th></tr>',
        "<tr>" + "<th>DiffLoss</th><th>EnVid</th>" * 3 + "</tr></thead>",
        "<tbody>",
    ]
    for label, row in zip(labels, zip(*columns)):
        is_fvd = label == "FVD"
        cells = [f"<th>{label} {'↓' if is_fvd else '↑'}</th>"]
        for domain, pair in zip(domains, zip(row[::2], row[1::2])):
            if pair == (None, None):
                cells.extend(["<td>—</td>"] * 2)
                continue
            best = min(pair) if is_fvd else max(pair)
            precision = 3
            if is_fvd:
                precision = 0 if domain == "ucf101" else 1
            for value in pair:
                number = f"{value:.{precision}f}"
                if value == best:
                    number = f"<strong>{number}</strong>"
                cells.append(f'<td align="right">{number}</td>')
        lines.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join([*lines, "</tbody>", "</table>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--table", choices=("main", "quantitative"), default="main")
    args = parser.parse_args()
    print((quantitative_table if args.table == "quantitative" else main_table)(args.data_dir))
