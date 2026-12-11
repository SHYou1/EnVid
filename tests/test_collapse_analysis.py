import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "analysis" / "diagnostics.py"
HEADER = "clip_id,baseline_subject_consistency_mean5,envid_subject_consistency_mean5\n"
CELLS = ("both_coherent", "baseline_only", "envid_only", "both_collapsed")


def run_report(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
    )


def parse_table(report):
    assert report.returncode == 0, report.stderr
    return list(csv.DictReader(report.stdout.splitlines()))


def test_paper_collapse_contingencies():
    rows = parse_table(run_report())
    assert [float(row["kappa"]) for row in rows] == [0.75, 0.80, 0.85, 0.90]
    assert [tuple(int(row[key]) for key in CELLS) for row in rows] == [
        (30, 34, 0, 6),
        (21, 33, 1, 15),
        (11, 29, 2, 28),
        (3, 20, 2, 45),
    ]
    assert [round(float(row["chi2"]), 1) for row in rows] == [32.0, 28.3, 21.8, 13.1]
    assert float(rows[1]["p_value"]) == pytest.approx(1.05807712e-7, rel=1e-6)
    assert all(float(row["p_value"]) < 0.001 for row in rows)


def test_equal_scores_and_zero_discordance(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text(HEADER + "clip-a,0.80,0.80\nclip-b,0.75,0.79\n")
    rows = parse_table(run_report("--collapse-csv", path))
    row = rows[1]
    assert tuple(int(row[key]) for key in CELLS) == (1, 0, 0, 1)
    assert float(row["chi2"]) == 0.0
    assert float(row["p_value"]) == 1.0


@pytest.mark.parametrize("extra", ["a,0.5,0.8", "b,nan,0.7"])
def test_invalid_pairs_rejected(tmp_path, extra):
    path = tmp_path / "scores.csv"
    path.write_text(HEADER + "a,0.7,0.5\n" + extra + "\n")
    report = run_report("--collapse-csv", path)
    assert report.returncode != 0
    assert str(path) in report.stderr


def test_render_diagnostics_from_paper_tables(tmp_path):
    pytest.importorskip("matplotlib")
    target = tmp_path / "reports" / "diagnostics.svg"
    parse_table(run_report("--figure", target))
    svg = target.read_text()
    assert "<svg " in svg
    assert "Generated frame index" in svg
    assert "Paired clips" in svg
    assert "0.429" in svg and "0.315" in svg


def write_evaluation(root, model, *, problem=None):
    destination = root / model
    destination.mkdir()
    keys = [("a", "private prompt"), ("b", "private prompt"), ("b", "another private prompt")]
    values = [0.2, 0.9, 0.5] if model == "baseline" else [0.9, 0.3, 0.9]
    groups, scores = [], []
    for index, ((directory, prompt), value) in enumerate(zip(keys, values)):
        paths = [f"/generated/{model}/{index}/sample-{i}.mp4" for i in range(5)]
        groups.append({"image_name": f"/images/{directory}/ref.png", "prompt_en": prompt, "video_list": paths})
        scores.extend({"video_path": path, "video_results": value + 0.01 * i} for i, path in enumerate(paths))
    if model == "envid":
        groups.reverse()
        scores.reverse()
    if problem == "missing":
        scores.pop()
    elif problem == "duplicate score":
        scores[0] = scores[1]
    elif problem == "wrong cardinality":
        groups[0]["video_list"].pop()
    elif problem == "duplicate key":
        groups.append(groups[0])
    elif problem == "different input":
        groups[0]["image_name"] = "/different/ref.png"
    elif problem == "nonfinite":
        scores[0]["video_results"] = float("nan")
    elif problem == "out of range":
        scores[0]["video_results"] = 1.5
    (destination / "inputs.json").write_text(json.dumps(groups))
    (destination / "subject_consistency_eval_results.json").write_text(json.dumps({"subject_consistency": [0.5, scores]}))
    return destination


def pair_scores(root, output):
    return subprocess.run(
        [sys.executable, "-S", "-m", "analysis.pair_scores", "--baseline", str(root / "baseline"),
         "--envid", str(root / "envid"), "--output", str(output)],
        cwd=ROOT, capture_output=True, text=True,
    )


def test_pair_fresh_scores_and_analyze(tmp_path):
    for model in ("baseline", "envid"):
        write_evaluation(tmp_path, model)
    output = tmp_path / "scores.csv"
    report = pair_scores(tmp_path, output)
    assert report.returncode == 0, report.stderr
    content = output.read_text()
    assert "private" not in content and "ref.png" not in content
    paired = list(csv.DictReader(content.splitlines()))
    assert len({row["clip_id"] for row in paired}) == 3
    for row, expected in zip(paired, [(0.22, 0.92), (0.52, 0.92), (0.92, 0.32)]):
        assert [float(value) for key, value in row.items() if key != "clip_id"] == pytest.approx(expected)
    table = parse_table(run_report("--collapse-csv", output))
    assert tuple(int(table[1][key]) for key in CELLS) == (0, 2, 1, 0)
    assert pair_scores(tmp_path, output).returncode != 0
    assert output.read_text() == content


@pytest.mark.parametrize("problem", [
    "missing", "duplicate score", "wrong cardinality", "duplicate key", "different input", "nonfinite", "out of range",
])
def test_pair_rejects_invalid_runs(tmp_path, problem):
    write_evaluation(tmp_path, "baseline")
    write_evaluation(tmp_path, "envid", problem=problem)
    output = tmp_path / "scores.csv"
    report = pair_scores(tmp_path, output)
    assert report.returncode != 0
    assert "error:" in report.stderr
    assert not output.exists()
