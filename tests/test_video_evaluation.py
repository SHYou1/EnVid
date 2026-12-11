import csv
import json
import random
from pathlib import Path

import pytest
from PIL import Image

from evaluation.fvd import sample_window, video_files
from evaluation.prepare import DIMENSIONS, build_info
from evaluation.vbench import checked_score


def sample_manifest(directory):
    with (directory / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "prompt", "video"])
        for group in ["a", "b"]:
            path = directory / group
            path.mkdir()
            Image.new("RGB", (8, 8)).save(path / "same.png")
            for index in range(2):
                (path / f"{index}.mp4").touch()
                writer.writerow([f"{group}/same.png", "same, prompt", f"{group}/{index}.mp4"])
    return directory / "samples.csv"


def test_pairs_preserve_image_identity_and_all_samples(tmp_path):
    groups = build_info(sample_manifest(tmp_path), samples_per_pair=2)
    assert len(groups) == 2
    assert {Path(g["image_name"]).parent.name for g in groups} == {"a", "b"}
    for g in groups:
        parent = Path(g["image_name"]).parent
        assert g["video_list"] == [str(parent / "0.mp4"), str(parent / "1.mp4")]
        assert g["dimension"] == list(DIMENSIONS)
        assert g["prompt_en"] == "same, prompt"


def test_incomplete_pair_and_repeated_video_raise(tmp_path):
    manifest = sample_manifest(tmp_path)
    with pytest.raises(ValueError, match="expected 5"):
        build_info(manifest, samples_per_pair=5)
    with manifest.open("a") as stream:
        stream.write("a/same.png,another,a/0.mp4\n")
    with pytest.raises(ValueError, match="Duplicate video"):
        build_info(manifest)


def test_legacy_manifest_validates_declared_count_and_files(tmp_path):
    sample_manifest(tmp_path)
    rows = [{"image": "a/same.png", "prompt": "sample", "out_path": "b/0.mp4"}]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"n_videos": 2, "videos": rows}))
    with pytest.raises(ValueError, match="n_videos"):
        build_info(path)
    path.write_text(json.dumps(rows))
    assert len(build_info(path)) == 1
    (tmp_path / "b/0.mp4").unlink()
    with pytest.raises(FileNotFoundError):
        build_info(path)


def test_windows_are_contiguous_seeded_and_reject_short_input():
    a = sample_window(iter(range(30)), 16, random.Random(42))
    b = sample_window(iter(range(30)), 16, random.Random(42))
    assert len(a) == 16 and a == b == list(range(a[0], a[0] + 16))
    assert sample_window(iter(range(16)), 16, random.Random(42)) == list(range(16))
    with pytest.raises(ValueError, match="15 frames"):
        sample_window(iter(range(15)), 16, random.Random(42))


def test_fvd_ignores_metadata_and_rejects_duplicate_paths(tmp_path):
    (tmp_path / "metadata_16.pkl").write_bytes(b"not data")
    for name in ("b.mp4", "a.avi"):
        (tmp_path / name).touch()
    assert [v.name for v in video_files(tmp_path)] == ["a.avi", "b.mp4"]
    (tmp_path / "c.mp4").symlink_to(tmp_path / "b.mp4")
    with pytest.raises(ValueError, match="Duplicate video"):
        video_files(tmp_path)


def test_vbench_requires_finite_metric_and_complete_video_coverage():
    paths = {"a.mp4", "b.mp4"}
    details = [{"video_path": path, "video_results": True} for path in sorted(paths)]
    assert checked_score([0.5, details], paths) == 0.5
    with pytest.raises(ValueError, match="coverage"):
        checked_score([0.5, details[:1]], paths)
    with pytest.raises(ValueError, match="finite"):
        checked_score([float("nan"), details], paths)


def test_generation_batch_names_match_expected_samples_and_detect_missing_file(tmp_path):
    images = tmp_path / "images"
    generated = tmp_path / "videos"
    images.mkdir()
    generated.mkdir()
    Image.new("RGB", (8, 8)).save(images / "input.png")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text('image,prompt\ninput.png,"Move, right!"\n')
    paths = [generated / f"Move_right-{i}.mp4" for i in range(2)]
    for path in paths:
        path.touch()
    info = build_info(pairs, 2, generated_dir=generated, image_root=images)
    assert info[0]["video_list"] == list(map(str, paths))
    assert info[0]["image_name"] == str(images / "input.png")
    paths[1].unlink()
    with pytest.raises(FileNotFoundError, match="Move_right-1.mp4"):
        build_info(pairs, 2, generated_dir=generated, image_root=images)


def test_paper_protocol_keeps_upstream_input_order_and_explicit_window_budget(tmp_path):
    import glob

    from evaluation.fvd import PAPER_GENERATED_WINDOWS, video_files

    for folder in ("x", "y", "x/deep", "y/again"):
        (tmp_path / folder).mkdir()
    for name in ("only.mkv", "second.mp4", "x/deep/d.mp4", "first.avi", "y/again/e.mp4", "x/u.mp4"):
        (tmp_path / name).touch()
    (tmp_path / "metadata_16.pkl").write_bytes(b"not media")
    paths = video_files(tmp_path, paper_order=True)
    expected = [Path(p) for ext in ("avi", "mp4", "webm", "mov", "mkv", "m4v")
                for p in glob.glob(str(tmp_path / "**" / f"*.{ext}"), recursive=True)]
    assert paths == expected
    assert PAPER_GENERATED_WINDOWS == 2048


def test_full_cpu_run_explains_dreamsim_before_loading_inputs(tmp_path, capsys):
    from evaluation.vbench import main

    with pytest.raises(SystemExit) as exc:
        main(["--manifest", str(tmp_path / "unused.csv"), "--output", str(tmp_path / "run"),
              "--device", "cpu"])
    assert exc.value.code == 2
    assert "i2v_background" in capsys.readouterr().err
