from argparse import Namespace

import pytest

from envid.generate import _inputs


def test_batch_inputs_preserve_evaluation_names_and_sample_seeds(tmp_path):
    image = tmp_path / "first.png"
    image.touch()
    pairs = tmp_path / "pairs.csv"
    pairs.write_text('image,prompt\nfirst.png,"Red, ripe berries!"\n', encoding="utf-8")
    args = Namespace(image=None, pairs=pairs, image_root=None, samples=2, seed=3,
                     output=tmp_path / "out", prompt=None, skip_existing=False)
    jobs = _inputs(args)
    assert jobs == [(image, "Red, ripe berries!", [
        (3, args.output / "Red_ripe_berries-0.mp4"),
        (4, args.output / "Red_ripe_berries-1.mp4"),
    ])]
    args.output.mkdir()
    (args.output / "Red_ripe_berries-0.mp4").touch()
    args.skip_existing = True
    assert _inputs(args)[0][2] == [(4, args.output / "Red_ripe_berries-1.mp4")]
    pairs.write_text("image,prompt\nfirst.png,Red!\nfirst.png,Red?\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="collides"):
        _inputs(args)
