import json
from pathlib import Path

import pytest
import torch

from envid import train


def test_recipe_parameter_groups_and_fractional_epoch_schedule():
    model = torch.nn.ModuleDict({
        "backbone": torch.nn.Linear(3, 3),
        "energy_head": torch.nn.Linear(3, 2),
    })
    recipe = train.TrainingConfig()
    opt = train.make_optimizer(model, recipe)
    for epoch, expected in [(0, 0), (1, 5e-5), (2, 1e-4), (31, 5e-5), (60, 0)]:
        train.adjust_lr(opt, epoch, recipe)
        for group in opt.param_groups:
            assert group["lr"] == pytest.approx(expected * group.get("lr_scale", 1))
    groups = {id(p): g for g in opt.param_groups for p in g["params"]}
    assert groups[id(model.backbone.weight)]["weight_decay"] == 0.02
    assert groups[id(model.energy_head.weight)]["weight_decay"] == 0
    assert groups[id(model.energy_head.weight)]["lr_scale"] == 0.25
    assert groups[id(model.energy_head.bias)].get("lr_scale", 1) == 1
    assert groups[id(model.backbone.bias)]["weight_decay"] == 0


def test_interrupted_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    last = tmp_path / "checkpoint-last.pth"
    train.save_atomic({"epoch": 0}, last)

    def failed_write(payload, path):
        path.write_bytes(b"incomplete")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", failed_write)
    with pytest.raises(OSError, match="interrupted write"):
        train.save_atomic({"epoch": 1}, last)
    assert torch.load(last, weights_only=True) == {"epoch": 0}
    assert list(tmp_path.iterdir()) == [last]


class TinyDataset:
    def __init__(self, csv_path, video_root, *, frames, height, width):
        assert (frames, height, width) == (5, 32, 32)

    def __len__(self):
        return 5

    def __getitem__(self, idx):
        return torch.full((5, 3, 32, 32), float(idx) / 5), str(idx)


class TinyEncoders:
    def __init__(self, vae_path, text_path, *, device, dtype, prefix):
        self.device = device

    def encode_video(self, video):
        mean = video[:, ::4, :2, ::16, ::16].to(self.device)
        logvar = torch.full_like(mean, -2)
        return mean + logvar.mul(0.5).exp() * torch.randn_like(mean), mean, logvar

    def encode_text(self, captions):
        text = torch.tensor([float(c) for c in captions], device=self.device)
        return text[:, None, None].expand(-1, 4, 8), torch.ones(
            len(captions), 4, dtype=torch.bool, device=self.device
        )


@pytest.fixture
def tiny_training_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "VideoDataset", TinyDataset)
    monkeypatch.setattr(train, "FrozenEncoders", TinyEncoders)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(
        latent_channels=2, latent_height=2, latent_width=2, latent_frames=2,
        width=32, depth=1, heads=2, text_length=4, text_dim=8,
        energy_layers=1, n_y=3, noise_size=4, diffusion_width=32, diffusion_depth=1,
    )))
    common = ["--csv", "unused", "--video-root", "unused", "--vae", "unused",
              "--text-encoder", "unused", "--device", "cpu", "--workers", "0"]
    return common, config


def test_existing_run_only_resumes_its_latest_checkpoint(tmp_path, tiny_training_cli):
    common, config = tiny_training_cli
    run = tmp_path / "baseline"
    latest = run / "checkpoint-last.pth"
    train.main(common + ["--output-dir", str(run), "--variant", "diffloss", "--epochs", "1",
                         "--model-config", str(config)])
    # A backup of this run is stale after the in-place continuation below.
    backup = tmp_path / "before-resume.pth"
    backup.write_bytes(latest.read_bytes())
    train.main(common + ["--output-dir", str(run), "--resume", str(latest), "--epochs", "2"])
    metrics = run / "metrics.jsonl"
    assert [json.loads(s)["epoch"] for s in metrics.read_text().splitlines()] == [0, 1]
    other = tmp_path / "envid"
    train.main(common + ["--output-dir", str(other), "--variant", "envid", "--epochs", "1",
                         "--model-config", str(config)])
    original = {p: p.read_bytes() for p in run.iterdir() if not p.name.startswith(".")}
    for source in [other / "checkpoint-last.pth", backup]:
        with pytest.raises(FileExistsError, match="checkpoint-last.pth"):
            train.main(common + ["--output-dir", str(run), "--resume", str(source), "--epochs", "3"])
        assert {p: p.read_bytes() for p in run.iterdir() if not p.name.startswith(".")} == original


@pytest.mark.parametrize("artifact", ["metrics.jsonl", "checkpoint-ep0.pth"])
def test_partial_output_directory_is_protected(tmp_path, artifact):
    run = tmp_path / "run"
    run.mkdir()
    (run / artifact).write_bytes(b"previous run")
    with pytest.raises(FileExistsError, match="output"):
        train.main(["--csv", "unused", "--video-root", "unused", "--vae", "unused",
                    "--text-encoder", "unused", "--device", "cpu", "--output-dir", str(run)])
    assert (run / artifact).read_bytes() == b"previous run"


def test_second_writer_cannot_start_before_first_checkpoint(tmp_path):
    from filelock import FileLock

    with FileLock(tmp_path / ".envid-train.lock"):
        with pytest.raises(FileExistsError, match="already training"):
            train.main(["--csv", "unused", "--video-root", "unused", "--vae", "unused",
                        "--text-encoder", "unused", "--device", "cpu", "--output-dir", str(tmp_path)])


@pytest.mark.parametrize("variant", ["envid", "diffloss"])
def test_two_epoch_training_and_exact_epoch_boundary_resume(tmp_path, monkeypatch, tiny_training_cli, variant):
    # Both trajectories exercise the CLI and real generator backward, optimizer,
    # clipping, validation and checkpoint I/O. Tiny fixtures supply the clips
    # and frozen encodings without downloading model weights.
    common, config_path = tiny_training_cli
    model_type = train.EnVid
    starts = []

    key = ("diffloss.net.final_layer.linear.weight" if variant == "diffloss"
           else "energy_head.final_layer.linear.weight")

    def build(config):
        model = model_type(config)
        starts.append(model.state_dict()[key].clone())
        return model

    monkeypatch.setattr(train, "EnVid", build)
    full, restart = tmp_path / "full", tmp_path / "restart"
    saved_epoch_zero = tmp_path / "epoch-zero.pth"
    save = train.save_atomic

    def save_epoch_zero(payload, file):
        save(payload, file)
        if payload["epoch"] == 0 and Path(file).name == "checkpoint-last.pth":
            save(payload, saved_epoch_zero)

    monkeypatch.setattr(train, "save_atomic", save_epoch_zero)
    # Exercise the historical per-rank batch default (4) for the baseline.
    variant_args = ["--variant", "diffloss"] if variant == "diffloss" else ["--batch-size", "4"]
    train.main(common + variant_args + ["--output-dir", str(full), "--epochs", "2",
                         "--model-config", str(config_path), "--lr", "0.01",
                         "--warmup-epochs", "0",
                         "--ema-rate", "0.8", "--snapshot-every", "0"])
    first = torch.load(saved_epoch_zero, map_location="cpu", weights_only=True)
    assert first["prefix_sha256"] == train.prefix_checksum(train.read_caption_prefix(None))
    assert first["training_config"]["batch_size"] == 4
    assert not torch.equal(starts[0], first["model"][key])
    torch.testing.assert_close(first["model_ema"][key],
                               starts[0] * 0.8 + first["model"][key] * 0.2)
    records = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == [0, 1]
    assert all(r["val_loss"] > 0 for r in records)

    if variant == "envid":
        # Native EnVid checkpoints from the original release predate variant selection.
        first.pop("prefix_sha256")
        for field in ("variant", "diffusion_width", "diffusion_depth", "diffusion_batch_mul", "denoising_steps"):
            first["model_config"].pop(field, None)
        torch.save(first, saved_epoch_zero)
    else:
        changed_prefix = tmp_path / "different-prefix.txt"
        changed_prefix.write_bytes(b"Describe this scene.\r\n")
        with pytest.raises(ValueError, match="Caption prefix"):
            train.main(common + ["--output-dir", str(restart), "--resume", str(saved_epoch_zero),
                                 "--prefix-file", str(changed_prefix)])
    conflict = "envid" if variant == "diffloss" else "diffloss"
    with pytest.raises(ValueError, match="variant|configuration"):
        train.main(common + ["--output-dir", str(restart), "--resume", str(saved_epoch_zero),
                             "--variant", conflict])
    train.main(common + ["--output-dir", str(restart), "--resume", str(saved_epoch_zero)])
    expected = torch.load(full / "checkpoint-last.pth", weights_only=True)
    actual = torch.load(restart / "checkpoint-last.pth", weights_only=True)
    assert actual["epoch"] == 1 and actual["global_step"] == 2
    for category in ["model", "model_ema", "optimizer"]:
        torch.testing.assert_close(actual[category], expected[category], rtol=0, atol=0)
