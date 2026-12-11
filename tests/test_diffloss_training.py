import argparse

import pytest
import torch

from envid import train
from envid.checkpoint import _legacy_config
from envid.model import EnVid, ModelConfig


def tiny_diffusion_model():
    return EnVid(ModelConfig(
        variant="diffloss", latent_frames=2, latent_channels=2, latent_height=2,
        latent_width=2, width=32, depth=1, heads=2, text_length=4, text_dim=8,
        diffusion_depth=1, diffusion_width=32, diffusion_batch_mul=3,
    ))


def test_diffusion_trains_on_masked_sampled_tokens_with_full_prefix_noise():
    model = tiny_diffusion_model().train()
    assert not any(name.startswith("energy_head.") for name in model.state_dict())
    # Both the output projection and the conditioning gate start at zero.
    # Open that path as it would be after the first few optimizer steps.
    torch.nn.init.normal_(model.diffloss.net.final_layer.adaLN_modulation[-1].weight, std=0.03)
    torch.nn.init.normal_(model.diffloss.net.final_layer.linear.weight, std=0.03)
    captured = {}

    def capture_inputs(module, args, kwargs):
        captured.update(zip(("target", "z", "mask"), args))
        captured.update(kwargs)

    model.diffloss.register_forward_pre_hook(capture_inputs, with_kwargs=True)
    samples = torch.arange(32, dtype=torch.float32).reshape(2, 2, 2, 2, 2) / 8
    text = torch.randn(2, 4, 8)
    text_mask = torch.ones(2, 4, dtype=torch.bool)
    loss = model(samples, text, text_mask, None, None, frame_index=1)
    loss.backward()

    # DiffLoss draws noise and a timestep independently for each row before masking the loss.
    expected = samples.permute(0, 1, 3, 4, 2).reshape(16, 2)
    torch.testing.assert_close(captured["target"], expected.repeat(3, 1))
    assert captured["z"].shape == (48, 32)
    masked_prefixes = captured["mask"].reshape(3, 2, 2, 4)
    assert not masked_prefixes[:, :, 0].any()
    assert masked_prefixes[:, :, 1].any(dim=-1).all()
    assert torch.equal(masked_prefixes[0], masked_prefixes[1])
    assert torch.isfinite(loss)
    for weight in (model.diffloss.net.final_layer.linear.weight,
                   model.decoder_blocks[0].attn1.wqkv.weight):
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0


def test_diffusion_optimizer_groups_and_schedule_match_baseline():
    model = tiny_diffusion_model()
    cfg = train.TrainingConfig()
    optimizer = train.make_optimizer(model, cfg)
    assert len(optimizer.param_groups) == 2
    train.adjust_lr(optimizer, 2, cfg)
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    for name, param in model.named_parameters():
        expected_decay = 0 if name.startswith("diffloss.") or param.ndim == 1 or name.endswith(".bias") else 0.02
        assert groups[id(param)]["weight_decay"] == expected_decay
        assert groups[id(param)]["lr"] == 1e-4


def test_historical_diffusion_args_do_not_require_energy_options():
    args = argparse.Namespace(model="videomar", vae_type="hunyuan15", loss_type="diffusion",
                              num_frames=25, vae_tempotal_stride=4, vae_embed_dim=32,
                              img_size_h=256, img_size_w=256, vae_spatial_stride=16, patch_size=1,
                              mask_ratio_min=0.7, label_drop_prob=0.1, diffloss_w=80,
                              diffloss_d=2, num_sampling_steps="50", diffusion_batch_mul=3)
    config = _legacy_config(args)
    assert config.variant == "diffloss"
    assert (config.diffusion_width, config.diffusion_depth, config.denoising_steps,
            config.diffusion_batch_mul) == (80, 2, 50, 3)
    assert config.latent_clip_range == 5.0
    args.num_sampling_steps = "ddim25"
    assert _legacy_config(args).denoising_steps == "ddim25"


@pytest.mark.parametrize("settings", [
    {"variant": "other"}, {"diffusion_batch_mul": 0}, {"diffusion_width": 0},
    {"diffusion_depth": 0}, {"denoising_steps": 1}, {"denoising_steps": 1001},
])
def test_invalid_diffusion_settings(settings):
    with pytest.raises(ValueError):
        ModelConfig(**({"variant": "diffloss"} | settings))
