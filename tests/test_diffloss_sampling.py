import numpy as np
import pytest
import torch

from benchmarks.profile_inference import Timings, profile_model_calls
from envid.model import EnVid, ModelConfig
from envid.sampling import sample_latents


def tiny_model(**kwargs):
    config = ModelConfig(latent_frames=kwargs.pop("latent_frames", 3), latent_channels=2,
                         latent_height=2, latent_width=2, width=16, depth=1, heads=2,
                         text_dim=8, text_length=4, **kwargs)
    return EnVid(config).eval()


def test_envid_rejects_denoising_steps():
    model = tiny_model()
    x = torch.zeros(1, 1, 2, 2, 2)
    with pytest.raises(ValueError, match="DiffLoss"):
        sample_latents(model, x, torch.ones(1, 4, 8), torch.ones(1, 4, dtype=torch.bool),
                       denoising_steps=10)


@torch.inference_mode()
def test_diffloss_one_reveal_matches_full_prefix_and_direct_head():
    # A full causal prefix provides an independent reference for two cached
    # conditioning frames. A single reveal covers all positions in raster order.
    torch.manual_seed(19)
    model = tiny_model(variant="diffloss", diffusion_width=16, diffusion_depth=1)
    torch.nn.init.normal_(model.diffloss.net.final_layer.linear.weight, std=.1)
    torch.nn.init.normal_(model.diffloss.net.final_layer.adaLN_modulation[-1].weight, std=.1)
    batch = 2
    context = torch.randn(batch, 2, 2, 2, 2)
    text = torch.randn(batch, 4, 8)
    text_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    clip = torch.cat((context, torch.zeros_like(context[:, :1])), dim=1)
    tokens = model.patchify(clip)
    mask = torch.zeros(tokens.shape[:2], dtype=torch.bool)
    mask[:, -4:] = True
    cond = model.project_text(text, text_mask)
    cond = torch.cat((cond, model.fake_latent.expand(batch, -1, -1)))
    hidden = model.encode_tokens(tokens.repeat(2, 1, 1), mask.repeat(2, 1), cond,
                                 text_mask.repeat(2, 1))[:, -4:].reshape(16, -1)

    # The reference keeps the last mask count at one even on the final reveal.
    # With four positions and target CFG=3 this gives 1 + 2*(4-1)/4 = 2.5.
    torch.manual_seed(5)
    direct = model.diffloss.sample(hidden, temperature=.7, cfg=torch.tensor([2.5]),
                                   steps="ddim10")
    next_rng = torch.get_rng_state()
    expected = model.unpatchify(direct.chunk(2)[0].reshape(batch, 4, 2))
    torch.manual_seed(5)
    np.random.seed(5)
    result = sample_latents(model, context, text, text_mask, steps=1,
                            cfg=3, temperature=.7, denoising_steps="ddim10")
    torch.testing.assert_close(result[:, :2], context, rtol=0, atol=0)
    torch.testing.assert_close(result[:, 2:], expected, rtol=2e-5, atol=2e-5)
    assert torch.equal(torch.get_rng_state(), next_rng)


def test_diffloss_profiler_measures_nested_calls_and_later_frames_are_clipped():
    torch.manual_seed(123)
    model = tiny_model(variant="diffloss", diffusion_width=16, diffusion_depth=1,
                       denoising_steps=3, latent_clip_range=.001)
    x = torch.zeros(1, 1, 2, 2, 2)
    text = torch.ones(1, 4, 8)
    mask = torch.ones(1, 4, dtype=torch.bool)
    timers = Timings(torch.device("cpu"))
    with profile_model_calls(model, timers):
        result = sample_latents(model, x, text, mask, steps=8)
    assert (result[:, 1].abs() > .001).any()
    assert (result[:, 2].abs() <= .001).all()
    # Four positions, two generated frames, three denoiser evaluations per reveal.
    assert timers.sections["diffloss_head"]["calls"] == 8
    assert timers.denoiser_evaluations == 24
    assert timers.sections["backbone"]["calls"] == 10  # Includes two KV commits.
