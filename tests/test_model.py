import numpy as np
import torch

from envid.model import EnVid, ModelConfig
from envid.energy import posterior_energy_loss
from envid.sampling import sample_latents


def test_fractional_exponent_has_finite_gradients_at_coincident_samples():
    samples = torch.zeros(2, 3, 4, requires_grad=True)
    mean = torch.ones(3, 4)
    posterior_energy_loss(samples, mean, torch.zeros_like(mean), 2, .5, 1.).backward()
    assert torch.isfinite(samples.grad).all()


def tiny_model(**overrides):
    settings = dict(latent_channels=2, latent_frames=3, latent_height=2, latent_width=3,
                    width=32, depth=2, heads=2, text_dim=7, text_length=4,
                    noise_size=3, energy_layers=2, n_y=3)
    return EnVid(ModelConfig(**(settings | overrides)))


def test_mask_token_sums_bfloat16_position_gradients_in_float32():
    model = tiny_model()
    # Expose the masked embeddings so we can choose each position's gradient.
    model.decoder_blocks = torch.nn.ModuleList()
    model.decoder_norm = torch.nn.Identity()
    tokens = torch.zeros(1, 6, model.token_dim)
    mask = torch.tensor([[True, True, False, False, False, False]])
    text = torch.zeros(1, 4, model.config.width)
    text_mask = torch.ones(1, 4, dtype=torch.bool)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        hidden = model.encode_tokens(tokens, mask, text, text_mask)
    assert hidden.dtype == torch.bfloat16
    # Both contributions fit in BF16 individually, but their sum needs FP32.
    loss = hidden[0, 0, 0].float() + hidden[0, 1, 0].float() / 256
    loss.backward()
    assert model.mask_token.grad[0, 0, 0].item() == 1 + 1 / 256


def test_loss_trains_backbone_and_energy_head():
    torch.manual_seed(2)
    np.random.seed(2)
    model = tiny_model().train()
    # The released initialization sets the final projection to zero. Give it a
    # nonzero gradient path as it would have after its first optimizer update.
    torch.nn.init.normal_(model.energy_head.final_layer.linear.weight, std=0.03)
    latents = torch.randn(2, 3, 2, 2, 3)
    text = torch.randn(2, 4, 7)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    loss = model(latents, text, mask, latents, torch.full_like(latents, -3.), 1)
    assert loss.shape == ()
    loss.backward()
    for weight in (model.decoder_blocks[0].attn1.wqkv.weight,
                   model.energy_head.final_layer.linear.weight):
        assert torch.isfinite(weight.grad).all()
        assert weight.grad.abs().sum() > 0


def test_cached_frame_matches_full_causal_prefix_and_ignores_future():
    torch.manual_seed(3)
    model = tiny_model().eval()
    batch = 2
    text = model.context_embed(torch.randn(batch, 4, 7))
    text_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    tokens = model.patchify(torch.randn(batch, 3, 2, 2, 3))
    mask = torch.zeros(tokens.shape[:2], dtype=torch.bool)
    mask[:, -2:] = True
    reference = model.encode_tokens(tokens, mask, text, text_mask)
    cache = [None] * len(model.decoder_blocks)
    for frame in range(3):
        sl = slice(6 * frame, 6 * (frame + 1))
        frame_out = model.encode_tokens(tokens[:, sl], mask[:, sl], text, text_mask,
                                        first_frame=frame, frame_cache=cache, commit=True)
        torch.testing.assert_close(frame_out, reference[:, sl], atol=2e-6, rtol=2e-5)


def test_sampler_preserves_context_repeats_and_clips_only_later_predictions():
    model = tiny_model(latent_clip_range=3.).eval()
    model.energy_head.final_layer.linear.bias.data.fill_(8.)
    context = torch.randn(2, 1, 2, 2, 3)
    text = torch.randn(2, 4, 7)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    for _ in range(2):
        result = sample_latents(model, context, text, mask, steps=4)
        torch.testing.assert_close(result[:, :1], context)
        assert (result[:, 1] == 8.).all()
        assert (result[:, 2] == 3.).all()


def test_old_checkpoint_with_only_energy_block_aliases_loads_strictly():
    model = tiny_model()
    state = model.state_dict()
    for key in list(state):
        if key.startswith('energy_head.res_blocks.'):
            state[key.replace('.res_blocks.', '.mlp_blocks.')] = state.pop(key)
    other = tiny_model()
    other.load_state_dict(state, strict=True)
    torch.testing.assert_close(other.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_default_checkpoint_parameter_count():
    with torch.device('meta'):
        model = EnVid(ModelConfig())
    assert sum(p.numel() for p in model.parameters()) == 1_416_522_272


def test_training_after_inference_can_reuse_rotary_tables():
    model = tiny_model(latent_height=1, latent_width=3)
    x = torch.randn(1, 3, 2, 1, 3)
    text = torch.randn(1, 4, 7)
    mask = torch.ones(1, 4, dtype=torch.bool)
    sample_latents(model.eval(), x[:, :1], text, mask, steps=1)
    model.train()(x, text, mask, x, x, 1).backward()
    assert model.energy_head.final_layer.linear.weight.grad is not None


def test_rotary_phases_follow_the_attention_autocast_dtype():
    from envid.attention import _rotary_tables

    # CUDA autocast reduces einsum's precision even when normalized Q/K stay
    # float32. Compare the temporal channels against a single-axis reference.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    positions = torch.arange(7, device=device).float()
    frequencies = 1. / (10000. ** (torch.arange(0, 32, 2, device=device).float() / 32))
    for amp_dtype in (None, torch.bfloat16):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            angles = torch.einsum("i,j->ij", positions, frequencies).float()
            angles = torch.cat((angles, angles), dim=-1)
            cos, sin = _rotary_tables((7, 1, 1), 64, device, torch.float32, amp_dtype)
            assert torch.equal(cos[0, :, 0, :32], angles.cos())
            assert torch.equal(sin[0, :, 0, :32], angles.sin())
