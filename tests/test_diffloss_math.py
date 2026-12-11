"""Tiny fixed-weight CPU fixtures measured with the original DiffLoss head."""

import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def diffusion_fixture():
    from envid.diffloss import DiffLoss

    head = DiffLoss(3, 5, depth=2, width=8)
    with torch.no_grad():
        for index, param in enumerate(head.parameters()):
            values = torch.arange(param.numel(), dtype=torch.float32).reshape_as(param)
            param.copy_(((values + 3 * index) % 17 - 8) * .055)
    context = torch.linspace(-.9, 1.1, 20).reshape(4, 5)
    return head, context


def test_masked_diffusion_loss_and_gradients_match_reference():
    head, context = diffusion_fixture()
    target = torch.tensor([[-1.05, .11, 1.2], [.55, .31, .41], [-.35, -.70, .12], [.20, -.2, .07]])
    # Draws timesteps [0, 377, 242, 555], covering the decoder and KL branches.
    torch.manual_seed(474)
    context.requires_grad_()
    loss = head(target, context, torch.tensor([1., 0., 1., 1.]))
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(37.966774), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head.net.final_layer.linear.bias.grad, torch.tensor(
        [-3.305403, 6.724021, 2.659419, .02783218, -.8823795, .03468668]), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(context.grad[0], torch.tensor(
        [-1.574788, -1.050711, -2.486058, -1.961981, -1.457559]), rtol=1e-5, atol=1e-5)
    assert context.grad[1].count_nonzero() == 0


@pytest.mark.parametrize(("steps", "expected", "next_random"), [
    (100, [[7577.6089, -22163.6895, 17757.2051], [-19586.2188, -18038.9824, 11533.6113],
           [7618.1216, -22168.1523, 17739.8691], [-19519.2969, -17949.1367, 11579.8242]], .8454028),
    ("ddim10", [[14.609620, -34.969090, 16.711704], [4.561807, -25.023411, 7.902518],
                [17.253185, -36.328403, 14.168394], [7.474842, -21.376442, 9.404904]], .5075563),
])
def test_ancestral_cfg_sample_matches_both_reference_branches(steps, expected, next_random):
    head, context = diffusion_fixture()
    torch.manual_seed(762)
    sample = head.eval().sample(context, temperature=.8, cfg=torch.tensor([2.25]), steps=steps)
    torch.testing.assert_close(sample, torch.tensor(expected), rtol=2e-6, atol=1e-5)
    # The final deterministic transition still consumes a Gaussian draw in the reference.
    torch.testing.assert_close(torch.rand(1), torch.tensor([next_random]))


def test_respacing_rejects_unusable_step_counts():
    from envid.diffusion_schedule import parse_denoising_steps

    assert parse_denoising_steps("100") == 100
    assert parse_denoising_steps("ddim25") == "ddim25"
    assert parse_denoising_steps("2,3") == "2,3"
    for invalid in (0, 1, "ddim1", 1001, "ddim999", "ddim", "0,3", "501,3", True, 2.5):
        with pytest.raises(ValueError):
            parse_denoising_steps(invalid)


def test_bfloat16_training_reduces_boolean_token_mask_in_float32():
    head, context = diffusion_fixture()
    target = torch.tensor([[-1.05, .11, 1.2], [.55, .31, .41], [-.35, -.70, .12], [.20, -.2, .07]])
    torch.manual_seed(474)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = head(target.bfloat16(), context.bfloat16(), torch.tensor([True, False, True, True]))
    torch.testing.assert_close(loss, torch.tensor(37.9166679))
