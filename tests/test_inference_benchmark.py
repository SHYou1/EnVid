import json
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from envid.model import EnVid, ModelConfig
from envid.sampling import sample_latents


def test_paper_cli_keeps_main_means_and_component_totals_separate(capsys):
    from benchmarks.paper_timings import main

    main([])
    report = json.loads(capsys.readouterr().out)
    main_run = report["main_timing"]
    assert main_run["baseline"]["videos"] == main_run["envid"]["videos"] == 350
    assert main_run["baseline"]["clips"] == main_run["envid"]["clips"] == 70
    assert main_run["baseline"]["mean_sec"] == pytest.approx(95.42, abs=0.005)
    assert main_run["envid"]["mean_sec"] == pytest.approx(26.31, abs=0.005)
    assert main_run["speedup"] == pytest.approx(3.63, abs=0.005)
    profile = report["component_profile"]
    assert profile["videos_per_model"] == 5
    assert profile["seconds_per_video"]["total"] == {"baseline": 96.54, "envid": 26.83}
    assert profile["seconds_per_video"]["token_sampling_head"]["envid"] == 0.42
    assert len(report["sampler_budget"]) == 4


def test_main_comparison_rejects_missing_pair_and_duplicate(tmp_path):
    from benchmarks.paper_timings import main_timing

    path = tmp_path / "timing.csv"
    header = "model,clip_id,sample_index,seed,infer_sec\n"
    pair = "baseline,id,0,42,2\nenvid,id,0,42,1\n"
    path.write_text(header + pair + "envid,id,0,42,1\n")
    with pytest.raises(ValueError, match="Duplicate"):
        main_timing(path)
    path.write_text(header + pair + "envid,id,1,43,1\n")
    with pytest.raises(ValueError, match="paired"):
        main_timing(path)


def test_budget_figure_records_tested_settings_and_divergence(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmarks.paper_timings import main

    dest = tmp_path / "budget.svg"
    main(["--figure", str(dest)])
    root = ElementTree.parse(dest).getroot()
    labels = " ".join(root.itertext())
    assert "K=10" in labels and "1.4% diverged" in labels
    assert "K=25" in labels and "K=100" in labels and "EnVid" in labels
    assert "valid generations" in labels


def test_live_profiler_counts_executed_reveals_and_retains_sampler_output():
    from benchmarks.profile_inference import Timings, profile_model_calls

    config = ModelConfig(latent_frames=2, latent_channels=2, latent_height=2,
                         latent_width=2, width=16, depth=1, heads=2, text_dim=8,
                         text_length=4, noise_size=4, energy_layers=1)
    model = EnVid(config).eval()
    torch.nn.init.normal_(model.energy_head.final_layer.linear.weight)
    first_frame = torch.zeros(1, 1, 2, 2, 2)
    text = torch.ones(1, 4, 8)
    mask = torch.ones(1, 4, dtype=torch.bool)

    def draw():
        torch.manual_seed(123)
        np.random.seed(123)
        return sample_latents(model, first_frame, text, mask, steps=8)

    expected = draw()
    timers = Timings(torch.device("cpu"))
    with profile_model_calls(model, timers), timers.measure("sampling"):
        result = draw()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    # Four spatial tokens use four head calls even with eight requested steps.
    # One additional backbone call commits the conditioning frame's KV cache.
    assert timers.sections["energy_head"]["calls"] == 4
    assert timers.sections["backbone"]["calls"] == 5
    parts = [timers.sections[name]["seconds"] for name in ("energy_head", "backbone")]
    assert min(parts) > 0 and sum(parts) <= timers.sections["sampling"]["seconds"]
