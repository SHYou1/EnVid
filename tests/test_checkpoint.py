import argparse
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import torch

from envid.checkpoint import load_generator
from envid.encoders import read_caption_prefix, prefix_checksum
from envid.model import EnVid, ModelConfig


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.pth"
        self.config = ModelConfig(width=64, heads=1, depth=1, energy_layers=1,
                                  latent_height=2, latent_width=2, latent_frames=2)
        self.state = EnVid(self.config).state_dict()

    def test_loads_requested_weight_set(self):
        ema = dict(self.state)
        ema["mask_token"] = torch.full_like(ema["mask_token"], 3)
        torch.save({"model_config": asdict(self.config), "model": self.state, "model_ema": ema}, self.path)
        for name, expected in [("ema", ema), ("raw", self.state)]:
            model, config = load_generator(self.path, weights=name)
            self.assertEqual(config, self.config)
            self.assertFalse(model.training)
            torch.testing.assert_close(model.mask_token, expected["mask_token"])

    def test_missing_ema_fails(self):
        torch.save({"model_config": asdict(self.config), "model": self.state}, self.path)
        with self.assertRaisesRegex(ValueError, "EMA"):
            load_generator(self.path)

    def test_legacy_energy_block_aliases_do_not_override_ema(self):
        raw = dict(self.state)
        ema = dict(self.state)
        block_keys = [key for key in raw if key.startswith("energy_head.res_blocks.")]
        self.assertTrue(block_keys)
        for key in block_keys:
            alias = key.replace(".res_blocks.", ".mlp_blocks.")
            raw[alias] = ema[alias] = raw[key]
            ema[key] = raw[key] + 1
        torch.save({"model_config": asdict(self.config), "model": raw, "model_ema": ema}, self.path)

        for weights, expected in [("ema", ema), ("raw", raw)]:
            model, _ = load_generator(self.path, weights=weights)
            loaded = model.state_dict()
            self.assertEqual(loaded.keys(), self.state.keys())
            for key in block_keys:
                self.assertTrue(torch.equal(loaded[key], expected[key]), key)

    def test_local_prefix_must_match_recorded_bytes(self):
        path = self.path.with_suffix(".txt")
        path.write_bytes(b"Example caption prefix.\r\n")
        prefix = read_caption_prefix(path)
        self.assertTrue(prefix.endswith("\r\n"))
        digest = prefix_checksum(prefix)
        torch.save({"model_config": asdict(self.config), "model_ema": self.state,
                    "prefix_sha256": digest}, self.path)
        model, _ = load_generator(self.path, prefix_hash=digest)
        self.assertFalse(model.training)
        with self.assertRaisesRegex(ValueError, "matching UTF-8"):
            load_generator(self.path, prefix_hash=prefix_checksum(prefix.rstrip()))

    def test_incompatible_checkpoint_fails(self):
        torch.save({"args": argparse.Namespace(loss_type="unknown"), "model": self.state}, self.path)
        with self.assertRaisesRegex(ValueError, "unknown"):
            load_generator(self.path, weights="raw")

    def test_incomplete_state_fails(self):
        self.state.pop("mask_token")
        torch.save({"model_config": asdict(self.config), "model": self.state}, self.path)
        with self.assertRaisesRegex(RuntimeError, "mask_token"):
            load_generator(self.path, weights="raw")
