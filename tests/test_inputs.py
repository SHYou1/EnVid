import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from envid.data import VideoDataset, load_image, write_video
from envid.encoders import FrozenEncoders


class DataTests(unittest.TestCase):
    def test_video_write_failure_and_destination_race_preserve_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "clip.mp4"
            video = torch.zeros(1, 3, 16, 16)

            def interrupted(path, frames, *, fps):
                Path(path).write_bytes(b"partial mp4")
                raise OSError("interrupted")

            with patch("envid.data.imageio.mimsave", side_effect=interrupted):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    write_video(target, video, fps=12)
            self.assertEqual(list(root.iterdir()), [])

            def raced_write(path, frames, *, fps):
                Path(path).write_bytes(b"new mp4")
                target.write_bytes(b"other writer")

            with patch("envid.data.imageio.mimsave", side_effect=raced_write):
                with self.assertRaises(FileExistsError):
                    write_video(target, video, fps=12)
            self.assertEqual(list(root.iterdir()), [target])
            self.assertEqual(target.read_bytes(), b"other writer")

    def test_image_resizes_whole_rgb_frame_but_dataset_center_crops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.zeros((64, 128, 3), dtype=np.uint8)
            pixels[..., 0] = 255
            pixels[:, 32:96] = (0, 0, 255)
            Image.fromarray(pixels).save(root / "frame.png")
            image = load_image(root / "frame.png", 32, 32)
            self.assertEqual(tuple(image.shape), (3, 32, 32))
            self.assertEqual(image[:, 0, 0].tolist(), [1, -1, -1])
            self.assertEqual(image[:, 16, 16].tolist(), [-1, -1, 1])

            frame = torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1
            write_video(root / "clip.mp4", frame.repeat(5, 1, 1, 1), fps=12)
            (root / "corrupt.mp4").write_bytes(b"invalid video")
            with (root / "openvid.csv").open("w", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(["video", "caption", "motion score"])
                rows.writerow(["video/clip.mp4", "blue, with red borders", 2.0])
                rows.writerow(["missing.mp4", "missing training row", 1.0])
                rows.writerow(["corrupt.mp4", "corrupt training row", 1.0])
            with self.assertWarnsRegex(UserWarning, "1.*missing"):
                dataset = VideoDataset(root / "openvid.csv", root, frames=5, height=32, width=32)
            clip, caption = dataset[0]
            self.assertEqual((len(dataset), caption), (2, "blue, with red borders"))
            self.assertEqual(tuple(clip.shape), (5, 3, 32, 32))
            self.assertTrue((clip[:, 2, :, 2:-2] > 0.9).all())
            self.assertTrue((clip[:, :2, :, 2:-2] < -0.9).all())
            with self.assertRaisesRegex(RuntimeError, "corrupt.mp4"):
                dataset[1]

    def test_all_missing_reports_root_and_missing_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "openvid.csv"
            manifest.write_text("video,caption\nmissing.mp4,a red flower\n")
            with self.assertRaisesRegex(ValueError, "1.*missing"):
                VideoDataset(manifest, root, frames=5, height=32, width=32)

    def test_csv_subdirectory_wins_over_same_named_root_video(self):
        from envid.train import TrainingConfig, get_loaders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            for folder, level in [(root, 1.), (root / "nested", -1.)]:
                write_video(folder / "same.mp4", torch.full((5, 3, 32, 32), level), fps=12)
            manifest = root / "clips.csv"
            manifest.write_text("video,caption\n" + "same.mp4,white\n" * 4 + "nested/same.mp4,black\n")
            dataset = VideoDataset(manifest, root, frames=5, height=32, width=32)
            cfg = TrainingConfig(batch_size=1, workers=0, val_samples=1)
            train, val = get_loaders(dataset, cfg, torch.device("cpu"), 0, 1)
            for partition, label, level in [(train, "white", 1.), (val, "black", -1.)]:
                pixels, caption = partition.dataset[0]
                self.assertEqual(caption, label)
                self.assertAlmostEqual(pixels.mean().item(), level, places=2)

    def test_ambiguous_flattened_paths_fail_in_either_csv_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "same.mp4").touch()
            manifest = root / "clips.csv"
            for a, b in [("same.mp4", "nested/same.mp4"), ("a/same.mp4", "b/same.mp4")]:
                for first, second in [(a, b), (b, a)]:
                    with self.subTest(first=first, second=second):
                        manifest.write_text(f"video,caption\n{first},one\n{second},two\n")
                        with self.assertRaisesRegex(ValueError, "[Aa]mbiguous.*same.mp4"):
                            VideoDataset(manifest, root, frames=5, height=32, width=32)

    def test_training_and_validation_reject_aliases_of_the_same_file(self):
        from envid.train import TrainingConfig, get_loaders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train.mp4").touch()
            (root / "val.mp4").hardlink_to(root / "train.mp4")
            manifest = root / "clips.csv"
            manifest.write_text("video,caption\n" + "train.mp4,one\n" * 4 + "val.mp4,two\n")
            dataset = VideoDataset(manifest, root, frames=5, height=32, width=32)
            cfg = TrainingConfig(batch_size=1, workers=0, val_samples=1)
            with self.assertRaisesRegex(ValueError, "training and validation"):
                get_loaders(dataset, cfg, torch.device("cpu"), 0, 1)

    def test_flattened_name_cannot_claim_another_rows_linked_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scene").mkdir()
            actual = root / "scene" / "clip.mp4"
            actual.touch()
            (root / "clip.mp4").hardlink_to(actual)
            manifest = root / "clips.csv"
            manifest.write_text("video,caption\nscene/clip.mp4,one\nmissing/clip.mp4,two\n")
            with self.assertRaisesRegex(ValueError, "[Aa]mbiguous.*clip.mp4"):
                VideoDataset(manifest, root, frames=5, height=32, width=32)

    def test_training_and_validation_replacements_stay_inside_each_split(self):
        from envid.train import TrainingConfig, get_loaders

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, level in [("train", -1.), ("val", 1.)]:
                pixels = torch.full((5, 3, 64, 64), level)
                write_video(root / f"{label}.mp4", pixels, fps=12)
                (root / f"{label}-bad.mp4").write_bytes(b"invalid video")
            manifest = root / "openvid.csv"
            with manifest.open("w", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(["video", "caption"])
                rows.writerow(["train-bad.mp4", "bad train"])
                rows.writerows([["train.mp4", "train"]] * 7)
                rows.writerow(["val-bad.mp4", "bad val"])
                rows.writerow(["val.mp4", "val"])
            dataset = VideoDataset(manifest, root, frames=5, height=32, width=32)
            config = TrainingConfig(val_samples=2, batch_size=1, workers=0)
            loaders = get_loaders(dataset, config, torch.device("cpu"), rank=0, world_size=1)
            for loader, label, level in zip(loaders, ("train", "val"), (-1., 1.)):
                with self.assertWarnsRegex(UserWarning, f"{label}-bad.mp4"):
                    pixels, caption = loader.dataset[0]
                self.assertEqual(caption, label)
                self.assertLess(abs(pixels.mean().item() - level), 0.05)


class FrozenEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from diffusers import AutoencoderKLHunyuanVideo15
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2Model

        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        vae = AutoencoderKLHunyuanVideo15(
            block_out_channels=(32, 32, 32), latent_channels=4, layers_per_block=1,
            temporal_compression_ratio=2, spatial_compression_ratio=4, scaling_factor=1.5,
        )
        vae.save_pretrained(root / "vae")
        vocab = {"[PAD]": 0, "[UNK]": 1, "red": 2, "car": 3, "Given": 4}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]",
        ).save_pretrained(root / "text")
        config = Qwen2Config(
            vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        )
        Qwen2Model(config).save_pretrained(root / "text")
        cls.encoders = FrozenEncoders(root, root / "text", device="cpu", dtype=torch.float32)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_training_posterior_and_deterministic_image_context(self):
        encoders = self.encoders
        video = torch.rand(1, 5, 3, 16, 16) * 2 - 1
        with torch.no_grad():
            posterior = encoders.vae.encode(video.transpose(1, 2).contiguous()).latent_dist
            torch.manual_seed(17)
            expected_sample = posterior.sample()
            torch.manual_seed(17)
            sample, mean, logvar = encoders.encode_video(video)
            for result, expected in (
                (sample, expected_sample * 1.5), (mean, posterior.mean * 1.5),
                (logvar, posterior.logvar + 2 * math.log(1.5)),
            ):
                self.assertEqual(tuple(result.shape), (1, 3, 4, 4, 4))
                torch.testing.assert_close(result, expected.transpose(1, 2))
                self.assertFalse(result.requires_grad)
            expected_decoded = encoders.vae.decode(mean.transpose(1, 2) / 1.5).sample
            torch.testing.assert_close(encoders.decode_video(mean), expected_decoded.transpose(1, 2))
            expected_image = encoders.vae.encode(video[:, 0, :, None]).latent_dist.mode()
        context = encoders.encode_image(video[:, 0])
        torch.testing.assert_close(context, expected_image.transpose(1, 2) * 1.5)
        torch.testing.assert_close(context, encoders.encode_image(video[:, 0]))
        with self.assertRaisesRegex(ValueError, "frames"):
            encoders.encode_video(video[:, :4])

    def test_caption_mask_includes_only_user_tokens(self):
        text, mask = self.encoders.encode_text(["red car", "", "car [PAD]"])
        self.assertEqual(tuple(text.shape), (3, 300, 16))
        self.assertEqual((text.dtype, mask.dtype), (torch.float32, torch.bool))
        self.assertEqual(mask.sum(1).tolist(), [2, 0, 1])
        self.assertFalse(text.requires_grad)
        self.assertTrue(torch.isfinite(text).all())
