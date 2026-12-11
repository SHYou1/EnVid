# Evaluate generated videos

Use VBench-I2V to score generated MP4s against their conditioning images. Use FVD to compare the generated and real video distributions. Both drivers read your own media and write results to a new location.

## Environments

Run the commands from the checkout. Each metric uses its own evaluation environment. EnVid training and generation can keep their existing dependencies.

| Driver | Metric packages | Runtime used for the backend smoke |
| --- | --- | --- |
| VBench-I2V | `vbench==0.1.5`, `dreamsim==0.2.1` | Python 3.10, PyTorch 2.4.1, torchvision 0.19.1, decord 0.6.0, pyiqa 0.1.10, peft 0.5.0 |
| I3D FVD | `cd-fvd==0.1.1`, `av==12.3.0` | Python 3.8, PyTorch 2.4.1, torchvision 0.19.1, SciPy 1.9.1 |
| Pair validation only | Pillow | No metric backend or weights required |

In a separate environment for each backend, install a matching PyTorch/torchvision pair and the metric packages. VBench's release requests Transformers 4.33.2. For the I3D environment, use a SciPy version that accepts the `disp` parameter to `sqrtm` (e.g. 1.9.1 in the tested runtime). The versions above describe existing installations used for verification. A clean dependency installation was not exercised here. [VBench](https://github.com/Vchitect/VBench) · [DreamSim](https://github.com/ssundaram21/dreamsim) · [cd-fvd](https://github.com/songweige/content-debiased-fvd)

```sh
# In the VBench environment after installing PyTorch and torchvision
python -m pip install 'vbench==0.1.5' 'dreamsim==0.2.1' 'pyiqa==0.1.10' 'peft==0.5.0'

# In the separate I3D environment with a matching torchvision VideoClips backend
python -m pip install 'cd-fvd==0.1.1' 'av==12.3.0' 'scipy==1.9.1'
```

Use trusted model weights from the upstream projects. Upstream tools may download missing resources on first use. VBench uses its own cache, PyTorch Hub and CLIP caches. DreamSim 0.2.1 also looks for `models/` in the working directory. To reuse an existing DreamSim cache, run from its parent with the checkout on `PYTHONPATH`. The `--local-models` option selects VBench's local cache layout, which can still fetch missing weights.

## VBench-I2V

Both checkpoint variants use the same generator and evaluation interface. For a paired comparison, generate both sets from the same conditioning CSV, seed and caption prefix:

```sh
for variant in envid diffloss; do
  envid-generate --checkpoint "runs/$variant/checkpoint-last.pth" \
    --vae weights/hunyuan --text-encoder weights/qwen --pairs conditions.csv \
    --steps 64 --samples 5 --seed 42 --output "runs/$variant/videos"
done
```

For an `envid-generate --pairs conditions.csv --samples 5 --output runs/generated` batch, pass the same CSV and sample count. If generation used `--image-root`, supply the same directory here. Preparation uses the generator's filename convention and checks that every requested output exists.

```sh
python -m evaluation.vbench --pairs conditions.csv \
    --generated-dir runs/generated --samples-per-pair 5 \
    --output runs/vbench
```

For a single generation or arbitrary filenames, create a CSV with one row per generated MP4. Paths are relative to the CSV. An existing generation JSON with `videos` records containing `image`, `prompt` and `out_path` also works. A shard manifest covers only that shard. For a sharded run with a common output directory, use the complete conditioning CSV and `--pairs`.

```csv
image,prompt,video
conditions/frame.png,Example prompt,runs/single.mp4
```

```sh
python -m evaluation.prepare --manifest samples.csv --output runs/inputs.json
python -m evaluation.vbench --manifest samples.csv --output runs/vbench-single
```

The optional preparation command accepts either input format and exports the resolved VBench groups for inspection. The portable input is the CSV. The exported JSON uses absolute paths on the machine where scoring runs. Supply the same RGB conditioning images used for generation. For the paper's OpenVid and UCF inputs those were square center-cropped first frames resized to 256 × 256 before generation. Preparation verifies image files, pair counts when requested, and uniqueness of MP4 paths. Video decoding happens in the scoring backend.

VBench reads the explicit video list for each image and prompt. An absolute image path directs its I2V scorer to the corresponding conditioning image, including when different images share a filename or caption. Each dimension writes upstream per-video results. The driver checks that each expected video has a finite score, updates `summary.json` after each dimension, and exits with a nonzero status if a dimension failed. Choose a new result directory for each invocation.

The default runs the paper's eight dimensions on CUDA. VBench 0.1.5 initializes DreamSim for `i2v_background` on CUDA. The following command runs the seven CPU-supported dimensions.

```sh
python -m evaluation.vbench --manifest samples.csv --output runs/vbench-cpu --device cpu \
    --dimensions i2v_subject subject_consistency background_consistency \
    motion_smoothness dynamic_degree aesthetic_quality imaging_quality
```

The paper used 70 conditioning pairs per domain with five generated videos per pair and model. The domains were held-out OpenVid and the VBench 1:1 stock-image suite, with an additional zero-shot UCF-101 evaluation. The eight scores compare models under these conditions. Camera motion requires additional camera labels. [Paper measurements](../data/paper/README.md)

## I3D FVD

Put generated and real reference videos in separate directories. Each set needs at least two decodable files with at least 16 frames per file. Paper generations used 25-frame clips. Both protocols use contiguous 16-frame RGB windows, resize the short side to 256 and center-crop to 256 × 256 using cd-fvd preprocessing. Its I3D extractor then resizes inputs internally to 224 × 224.

```sh
python -m evaluation.fvd --generated-dir runs/generated --reference-dir reference \
    --protocol one-per-file --seed 42 --output runs/fvd-once.json

python -m evaluation.fvd --generated-dir runs/generated --reference-dir reference \
    --protocol paper --seed 42 --output runs/fvd-paper.json
```

| Protocol | Reference sampling | Generated sampling |
| --- | --- | --- |
| `one-per-file` (default) | One uniform window per file | One uniform window per file, visiting the sorted input list once |
| `paper` | One shuffled pass | The historical cd-fvd 0.1.1 budget of 2,048 feature windows. With the paper's 350 files, the loader cycles through the generated set, sampling new window starts on later passes. |

Both protocols accept `--device cpu`. The paper path uses the package's random clip selector, torchvision VideoClips, four loader workers and batch size 16. It rebuilds the index from media paths in memory. The result JSON records unique file counts, actual feature-window counts, extractor version, batch size, and seed. The paper driver originally supplied 512 real files and 350 distinct generated files per model. OpenVid references came from the held-out validation set. UCF references came from the selected 70 classes and excluded the conditioning clips. The stock-image domain has no real-video reference set.

For comparisons, keep reference files, seed, protocol and software versions fixed. The paper mode recreates the historical sampling budget and algorithm. Media order, decoders, cached clip indices in earlier runs, and RNG versions can affect the windows selected and the resulting FVD. The per-file and repeated-window scores have different sampling distributions. [Paper measurements](../data/paper/README.md)

### Replay on the original OpenVid videos

We ran `--protocol paper --seed 42` with cd-fvd 0.1.1 and its I3D weights on an RTX 4090. The input was the archived RGB video collection from the 144-token runs. The evaluator rebuilt the clip index from those files. Both scores matched the archived evaluator output to its stored precision.

| Model | Reference files | Generated files | Generated windows | Archived FVD | Recomputed FVD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diffusion baseline | 512 | 350 | 2,048 | 1257.3393 | 1257.3393 |
| EnVid | 512 | 350 | 2,048 | 524.8793 | 524.8793 |
