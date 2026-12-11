# EnVid

**Posterior-Aware Energy Scoring for Autoregressive Image-to-Video Generation**

SeokHo You and HyunJin Kim · ACCV 2026

[Paper](https://openaccess.thecvf.com/content/ACCV2026/html/You_EnVid_Posterior-Aware_Energy_Scoring_for_Autoregressive_Image-to-Video_Generation_ACCV_2026_paper.html) · [Method](#code-flow) · [Train](#train) · [Generate](#generate)

## Introduction

EnVid is an autoregressive image-to-video model. Given a reference image and a caption, it generates one latent frame at a time and fills each frame in groups of spatial tokens. Our study asks how to sample those tokens efficiently while preserving the scene in the reference image.

- **Posterior-aware training.** At each masked position, the energy score compares two predictions from the model with 32 target samples from the frozen video VAE posterior. The loss rewards predictions that fit the targets while encouraging variation between the two model draws.
- **One head call per reveal.** The backbone reads the caption, earlier frames and visible tokens. Given that context and fresh noise, the energy head samples the next group in one pass. The controlled DiffLoss baseline uses 100 denoising steps for the same group.
- **Inference speed and quality.** On one RTX 4090, mean generation time fell from 95.4 to 26.3 seconds per 25-frame video (**3.63× faster**). On held-out OpenVid, FVD fell from 1257.3 to 524.9 (**58.3% lower**).

## Qualitative results

[![Five held-out OpenVid scenes. Each row shows the conditioning photograph, four diffusion-baseline frames, and four EnVid frames.](assets/readme/qualitative-openvid.png)](assets/readme/qualitative-openvid.png)

Each row uses the same image, caption and seed for both models. From left to right, the columns show the input image, the DiffLoss baseline we trained for this study (based on [VideoMAR, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/5255f5dcf1bd6532aed9470bb556c64a-Abstract-Conference.html)), and **EnVid**. Each model shows frames **6, 12, 18 and 24** of a 25-frame clip. Click the comparison to inspect it at full resolution.

## Quantitative results

Both models were trained from scratch on 83,469 clips with the same frame-causal backbone, frozen video VAE and training schedule. The DiffLoss generator has 1.394B trainable parameters and EnVid has 1.417B. Each reported domain used 70 conditioning pairs with five samples per pair and model.

[![Poster table comparing the controlled DiffLoss baseline and EnVid across OpenVid, the VBench-I2V stock-image suite, and UCF-101.](assets/readme/quantitative-results.png)](assets/readme/quantitative-results.png)

EnVid leads on seven of eight dimensions on OpenVid and six on zero-shot UCF-101. The baseline leads on all eight stock-image dimensions. [Text table and rounding note](data/paper/README.md#quantitative-results)

### Inference efficiency

Single-GPU timing averages 350 stock-image videos per model at 256 × 256 and 25 frames. Both models peaked at about 20.5 GB.

[![Five-video component profile on RTX 4090. Backbone times are 25.84 s and 25.71 s. The token-sampling head takes 70.00 s for the baseline and 0.42 s for EnVid.](assets/readme/inference-profile.png)](assets/readme/inference-profile.png)

The poster's component profile averages **five videos** separately from the 350-video timing above. Almost all of the time difference comes from the token-sampling head. [Measurement tables and protocols](data/paper/README.md)

**Motion–consistency trade-off.** On OpenVid, EnVid's dynamic degree was 0.077, compared with 0.420 for the baseline. Raising EnVid's inference temperature from 1.0 to 1.5 increased dynamic degree to 0.700, while subject consistency fell from 0.855 to 0.579 and FVD rose from 525 to 3,468.

The poster examples and paper metrics use the historical 144-token instruction. Both variants in this release default to a revised 126-token instruction. [Caption conditioning](#caption-conditioning)

## Code flow

[![EnVid framework. A frame-causal backbone conditions the energy head. Training compares noisy model draws with video VAE posterior targets, and inference progressively fills each latent frame.](assets/readme/envid-framework.png)](assets/readme/envid-framework.png)

For each masked token, the energy score compares **two model draws** with **32 targets** drawn from the frozen VAE posterior. One loss term draws predictions toward the targets, and the other rewards spread between the model draws. At inference the head takes the backbone state and fresh noise for each reveal. DiffLoss shares the backbone and reveal order, and runs 100 denoising steps inside each reveal in the main comparison.

<details>
<summary>Training and generation, stage by stage</summary>

| Stage | Training | Generation |
| --- | --- | --- |
| Inputs | Read a random contiguous clip, center-crop and resize. Compute Qwen hidden states for the prefixed caption. | Resize the whole input image. Encode the caption with the same prefix, keep its 300 user-token positions and padding mask. |
| Frozen VAE | Sample the video posterior once for the input. Retain the scaled mean and log variance for the score. | Use the posterior mode of the first image. A 25-frame clip has seven latent frames, each a 16 × 16 grid of 32-channel tokens. |
| Backbone | Select one target frame after the first. Mask positions in it. Self-attention can see the previous frames and visible positions in the current frame. Cross-attention uses the caption. | Prefill the first latent frame. Reveal tokens in each subsequent frame using a cosine schedule. Cache completed frames for the next frame. |
| Energy head | At masked sites, compare two model samples with 32 posterior samples. Backpropagate the energy score through the head and backbone. | Interpolate conditional and unconditional hidden states, then apply the noise-conditioned head once per reveal. The default clip takes 6 × 64 head calls. Decode all seven latent frames together to RGB. |
| DiffLoss head | Use sampled VAE tokens as targets. Draw noise and timesteps for the repeated prefix, average the masked epsilon loss and learned-variance bound, and apply the historical 10× loss scale. | At each reveal, run ancestral reverse steps. Apply CFG to the predicted noise at each step and keep the learned variance of each branch. |

`data.py` handles media, `encoders.py` owns the frozen models, and `model.py` selects one head for the backbone in `attention.py`. The energy head lives in `energy.py`. The diffusion head and noise schedule live in `diffloss.py` and `diffusion_schedule.py`. `sampling.py` implements the reveal loop. `checkpoint.py` strictly loads inference weights.

</details>

## Explore the measurements

From a checkout, reproduce the quantitative results from the measurement CSVs, along with the timing and collapse summaries with Python's standard library. These commands use the included numerical measurements and require no checkpoints, videos or GPU.

```sh
python scripts/paper_table.py --table quantitative
python -m benchmarks.paper_timings
python analysis/diagnostics.py
```

| Research question | Code and evidence |
| --- | --- |
| Where did inference time go? | Run the [live profiler or aggregate historical timings](benchmarks/README.md). In a separate five-video profile, backbone time was 25.84 s vs. 25.71 s and token-head time was 70.00 s vs. 0.42 s. [Quality versus sampler budget](benchmarks/sampler_budget.svg) |
| How were generated videos evaluated? | [Pair videos with their conditioning images and run VBench-I2V or I3D FVD](evaluation/README.md). Re-scoring the original OpenVid videos with the paper protocol reproduced both archived FVD values. |
| On which inputs do the models lose consistency? | [Rebuild the paired collapse tables and conditioning-drift plot](analysis/README.md). At a 0.80 subject-consistency threshold, 33 inputs collapsed only for the baseline, one only for EnVid, and 15 for both. |

![Paired collapse counts on 70 OpenVid inputs and DINO similarity to the conditioning image over time](analysis/figures/conditioning_and_collapse.svg)

The plot CLIs can regenerate both figures with Matplotlib (`python -m pip install '.[plots]'` from this checkout). VBench and cd-fvd run in separate evaluation environments. [Evaluation setup](evaluation/README.md)

## Install

Use Python 3.10+ and install PyTorch for your GPU first. From this directory:

```sh
python -m pip install .
```

This release includes source code, paper measurements and the poster figures shown above. Follow the [training instructions](#train) to create a checkpoint for either generator. Obtain the frozen encoders separately and pass their model IDs or local directories to both commands. For the VAE, either the pipeline directory containing `vae/` or the VAE directory itself is supported. [Qwen text encoder](https://huggingface.co/mit-han-lab/Qwen2-VL-1.5B-Instruct) · [HunyuanVideo 1.5 VAE](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v/tree/main/vae).

## Generate

```sh
envid-generate --checkpoint runs/envid/checkpoint-last.pth \
  --vae weights/hunyuan --text-encoder weights/qwen \
  --image first-frame.jpg --prompt 'A branch of red berries among autumn leaves.' \
  --seed 0 --output runs/sample.mp4
```

The same command detects DiffLoss from its checkpoint:

```sh
envid-generate --checkpoint runs/diffloss/checkpoint-last.pth \
  --vae weights/hunyuan --text-encoder weights/qwen \
  --image first-frame.jpg --prompt 'A branch of red berries among autumn leaves.' \
  --steps 64 --denoising-steps 100 --seed 0 --output runs/baseline.mp4
```

`--steps` controls spatial reveals per generated latent frame for both models. `--denoising-steps` controls the inner DDPM schedule for DiffLoss. The paper used `100` for the main baseline and the integer-stride grids `ddim25` and `ddim10` for the reduced-budget quality comparison. The latter names describe timestep selection for **ancestral DDPM**. With six generated frames and 64 reveals the main baseline calls its denoising MLP 38,400 times, versus 384 direct energy-head calls for EnVid.

Generation uses EMA weights by default. The historical EnVid checkpoint stored the energy head’s residual blocks under two names. The paper’s inference code loaded online weights for those four blocks from `mlp_blocks`. This release loads their saved EMA values from `res_blocks`, so samples from that checkpoint can differ from the paper’s. Use `--weights raw` to select online weights for the entire model.

The paper used 25 frames at 256 × 256, 12 fps, 64 reveals per generated latent frame, linear CFG up to 3.0 and temperature 1.0. For a batch, replace `--image` and `--prompt` with `--pairs pairs.csv --samples 5` and pass an output directory. The CSV columns are `image,prompt`. Relative image paths resolve from the CSV directory or `--image-root`. Seed numbering restarts for each pair. CSV output filenames follow the original sanitized caption and sample index. Duplicate output names are reported before generation. Add `--skip-existing` to resume a batch with the same inputs and settings.

## Train

Prepare a CSV with `video,caption` columns and clips containing at least 25 consecutive frames. Supply the shuffled manifest in its intended order. Relative paths are resolved under `--video-root`. For flattened datasets, a missing relative path can use the root-level file with the same name if the mapping is unambiguous. Missing files are filtered before splitting. Training and validation must refer to distinct video files. The final rows form the validation set, capped at one fifth of the available clips for small datasets. Short or unreadable clips are retried within their own split. The paper run used 83,469 training clips followed by 1,024 validation clips. The paper used AdamW, an absolute peak learning rate of 0.0001, two warmup epochs, 60 epochs and EMA decay 0.999 for both variants.

```sh
torchrun --standalone --nproc-per-node=2 -m envid.train --variant envid \
  --csv data/clips.csv --video-root data/videos \
  --vae weights/hunyuan --text-encoder weights/qwen --output-dir runs/envid

envid-train --variant diffloss \
  --csv data/clips.csv --video-root data/videos \
  --vae weights/hunyuan --text-encoder weights/qwen --output-dir runs/diffloss
```

The default variant is EnVid. Its paper run used two RTX PRO 6000 GPUs at two clips per rank. DiffLoss used one H100 at four clips per rank. The baseline MLP has three residual blocks of width 1280, a 1000-timestep cosine training schedule and a diffusion batch multiplier of four. Both commands train the shared backbone and their selected head. Use `envid-train` on one device or `torchrun` for distributed training. To resume the baseline at an epoch boundary, add `--resume runs/diffloss/checkpoint-last.pth` to its command. Resume uses the saved variant. To continue in an existing run directory, use its own `checkpoint-last.pth`. To branch from a different checkpoint, choose an output directory without prior training artifacts. The full native checkpoint includes the optimizer, scaler and EMA. Snapshots named `checkpoint-epN.pth` can be passed directly to the generation command. To train a smaller backbone, pass a JSON file of ModelConfig overrides with `--model-config`. Keep the text and VAE dimensions compatible with your encoders.

### Caption conditioning

The built-in caption prefix is shared across variants. To use a different local instruction, pass `--prefix-file path/to/instruction.txt` to train, generate and profile. The file is read as UTF-8, preserving whitespace. To compare the historical checkpoints against the paper pipeline, use the exact original instruction from your own setup. New native checkpoints record the instruction's SHA-256 and check it on resume and CLI inference. Older checkpoints lack this metadata. The CLI uses the release instruction unless a file is supplied.

## Tests

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The tests create temporary checkpoints from small models to check saving, loading and resuming training. They also cover DiffLoss training and sampling. No pretrained checkpoint download is required. [Third-party notices](THIRD_PARTY_NOTICES.md)
