# Inference timing

Run the commands from the repository root. Both write JSON to standard output.

## Inspect the paper measurements

```sh
python -m benchmarks.paper_timings
```

This command uses the Python standard library. It reads the paired per-video times, checks that the models share the same clip IDs, sample indices and seeds, and divides the baseline mean by the EnVid mean. It also prints the archived component and sampler-budget tables. The latter two CSVs contain aggregates already computed by the paper authors. [Measurement CSVs](../data/paper/)

| RTX 4090 measurement | Videos per model | Diffusion baseline | EnVid |
| --- | ---: | ---: | ---: |
| Main mean, seconds/video | 350 | 95.42 | 26.31 |
| Component profile total, seconds/video | 5 | 96.54 | 26.83 |
| Backbone within component profile | 5 | 25.84 | 25.71 |
| Sampling head within component profile | 5 | 70.00 | 0.42 |

The main run used 70 conditioning pairs and five samples per pair (25 frames, 256 × 256). Its synchronized timer covered generation from precomputed image/text conditioning through VAE decoding. The ratio of mean times was **3.63×**. Each video used 64 reveal steps for each of six generated latent frames, giving 384 head-sampling calls. Each baseline call ran 100 denoising evaluations. Each EnVid call ran the energy head once.

The separate five-video profile timed individual operations. The CSV records VAE decoding and text encoding as well as the backbone and head. The total is the recorded generation timer. Text was encoded before that timer started, and the sampler also did work outside the timed components. Read the total directly from its row.

The sampler-budget table reports quality and latency at the tested operating points. FVD uses valid outputs and divergence is the percentage of generation attempts that produced NaNs, out of 350 attempts per setting. The command reads these published values at their reported precision.

![OpenVid FVD against generation time. The three diffusion budgets use 10, 25 or 100 denoising evaluations. EnVid uses a single energy-head evaluation per reveal.](sampler_budget.svg)

With Matplotlib installed, regenerate the figure from `sampler_budget.csv`.

```sh
python -m benchmarks.paper_timings --figure benchmarks/sampler_budget.svg
```

## Profile one local generation

Supply an EnVid or DiffLoss checkpoint, compatible encoders, an image and a caption. The profiler uses the same checkpoint loader, image preprocessing, frozen encoders and latent sampler as `envid-generate`. [Installation and checkpoint instructions](../README.md)

```sh
python -m benchmarks.profile_inference \
  --checkpoint runs/train/checkpoint-last.pth \
  --vae weights/hunyuan --text-encoder weights/qwen \
  --image first-frame.jpg --prompt 'A kite rises above a field.' \
  --device cuda:0 --dtype auto --weights ema --seed 42 \
  --steps 64 --cfg 3 --temperature 1 > profile.json
```

With `--dtype auto`, a BF16-capable CUDA device uses BF16 for the VAE and generator autocast. Other devices default to FP32. Qwen computes its hidden states in FP32. For a CPU run, use `--device cpu --dtype float32`. Compatible small native checkpoints can exercise the same path.

The checkpoint selects the head. `--steps 64` requests 64 spatial reveals per generated latent frame for both models. With a DiffLoss checkpoint, `--denoising-steps` selects the reverse-diffusion timestep grid used inside each reveal. Omitting it uses the checkpoint setting, normally 100. The paper's reduced budgets used `--denoising-steps ddim25` and `--denoising-steps ddim10`. The `ddim` prefix selects an integer-stride grid. All three settings use ancestral DDPM sampling. Plain `25` and `10` select evenly spaced grids that include the final training timestep.

| JSON section | Measured work |
| --- | --- |
| `end_to_end` | One sample from reading the image through the decoded RGB tensor on the selected device. Model loading precedes this timer. Finite-value validation follows it. |
| `image_load_and_transfer` | Image read, RGB conversion, resize, normalization and transfer to the selected device/dtype. |
| `vae_encode_image`, `text_encode` | Conditioning-image VAE encode and caption tokenization plus Qwen encoding, respectively. |
| `sampling_and_decode` | Autoregressive sampling from the prepared conditioning through VAE decode. This is the corresponding scope for the main paper's per-video generation timer. |
| `backbone` | All `encode_tokens` calls, including calls that commit a frame to the attention cache. |
| `energy_head` | All `energy_head.sample` calls. An executed reveal samples a group of tokens with one call. |
| `diffloss_head` | All `diffloss.sample` calls for a DiffLoss checkpoint, including all reverse steps inside each call. |
| `vae_decode` | Entire latent clip decoded to RGB. |

Each section records wall-clock seconds and its actual call count. The JSON also reports the checkpoint `variant`, the selected `denoising_steps` grid and the total `denoiser_evaluations` observed at the inner network. For the paper's six generated latent frames and 64 reveals, a baseline profile with 100 diffusion steps should record 384 `diffloss_head` calls and 38,400 denoiser evaluations. EnVid has 384 `energy_head` calls and zero denoiser evaluations at the same spatial settings.

CUDA synchronizes the selected device before and after each timed region. The inner denoiser counter runs without a device synchronization. Per-region synchronization adds overhead. Parent times include nested sections, scheduling and other sampler work. The command measures one invocation after model loading, with no warm-up or MP4 encoding.

The paper used a 144-token instruction prefix. The release default uses a revised 126-token prefix with the intended Qwen tokenizer. Supply the same local UTF-8 instruction with `--prefix-file` when reproducing a custom or historical caption condition. The JSON includes the observed prefix length. Live timings describe the supplied checkpoint, hardware and runtime. The paper tables above come from the archived measurements.

## Checkpoint compatibility

We loaded the original DiffLoss epoch 59 EMA on an RTX 4090 and compared the full sampler against the research implementation for one image–caption pair. With identical archived image and caption embeddings, seed 0, CFG 3, temperature 1 and K=100, all seven latent frames matched bit for bit after 384 reveals and 38,400 denoiser evaluations.
