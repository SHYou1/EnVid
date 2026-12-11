# Third-party notices

| Source | Use in EnVid | License |
| --- | --- | --- |
| [Step-Video-T2V](https://github.com/stepfun-ai/Step-Video-T2V) | Adapted transformer blocks and attention | [MIT](licenses/Step-Video-T2V.txt). Copyright 2025 StepFun Inc. All Rights Reserved. |
| [EAR](https://github.com/shaochenze/EAR/blob/9256a9f450a6d52c4d22e72ea0e1b5f8b415dad1/models/scoreloss.py) | Adapted residual MLP blocks and inference-temperature scaling | [MIT](licenses/MAR-EAR.txt) |
| [MAR](https://github.com/LTH14/mar/blob/main/models/diffloss.py) | Reference for the DiffLoss MLP and checkpoint layout | [MIT](licenses/MAR-EAR.txt) |
| [OpenAI improved-diffusion](https://github.com/openai/improved-diffusion) | Reference for the cosine schedule, learned-variance loss and ancestral DDPM updates | [MIT](licenses/improved-diffusion.txt) |
| [CALM](https://github.com/shaochenze/calm/blob/27cdb3c7417f50587f1fea791f90621fb506fc6d/models/modeling_energy.py#L191-L208) | Adapted `energy_score` loss for posterior targets | [MIT](licenses/CALM.txt) (repository), [Apache 2.0](licenses/Apache-2.0.txt) (source file). Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved. |
| [Diffusers](https://github.com/huggingface/diffusers) | HunyuanVideo 1.5 VAE loaded at runtime | [Apache 2.0](licenses/Apache-2.0.txt) |

We referenced [Ming-VideoMAR](https://github.com/inclusionAI/Ming-VideoMAR/tree/8bfba0518c4efd626da2eddf81d3fed04b6a48fa) for frame-causal decoding and checkpoint layout.

The original research baseline used a separate [DiT diffusion package](https://github.com/facebookresearch/DiT/tree/main/diffusion) licensed under [CC BY-NC 4.0](https://github.com/facebookresearch/DiT/blob/main/LICENSE.txt). This release implements the required DDPM operations in `envid/diffusion_schedule.py` and `envid/diffloss.py`.
