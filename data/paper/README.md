# Paper measurements

These are the authors' measurements for the final epoch 59 EMA comparison in EnVid (ACCV 2026). All reported videos used the original 144-token text prefix. The source release uses a 126-token prefix. [Paper](https://openaccess.thecvf.com/content/ACCV2026/html/You_EnVid_Posterior-Aware_Energy_Scoring_for_Autoregressive_Image-to-Video_Generation_ACCV_2026_paper.html)

| File | Unit and interpretation |
| --- | --- |
| `timing.csv` | One row per generated video, timed on a single RTX 4090. Each model saw the same 70 stock-image inputs and five seeds per input (350 videos per model). Clip IDs replace prompt-derived filenames. `sample_index` runs from 0 to 4. |
| `component_breakdown.csv` | A **separate five-video** CUDA-synchronized profile. Seconds per video, averaged over five runs. The total includes work outside the four timed components. |
| `sampler_budget.csv` | Per-reveal sampling budget, rounded FVD, NaN rate and mean generation time at each operating point. OpenVid quality used 350 attempts per setting. FVD is over valid generations. The baseline uses respaced DDPM at 10 and 25 steps. |
| `vbench_scores.csv` | Eight VBench-I2V dimensions normalized to [0, 1]. `ood` is the stock-image suite, `in_dist` is held-out OpenVid. The main comparison uses CFG 3, temperature 1 and five samples per input. The guidance sweep uses one sample per prompt. |
| `ucf101_scores.csv` | Eight dimension scores, their mean and I3D FVD for zero-shot UCF-101 (70 conditions, five samples per condition and model). |
| `fvd.csv` | Official I3D feature extractor via cd-fvd, 16-frame clips at 256 × 256. Both models use the same 512 real OpenVid files as the reference. The historical driver used cd-fvd's default 2,048 generated windows, cycling through 350 generated files. See the [FVD protocols](../../evaluation/README.md) before comparing a new score with the paper. |
| `collapse_per_clip.csv` | Paired subject-consistency scores for 70 held-out OpenVid inputs. Each score averages five generated samples. Anonymous IDs are local to the OpenVid cohort. |
| `drift_dino_similarity.csv` | Mean cosine similarity of the generated frame's DINO embedding with the conditioning image across the 70 OpenVid inputs. The measurements are at frames 0, 6, 12, 18 and 24. |

`timing.csv` keeps duration and sample identity from the paper's per-video timing data. Anonymous IDs preserve pairing within each cohort. OpenVid and stock-image IDs refer to different inputs. The tables contain measurements only.

## Quantitative results

<table>
<thead><tr><th rowspan="2">Metric</th><th colspan="2">OpenVid</th><th colspan="2">VBench-I2V (stock)</th><th colspan="2">UCF-101</th></tr>
<tr><th>DiffLoss</th><th>EnVid</th><th>DiffLoss</th><th>EnVid</th><th>DiffLoss</th><th>EnVid</th></tr></thead>
<tbody>
<tr><th>VBench mean ↑</th><td align="right">0.701</td><td align="right"><strong>0.706</strong></td><td align="right"><strong>0.685</strong></td><td align="right">0.654</td><td align="right">0.641</td><td align="right"><strong>0.656</strong></td></tr>
<tr><th>I2V subject ↑</th><td align="right">0.882</td><td align="right"><strong>0.946</strong></td><td align="right"><strong>0.881</strong></td><td align="right">0.861</td><td align="right">0.818</td><td align="right"><strong>0.872</strong></td></tr>
<tr><th>I2V background ↑</th><td align="right">0.898</td><td align="right"><strong>0.951</strong></td><td align="right"><strong>0.895</strong></td><td align="right">0.884</td><td align="right">0.836</td><td align="right"><strong>0.889</strong></td></tr>
<tr><th>Subject consistency ↑</th><td align="right">0.730</td><td align="right"><strong>0.855</strong></td><td align="right"><strong>0.693</strong></td><td align="right">0.641</td><td align="right">0.577</td><td align="right"><strong>0.665</strong></td></tr>
<tr><th>Background consistency ↑</th><td align="right">0.876</td><td align="right"><strong>0.928</strong></td><td align="right"><strong>0.854</strong></td><td align="right">0.836</td><td align="right">0.811</td><td align="right"><strong>0.836</strong></td></tr>
<tr><th>Motion smoothness ↑</th><td align="right">0.976</td><td align="right"><strong>0.989</strong></td><td align="right"><strong>0.969</strong></td><td align="right">0.959</td><td align="right">0.959</td><td align="right"><strong>0.966</strong></td></tr>
<tr><th>Dynamic degree ↑</th><td align="right"><strong>0.420</strong></td><td align="right">0.077</td><td align="right"><strong>0.303</strong></td><td align="right">0.211</td><td align="right"><strong>0.371</strong></td><td align="right">0.337</td></tr>
<tr><th>Aesthetic quality ↑</th><td align="right">0.370</td><td align="right"><strong>0.430</strong></td><td align="right"><strong>0.367</strong></td><td align="right">0.348</td><td align="right">0.293</td><td align="right"><strong>0.313</strong></td></tr>
<tr><th>Imaging quality ↑</th><td align="right">0.459</td><td align="right"><strong>0.474</strong></td><td align="right"><strong>0.519</strong></td><td align="right">0.491</td><td align="right"><strong>0.459</strong></td><td align="right">0.368</td></tr>
<tr><th>FVD ↓</th><td align="right">1257.3</td><td align="right"><strong>524.9</strong></td><td>—</td><td>—</td><td align="right">3719</td><td align="right"><strong>2111</strong></td></tr>
</tbody>
</table>

The VBench mean averages the eight dimensions. Bold entries mark the better score within each dataset. The stock-image suite has no reference videos for FVD.

Run `python scripts/paper_table.py --table quantitative` to regenerate this text table from the dimension scores and FVD measurements. The original paper summary with time per video and head evaluations remains available with `python scripts/paper_table.py`. See [profiling](../../benchmarks/README.md) and [collapse and drift](../../analysis/README.md) for the underlying timing and paired analyses.

For stock-image EnVid I2V subject, the archived score is 0.861485. Direct rounding to three decimals gives 0.861, as reported in the paper. The poster displays 0.862.
