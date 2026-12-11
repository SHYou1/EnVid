# Conditioning drift and paired collapse

At the paper's subject-consistency threshold of 0.80, the diffusion baseline alone collapsed on 33 of 70 held-out OpenVid clips. EnVid alone collapsed on one. By frame 24, mean DINO similarity to the conditioning image had fallen to 0.315 for the baseline and 0.429 for EnVid. These diagnostics describe different properties of the same evaluation. A generated subject can stay consistent across frames while differing from the input image.

![Left, mean DINO similarity to the conditioning frame at five sampled frame indices. Right, baseline-only and EnVid-only collapse counts across four subject-consistency thresholds.](figures/conditioning_and_collapse.svg)

## Reproduce the results

From the repository root, run the table with Python 3.10+. It uses the standard library and writes CSV to standard output.

```sh
python analysis/diagnostics.py
```

To regenerate the SVG, install Matplotlib in your analysis environment. These commands use only the archived scores. A CPU is sufficient.

```sh
python -m pip install 'matplotlib>=3.6'
python analysis/diagnostics.py --figure analysis/figures/conditioning_and_collapse.svg
```

## How a clip enters the table

The paper generated five samples per model for each held-out conditioning clip. Within each model, the evaluation averaged the five VBench subject-consistency scores for that clip. A mean **strictly below** κ counts as a collapse. A mean equal to κ counts as coherent. Each clip contributes exactly one paired observation, so each row sums to 70. The two middle cells count failures unique to the named model. [Archived paired means](../data/paper/collapse_per_clip.csv)

| κ | Both coherent | Baseline only | EnVid only | Both collapsed | Corrected χ² | Two-sided p |
|---:|---:|---:|---:|---:|---:|---:|
| 0.75 | 30 | 34 | 0 | 6 | 32.03 | 1.52 × 10⁻⁸ |
| 0.80 | 21 | 33 | 1 | 15 | 28.26 | 1.06 × 10⁻⁷ |
| 0.85 | 11 | 29 | 2 | 28 | 21.81 | 3.02 × 10⁻⁶ |
| 0.90 | 3 | 20 | 2 | 45 | 13.14 | 2.90 × 10⁻⁴ |

Supplementary Table S5 uses the continuity-corrected McNemar test for paired binary outcomes. With baseline-only count *b* and EnVid-only count *e*, its statistic is `max(0, |b − e| − 1)² / (b + e)`. The upper-tail probability under χ² with one degree of freedom tests departures in either direction. With no discordant clips the script reports χ² = 0 and p = 1. All four thresholds give p < 0.001 in the paper cohort. The thresholds reuse the same clips.

## What the drift curve measures

At each reported index, supplementary Table S6 compares the generated frame with its conditioning image using DINO cosine similarity, averaged over the 70 clips. Frame zero is the decoded generated frame, so its similarity can fall below one. The markers show the five archived means and the lines connect them. The CSV contains neither per-clip features nor standard errors. The full-frame means over indices 1–24 in the paper (0.432 baseline, 0.598 EnVid) require the intervening frames. [Archived drift measurements](../data/paper/drift_dino_similarity.csv)

Lower motion can improve retention. On the same in-distribution five-sample evaluation at temperature 1 and CFG 3, VBench dynamic degree was 42.0% for the baseline and 7.7% for EnVid. The paired collapse result measures temporal self-coherence, while frame-wise DINO similarity measures retention of the conditioning content. Neither score assesses whether a requested action was performed correctly. [Archived VBench measurements](../data/paper/vbench_scores.csv)

## Analyze other paired scores

Run VBench on the baseline and EnVid samples for the same conditioning pairs. The pairing command reads the `inputs.json` and `subject_consistency_eval_results.json` files written in each evaluation directory. These commands use the same conditioning manifest for both models and expect five generated videos per pair. [Evaluation setup and manifest options](../evaluation/README.md)

```sh
python -m evaluation.vbench --pairs pairs.csv --generated-dir runs/baseline/videos \
  --samples-per-pair 5 --dimensions subject_consistency --output results/baseline
python -m evaluation.vbench --pairs pairs.csv --generated-dir runs/envid/videos \
  --samples-per-pair 5 --dimensions subject_consistency --output results/envid
python -m analysis.pair_scores --baseline results/baseline --envid results/envid \
  --output results/collapse_per_clip.csv
python analysis/diagnostics.py --collapse-csv results/collapse_per_clip.csv
```

Within each run the pairing command joins scores to the full video paths recorded in the inputs. Across runs it joins each exact `(image_name, prompt_en)` pair. Both result directories must use the same image path strings and prompt text. Different video roots and different manifest orders are supported. The command checks that both runs contain the same set of unique conditions, exactly five distinct scored videos per condition, and scores in [0, 1]. Computing the means from existing results uses only the Python standard library.

The new CSV contains the two means at full floating-point precision and sequential IDs assigned after sorting the exact pair keys. The IDs are local to this input set. Changes to paths, prompts or cohort membership can renumber them. Paths and prompts stay in the evaluation directories. The exporter writes to a new file and preserves existing outputs. A separately prepared CSV with the same three columns can also be passed directly to `diagnostics.py`.

For a two-panel figure from your evaluation, also pass its frame means using the drift CSV's `frame_index`, `baseline_dino_cos_sim`, and `envid_dino_cos_sim` columns.

```sh
python analysis/diagnostics.py --collapse-csv results/collapse_per_clip.csv \
  --drift-csv results/drift_dino_similarity.csv --figure results/diagnostics.svg
```
