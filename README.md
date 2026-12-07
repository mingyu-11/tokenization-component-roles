<div align="center">

# Tokenization and Architecture Jointly Allocate Component Roles in Time Series Transformers

**Mingyu Kim** &nbsp;·&nbsp; **Doguk Kim**<sup>†</sup>

Department of Artificial Intelligence, Inha University

<sub><sup>†</sup>Corresponding author</sub>

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6f42c1)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2611.31730-b31b1b)](https://arxiv.org/abs/2611.31730)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.0](https://img.shields.io/badge/PyTorch-2.0-ee4c2c?logo=pytorch&logoColor=white)](requirements.txt)

</div>

<p align="center">
  <img src="assets/fig3_component_roles.png" width="820" alt="Layer-1 attention and FFN deltas for PatchTST, iTransformer, CATS, and PatchTST at P=1">
</p>

**TL;DR.** In time series transformers, the sub-layer that makes temporal properties linearly decodable is allocated by the interaction of tokenization and architecture: the FFN under patch tokens (PatchTST), attention under variate tokens (iTransformer, in probing), the cross-attention path in CATS, and attention under single-scalar tokens (in probing), where the FFN adds little.

## News

- **Nov 2026.** Paper on arXiv.
- **Sep 2026.** Accepted to NeurIPS 2026.

## Overview

<p align="center">
  <img src="assets/fig1_probing_protocol.png" width="700" alt="Temporal probing protocol with delta-based component attribution">
</p>

We freeze a trained forecaster and extract representations at the token embedding (`embed`) and after each attention (`1a_attn`) and FFN (`1b_ffn`) sub-layer. Linear probes on these representations predict 15 token-level temporal properties. A sub-layer *constructs* a property when the property becomes linearly decodable from its output, and the per-component deltas attribute the gain:

$$\Delta_{\mathrm{attn}} = \mathrm{Acc}(\mathrm{1a\_attn}) - \mathrm{Acc}(\mathrm{embed}), \qquad \Delta_{\mathrm{FFN}} = \mathrm{Acc}(\mathrm{1b\_ffn}) - \mathrm{Acc}(\mathrm{1a\_attn}).$$

The framework targets models whose probed representations are read by a linear forecasting head; a matched MLP probe already saturates at the embedding.

## Key findings

5 supervised models (3 architectures and 2 PatchTST variants), 8 long-term forecasting benchmarks:

- **Patch tokens (PatchTST).** In probing, the FFN's gain exceeds attention's on all 8 datasets, and its 8-dataset mean is 3.2× attention's.
- **Without attention.** The FFN alone reaches nearly the same total gain, both when attention is removed from a trained model and when PatchTST is trained without it, and the retrained model forecasts within a few percent of the full model.
- **Variate tokens and cross-attention.** In probing, attention dominates under variate tokenization (iTransformer); in CATS, cross-attention is the only input path.
- **Single-scalar tokens.** In a controlled manipulation of PatchTST, single-scalar tokens (P=1) nearly eliminate the FFN's construction, while one more point per token (P=2) restores it.
- **Forecasting side.** Activation patching, knockout, and training without attention establish component-level reliance and sufficiency.

## Results at a glance

Layer-1 constructed-task deltas (volatility, diff energy, spectral entropy; 8-dataset means, 9 runs), in percentage points of probe accuracy:

| Model | Tokens | Attention Δ | FFN Δ | Constructing component |
|---|---|---:|---:|---|
| PatchTST | patch | +6.4 | **+20.4** | FFN (3.2×) |
| iTransformer | variate | **+13.8** | +5.5 | attention (2.5×) |
| CATS | patch, cross-attention only | **44.2**\* | +2.5 | cross-attention, the only input path |
| PatchTST (P=1) | single scalar | **+10.9** | +2.3 | the FFN adds little; attention leads |

\* CATS cross-attention is reported as absolute accuracy, not as a delta, because the learnable queries start without per-instance input information. Its labels are those of the future patches the queries forecast.

## Repository structure

```
code/
  analysis/                 CPU scripts that recompute the paper's tables from the files in results/
  PatchTST_supervised/      PatchTST training and probing scripts, and the four PatchTST files we changed
  iTransformer/             iTransformer 3-seed training and probing scripts, and run.py with a --seed argument
  CATS/                     CATS multi-seed training and probing scripts
  setup_upstream.sh         adds the rest of each upstream repository (see Getting started)
results/                    the data behind the paper's numbers, one folder per experiment (see results/README.md)
LICENSE                     MIT License of our code
THIRD_PARTY_NOTICES.md      upstream repositories and licenses
```

The code trains and probes PatchTST, iTransformer and CATS, and the scripts in `code/analysis/` recompute the
paper's tables from the files in `results/`. Model checkpoints, datasets and cached activations are not included.

## Getting started

**Environment.** Python 3.10, PyTorch 2.0.1 (CUDA 11.8); `pip install -r requirements.txt`.

**Upstream code.** `code/` holds our scripts and the upstream files we changed. Add the rest of each upstream
repository, at the commit we used, with

```bash
bash code/setup_upstream.sh
```

It clones [PatchTST](https://github.com/yuqinie98/PatchTST) at `2c68d0d` (folder `PatchTST_supervised`),
[iTransformer](https://github.com/thuml/iTransformer) at `c2426e6` and [CATS](https://github.com/dongbeank/CATS)
at `58854fc`, and copies their files into `code/PatchTST_supervised`, `code/iTransformer` and `code/CATS`
without overwriting ours. It needs `git` and `bash`.

**Data** (not redistributed).
- The PatchTST drivers read the long-format benchmark files (columns `date, data, cols`;
  `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`, `Weather.csv`, `Electricity.csv`, `Exchange.csv`,
  `Traffic.csv`, `Solar.csv`) from `$TS_DATA_SRC` (default `./dataset/forecasting`) and write the wide CSVs
  that PatchTST's loaders use into `./dataset/`. You can also put the standard wide files there yourself
  (`ETTh1.csv` ... `ETTm2.csv`, `weather.csv`, `electricity.csv`, `exchange_rate.csv`, `traffic.csv`,
  `solar_AL.csv`). Rows must be in chronological order: the drivers sort by the parsed timestamp and rebuild
  a wide file whose dates are not increasing. For Exchange, whose dates are not zero-padded, this matters:
  the standard `exchange_rate.csv` has md5 `2fc11972378a4c8817c1adfdde522bf9`. `scripts/PatchTST/exchange.sh`
  reads it from `./dataset/exchange_rate/exchange_rate.csv` instead (a copy or link is enough).
- `code/iTransformer` and `code/CATS` read the standard folder layout under their own `dataset/`
  (`ETT-small/`, `weather/`, `electricity/`, `exchange_rate/`, `traffic/`; Solar as `Solar/solar_AL.txt` for
  iTransformer and `solar/solar.csv` for CATS), as in their upstream repositories.

**Training** (checkpoints are not redistributed). Run from the folder of each model.

| Model | How to train | Folder the probing scripts read |
|---|---|---|
| PatchTST, seeds 42/123/456 | `run_patchtst_probing_modelseed.py` trains a missing seed (its own probing uses an older 5k-step protocol that the paper does not use; the paper's 9 runs come from `run_patchtst_probing_3x3.py`) | `checkpoints/` |
| iTransformer, seeds 42/123/456 | `train_3seeds.sh` | `checkpoints_3seeds/` (the training script writes `checkpoints/`; rename or link it) |
| CATS, seeds 42/123/456 | `train_multi_seed.py` | `checkpoints_3seeds/` (the training script writes `checkpoints/`; rename or link it) |

The settings of each model are in `results/hyperparameters/baseline_hyperparameters.md`.
`run_patchtst_probing.py` holds what the two PatchTST drivers share (data preparation, tasks and
representation extraction); run on its own, it uses an earlier single-run probe protocol.

**Probing.** Each driver probes 3 model seeds x 3 probe seeds and writes into `results/` in its own folder.
- in `code/PatchTST_supervised`: `python run_patchtst_probing_3x3.py --datasets ETTm1 ETTh1 --gpu 0`
- in `code/iTransformer`: `python run_itransformer_probing_3x3.py` (all 9 datasets, on `cuda:0`)
- in `code/CATS`: `python run_cats_probing_3x3.py --gpu 0 --datasets ETTm1 ETTh1`

**Recomputing the tables.** From the repository root, `python code/analysis/<script>.py` reads `results/` and
needs no arguments; run `code/analysis/selectivity/` in order, `build_9run_csvs.py` first.
`data_quality_tables.py` reads the datasets instead (`--data_dir`).

## Probing conventions

- Linear probe on frozen activations at the embedding (`embed`) and after the attention (`{l}a_attn`) and
  FFN (`{l}b_ffn`) sub-layer of each layer l; Adam with learning rate 1e-3, 30k steps,
  evaluated every 500 steps. Every probing number that this repository recomputes is the best test accuracy
  over the probe's training trajectory, except the INLP probe accuracies of the erasure experiment; in the
  per-run files with two read-outs it is the column `acc_best_test`.
- 3 model seeds x 3 probe seeds = 9 runs per (dataset, layer, task). Layer-1 deltas:
  `Attn delta = Acc(1a_attn) - Acc(embed)`, `FFN delta = Acc(1b_ffn) - Acc(1a_attn)`; the constructed-task
  value averages volatility, diff energy and spectral entropy.
- `code/analysis/aggregate_probing_tables.py` recomputes the probing tables, the component-role figure, the
  concatenation adapter and the cross-horizon check from the per-run files, with the paper's rounding
  recipe, and prints the Informer deltas stored in `results/06_informer`. `aggregate_patching.py`,
  `aggregate_knockout.py`, `aggregate_intertoken.py`, `aggregate_random_label_control.py`,
  `aggregate_convergence.py`, `aggregate_erasure.py`, `selectivity/` and `aggregate_additional_targets.py` do
  the same for the activation-patching, knockout, inter-token, random-label, convergence, erasure,
  selectivity and additional-target tables; `data_quality_tables.py` computes the data-quality tables and
  the label balance from the datasets.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{kim2026tokenization,
  title     = {Tokenization and Architecture Jointly Allocate Component Roles in Time Series Transformers},
  author    = {Kim, Mingyu and Kim, Doguk},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments

This repository builds on the official code of [PatchTST](https://github.com/yuqinie98/PatchTST),
[iTransformer](https://github.com/thuml/iTransformer), and [CATS](https://github.com/dongbeank/CATS);
PatchTST's code in turn includes code from Autoformer, Informer, FEDformer, LTSF-Linear, and RevIN. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Our code is released under the [MIT License](LICENSE). Files from the upstream repositories keep their
original licenses: Apache-2.0 for PatchTST and MIT for iTransformer and CATS (see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The forecasting datasets keep their original licenses
and are not redistributed.
