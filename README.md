<div align="center">

# Tokenization and Architecture Jointly Allocate Component Roles in Time Series Transformers

**Mingyu Kim** &nbsp;·&nbsp; **Doguk Kim**<sup>†</sup>

Department of Artificial Intelligence, Inha University

<sub><sup>†</sup>Corresponding author</sub>

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6f42c1)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2611.31730-b31b1b)](https://arxiv.org/abs/2611.31730)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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

## Result files

[`results/`](results) holds the data behind the paper's numbers, one folder per experiment (01 to 15, plus the
model hyperparameters). [`results/README.md`](results/README.md) describes each folder and its files.

The code will be added to this repository soon.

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

## License

[MIT](LICENSE). Code copied from upstream repositories will keep its original license.
