# PatchTST on Solar: the 15 tasks and the random-label control × 7 layers

9-run mean ± std (3 model seeds × 3 probe seeds).
Classification tasks in %; regression tasks in $R^2$.

## Intra-token classification (%)

| Task | embed | 1a_attn | 1b_ffn | 2a_attn | 2b_ffn | 3a_attn | 3b_ffn |
|---|---|---|---|---|---|---|---|
| trend_direction | 99.4±0.0 | 99.4±0.0 | 99.2±0.0 | 98.9±0.1 | 98.7±0.0 | 98.3±0.1 | 97.9±0.2 |
| slope_magnitude | 74.5±0.3 | 82.4±1.0 | 86.5±0.3 | 86.9±0.4 | 86.7±0.4 | 87.0±0.2 | 85.7±0.3 |
| change_point | 88.4±0.1 | 93.6±0.6 | 97.1±0.3 | 96.4±0.3 | 96.3±0.4 | 95.6±0.2 | 95.3±0.2 |
| local_global_trend | 99.4±0.0 | 99.4±0.0 | 99.2±0.0 | 98.9±0.1 | 98.7±0.0 | 98.3±0.1 | 97.9±0.2 |
| **volatility** | **86.1±0.1** | **92.8±0.5** | **97.0±0.2** | 96.9±0.2 | 96.6±0.1 | 96.1±0.2 | 95.6±0.3 |
| **diff_energy** | **83.7±0.1** | **89.9±0.4** | **95.5±0.4** | 95.4±0.2 | 95.2±0.3 | 94.7±0.1 | 94.2±0.1 |
| **spectral_entropy** | **80.4±0.3** | **90.3±0.7** | **93.1±0.7** | 94.9±0.5 | 94.8±0.5 | 95.1±0.4 | 94.2±0.4 |
| dominant_period | 99.4±0.0 | 99.4±0.0 | 99.6±0.0 | 99.6±0.0 | 99.6±0.0 | 99.5±0.0 | 99.5±0.0 |

## Inter-token classification (%)

| Task | embed | 1a_attn | 1b_ffn | 2a_attn | 2b_ffn | 3a_attn | 3b_ffn |
|---|---|---|---|---|---|---|---|
| adjacent_similarity | 93.6±0.1 | 95.2±0.4 | 95.4±0.2 | 95.5±0.1 | 95.2±0.2 | 94.8±0.4 | 94.2±0.2 |
| relative_magnitude | 100.0±0.0 | 99.9±0.0 | 99.9±0.0 | 99.8±0.0 | 99.7±0.1 | 99.5±0.1 | 99.4±0.0 |
| position_quarter | 100.0±0.0 | 100.0±0.0 | 99.7±0.0 | 98.8±0.1 | 97.5±0.3 | 93.9±0.6 | 90.9±0.9 |
| trend_consistency | 81.3±0.1 | 87.5±0.2 | 87.9±0.3 | 87.4±0.4 | 87.0±0.3 | 85.3±0.2 | 84.2±0.6 |

## Regression (R²)

| Task | embed | 1a_attn | 1b_ffn | 2a_attn | 2b_ffn | 3a_attn | 3b_ffn |
|---|---|---|---|---|---|---|---|
| reg_variance | 0.402±0.002 | 0.823±0.016 | 0.956±0.003 | 0.950±0.006 | 0.949±0.004 | 0.934±0.006 | 0.933±0.008 |
| reg_slope | 1.000±0.000 | 1.000±0.000 | 0.999±0.000 | 0.997±0.000 | 0.995±0.001 | 0.989±0.001 | 0.984±0.002 |
| reg_next_mean | 0.976±0.000 | 0.979±0.000 | 0.979±0.000 | 0.978±0.000 | 0.978±0.001 | 0.975±0.001 | 0.975±0.001 |

## Control (chance = 25%)

| Task | embed | 1a_attn | 1b_ffn | 2a_attn | 2b_ffn | 3a_attn | 3b_ffn |
|---|---|---|---|---|---|---|---|
| random_label | 25.3±0.2 | 25.3±0.2 | 25.3±0.1 | 25.4±0.2 | 25.5±0.2 | 25.4±0.3 | 25.4±0.2 |

---

**Source**: the Solar rows of `results/01_patchtst_main/patchtst_3x3_probing_perrun.csv` (mean and population std of the 9 runs).
