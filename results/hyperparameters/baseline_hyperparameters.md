# Model hyperparameters

Architectural settings of the analyzed models per dataset. Input length L = 336
for the PatchTST family and L = 96 for iTransformer, CATS and Informer; prediction length 96.
Datasets: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity (ECL), Exchange, Traffic, and Solar.

## PatchTST (P = 16) and variants

Fixed for every dataset: 3 encoder layers, `patch_len = 16`, `stride = 8`, RevIN, channel independence.

| Datasets | d_model | d_ff | n_heads |
|---|---|---|---|
| ETTh1, ETTh2, Exchange | 16 | 128 | 4 |
| ETTm1, ETTm2, Weather, Electricity, Solar, Traffic | 128 | 256 | 16 |

The settings follow the official PatchTST scripts. Exchange and Solar have no setting in the original
paper and take the setting of the most similar dataset in scale (Exchange with ETTh1/ETTh2, Solar with
Weather/Electricity/Traffic). The widths do not depend on the input length.

| Variant | Difference from PatchTST (P = 16) |
|---|---|
| PatchTST-NoAttn, ablated | self-attention output set to zero in the trained checkpoint at inference |
| PatchTST-NoAttn, from scratch | self-attention output set to zero from initialization, same hyperparameters |
| PatchTST (P = 1) | `patch_len = stride = 1` |
| Patch-length sweep | `patch_len` in {2, 4, 8, 32} with `stride = patch_len / 2` (stride 1 for P = 2) |
| Non-overlapping stride | `patch_len = stride = 16` |

## iTransformer

Each variate's whole input series is one token; attention runs across variates. `n_heads = 8`, no patching.

| Datasets | d_model | n_layers | d_ff |
|---|---|---|---|
| ETTh1 | 256 | 2 | 256 |
| ETTh2, ETTm1, ETTm2, Exchange | 128 | 2 | 128 |
| Solar | 512 | 2 | 512 |
| Weather, Electricity | 512 | 3 | 512 |
| Traffic | 512 | 4 | 512 |

## CATS

Encoder removed (`e_layers = 0`); only the cross-attention decoder is used. Same width and depth on every
dataset: `d_model = 256`, `n_heads = 32`, `d_layers = 3`, `d_ff = 512`; `patch_len = stride = 48` for ETTh1 and
ETTh2, and 24 for the other datasets. Following the official scripts, the query-independence option (on for
ETTm2, ETTh2 and Traffic), the batch size, the number of epochs and the learning-rate schedule also vary by
dataset (`code/CATS/train_multi_seed.py`); Exchange, which the scripts do not cover, uses the ETTm1 settings.

## Informer (auxiliary, 4 datasets)

One setting for every dataset: `d_model = 512`, `n_heads = 8`, `e_layers = 2`, `d_layers = 1`,
`d_ff = 2048`, ProbSparse factor 3, `seq_len = 96`, `label_len = 48`, batch size 128, learning rate
1e-4, 10 epochs (2 for Weather). There is no patching: each token is one time step embedded by a
circular Conv1d (kernel size 3) over all variates plus time-feature and positional embeddings. No RevIN.

## Where the settings live in the code

| Model | Source |
|---|---|
| PatchTST | `code/PatchTST_supervised/scripts/PatchTST/*.sh`, `DATASET_CONFIGS` in `code/PatchTST_supervised/run_patchtst_probing.py` |
| iTransformer | `code/iTransformer/train_3seeds.sh` |
| CATS | `code/CATS/train_multi_seed.py` |
