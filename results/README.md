# Results

The data behind the numbers of the paper, one folder per experiment. Probing results are 3 model seeds x 3 probe
seeds = 9 runs per (dataset, layer, task) on ETTm1, ETTm2, ETTh1, ETTh2, Weather, Electricity, Exchange and
Traffic. Solar has rows in the per-run and summary files of folders 01 to 05 and in the per-dataset selectivity
files; the 8-dataset results leave them out.

| Folder | Content |
|---|---|
| `01_patchtst_main` | PatchTST (P = 16) probing |
| `02_patchtst_noattn` | PatchTST without attention: the folder-01 checkpoints with the attention output set to zero (`noattn_ablated_*`), and PatchTST trained that way from initialization (`noattn_scratch_*`); probing and test MSE |
| `03_patchtst_p1` | PatchTST with single-scalar tokens (P = 1): mean adapter (`patchtst_p1_meanadapter_*`), and concatenation adapter (`patchtst_p1_concatadapter_*`) |
| `04_itransformer` | iTransformer probing |
| `05_cats` | CATS probing |
| `06_informer` | Informer probing (auxiliary): mean-adapter probe (`informer_meanadapter_*`), and the per-time-step probe of the earlier run (`informer_pertimestep_*`) |
| `07_intertoken_tasks` | inter-token tasks |
| `08_data_quality` | volatility quartiles, channel correlation and label balance of the probe sample; PatchTST on Solar |
| `09_probe_diagnostics` | random-label control, probe convergence, MLP probe, selectivity |
| `10_cross_horizon` | prediction lengths 192, 336 and 720 |
| `11_activation_patching` | PatchTST (P = 16 on the 8 datasets, P = 1) and iTransformer |
| `12_patch_length_sweep` | P in {2, 4, 8, 32} (stride P/2) and non-overlapping patches (P = stride = 16) |
| `13_additional_targets` | three additional probing targets and a binary random control |
| `14_component_knockout` | knockout of PatchTST, iTransformer and CATS (8 datasets x 3 seeds), and of PatchTST at P = 1 |
| `15_feature_erasure` | INLP erasure at the Layer-1 FFN output |
| `hyperparameters` | model settings per dataset |

## Files

- `*_perrun.csv`: probing, one row per probe run (dataset, model seed, probe seed and, where given, layer and
  task), accuracy in % (R^2 for `reg_*`). The per-run files of 02 (from scratch), 03 (concatenation
  adapter), 12 and 13 hold two read-outs of each probe's training trajectory. `acc_best_test` is the best test accuracy over the
  trajectory, the read-out that the other per-run files hold and the summaries use. Outside folder 13,
  `acc_at_30k` (the last step) was rounded twice, to 0.01 and then to 0.1, so it can be 0.1 too high; for this
  reason it is 0.1 above `acc_best_test` in thirteen rows.
- `*_perseed.csv`: one row per trained model (test MSE, knockout; erasure per model and task);
  `*_persample.csv`: patching, per input window.
- Summaries (`*_summary_9run.csv`): 9-run mean and population std, one row per task (folders 04 and 05: one
  column pair per task); `*_mse_summary.csv` (02): mean and population std of the test MSE over the 3 seeds. The
  summaries of the from-scratch model (02) and the concatenation adapter (03) are computed from their per-run
  files with the same rounding.
- Where a run wrote one file per dataset, seed or process, the folder holds one merged file, with a `dataset`
  (and `pred_len`) column where the split files have none; `convergence_3x3_curves.json` is indexed
  [dataset][model seed]. `aggregate_convergence.py` and `aggregate_erasure.py` also read the split files.

## Notes

- **From scratch (02).** The test MSE is the line that `Exp_Main.test` appends to `result.txt`.
- **CATS (05, 07).** `side = kv` at `embed` is the input patch embedding and `side = q` from `1a_cross` on is the
  query side, so a difference across them compares different token sets. For this reason the CATS rows of 07
  give the accuracy after cross-attention (`attn_acc`) instead of an attention delta.
- **Informer (06).** `informer_pertimestep_layer1_deltas.csv` holds the Layer-1 deltas of the earlier per-time-step
  probe.
- **MLP probe (09).** In `mlp_probe_4datasets_perrun.csv`, `source` is `reused_3x3_json` for the linear-probe rows,
  taken from the main 9 runs, and `computed` for the MLP-probe rows.
- **Patching (11).** `patching_significance.csv` gives d_z and a paired t-test over the 300 window-seed pairs; the
  fourth row per dataset pools the three layers. The P = 1 run patches Layers 1 to 3.
- **Patch-length sweep (12).** The sweep has no P = 1 or P = 16 run of its own; those patch lengths are in folders
  03 and 01.
- **Additional targets (13).** `seasonal_strength_q4` is the seasonal concentration and `multiscale_ratio_q4` the
  multi-scale ratio.
- **Knockout (14).** Each per-seed file holds the no-op check; `qi` in `knockout_cats_perseed.csv` is the
  query-independence setting of the CATS checkpoint. `knockout_patchtst_sweep_perseed.csv` is a separate P = 1 run
  on ETTh1, ETTm1 and Weather.
- **Erasure (15).** The main columns are `D_over_d` (share of dimensions removed), `inlp_acc_before` and
  `inlp_acc_after` (probe accuracy before and after erasure), `energy_real_inlp` and `energy_rand_inlp` (energy
  removed by the erasure and by the random control) and `norm_diff` (cost difference); the other columns are
  additional checks.
- **Rounding.** `code/analysis/aggregate_probing_tables.py` states which of its outputs take deltas of the rounded
  and which of the unrounded 9-run means.

## Recomputing and rerunning

`code/analysis/` recomputes the summary tables from these files without arguments; run
`code/analysis/selectivity/` in order, `build_9run_csvs.py` first. Selectivity is the task accuracy minus the
random-label control accuracy at the same layer.

The probing drivers in `code/` write into a `results/` folder in their own code folder. To aggregate new outputs,
copy their `*_3x3_probing_perrun.csv` and `*_3x3_probing_summary_9run.csv` over the files with the same names in
folders 01, 04 and 05, in a copy of the repository. The table script expects all 8 datasets and Solar.
