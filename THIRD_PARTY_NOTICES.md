# Third-party code

`code/` holds our scripts and the few files of public forecasting repositories that we changed.
`code/setup_upstream.sh` adds the rest of each repository at the commit below. The upstream terms apply to the
files that come from those repositories; our own files are under the MIT License in `LICENSE`.

| Folder | Upstream | License | Our files | Changed upstream files |
|---|---|---|---|---|
| `code/PatchTST_supervised` | [PatchTST](https://github.com/yuqinie98/PatchTST), folder `PatchTST_supervised` at commit `2c68d0d` (the same files as [PatchTST/PatchTST](https://github.com/PatchTST/PatchTST) at `bb0bc60`), which itself includes code from Autoformer, Informer, FEDformer, LTSF-Linear and RevIN | Apache-2.0 (`code/PatchTST_supervised/LICENSE`) | `run_patchtst_probing.py`, `run_patchtst_probing_3x3.py`, `run_patchtst_probing_modelseed.py`; `scripts/PatchTST/exchange.sh` and `solar.sh`, which are upstream `scripts/PatchTST/weather.sh` with the settings of those datasets | `exp/exp_main.py` (`torch.load` with `map_location`); `run_longExp.py`, `models/PatchTST.py` and `layers/PatchTST_backbone.py` (an optional gradient-checkpointing switch, `--use_grad_ckpt`, off by default). Each starts with a notice of the change. |
| `code/iTransformer` | [iTransformer](https://github.com/thuml/iTransformer) (commit `c2426e6`) | MIT (`code/iTransformer/LICENSE`) | `train_3seeds.sh`, `run_itransformer_probing_3x3.py` | `run.py` (takes a `--seed` argument) |
| `code/CATS` | [CATS](https://github.com/dongbeank/CATS) (commit `58854fc`) | MIT (its `LICENSE` is added by `setup_upstream.sh`) | `run_cats_probing_3x3.py`, `train_multi_seed.py` | none |

The upstream repositories also contain code that their authors took from other projects: RevIN
([ts-kim/RevIN](https://github.com/ts-kim/RevIN), MIT) in `layers/RevIN.py` of PatchTST, and the GluonTS time
features (Apache-2.0; see the header of `utils/timefeatures.py` in iTransformer).

Datasets are not redistributed, and each keeps its original license: ETT (CC BY-ND 4.0); Weather, recorded by the
Max Planck Institute for Biogeochemistry, Jena (CC BY 4.0); and, as prepared by Lai et al. (2018) for LSTNet,
Electricity from the UCI ElectricityLoadDiagrams20112014 data (CC BY 4.0), Traffic from Caltrans PeMS (public
domain under its conditions of use), Exchange (no license stated), and Solar-Energy from NREL's Solar Power Data
for Integration Studies, for which, as NREL's data terms ask, we credit the U.S. Department of Energy
(DOE)/NREL/ALLIANCE.
