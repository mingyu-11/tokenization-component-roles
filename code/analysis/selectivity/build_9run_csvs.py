"""Step 1: Build 9-run-mean CSVs for 4 architectures from the shipped per-run probing results.

For each architecture, writes
    {arch}_classification_9run.csv
    {arch}_controls_9run.csv
with the columns dataset, layer, <task1>, <task2>, ...; each cell is the mean accuracy over the 9 runs
(3 model seeds * 3 probe seeds). The Solar rows are included.

Output folder: SELECTIVITY_DIR (default results/09_probe_diagnostics/selectivity).
"""
import os

import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results')
OUT_DIR = os.environ.get('SELECTIVITY_DIR', os.path.join(RESULTS, '09_probe_diagnostics', 'selectivity'))

# One row per (dataset, model seed, probe seed, probing point), one column per task
PERRUN = {
    'patchtst': '01_patchtst_main/patchtst_3x3_probing_perrun.csv',
    'patchtst_noattn': '02_patchtst_noattn/noattn_ablated_probing_perrun.csv',
    'itransformer': '04_itransformer/itransformer_3x3_probing_perrun.csv',
    'cats': '05_cats/cats_3x3_probing_perrun.csv',
}
NOT_TASKS = ['dataset', 'model_seed', 'probe_seed', 'layer', 'side']
DATASETS = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Solar', 'Traffic', 'Exchange']
LAYERS = ['embed', '1a_attn', '1a_cross', '1b_ffn', '2a_attn', '2a_cross', '2b_ffn', '3a_attn', '3a_cross', '3b_ffn',
          '4a_attn', '4b_ffn', 'norm']


def mean_over_runs(runs, tasks):
    """The mean of every task per dataset and probing point, in the order of DATASETS and LAYERS."""
    runs = runs.assign(dataset=pd.Categorical(runs['dataset'], DATASETS), layer=pd.Categorical(runs['layer'], LAYERS))
    means = runs.groupby(['dataset', 'layer'], observed=True)[tasks].mean().round(3).reset_index()
    return means.sort_values(['dataset', 'layer'])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for arch, path in PERRUN.items():
        runs = pd.read_csv(os.path.join(RESULTS, path))
        tasks = sorted(c for c in runs.columns if c not in NOT_TASKS and not c.startswith('reg_'))
        controls = [t for t in tasks if t.startswith('control')]
        for kind, columns in (('classification', [t for t in tasks if t not in controls]), ('controls', controls)):
            out = os.path.join(OUT_DIR, f'{arch}_{kind}_9run.csv')
            table = mean_over_runs(runs, columns)
            table.to_csv(out, index=False)
            print(f'{out}: {len(table)} rows, {len(columns)} tasks')


if __name__ == '__main__':
    main()
