#!/usr/bin/env python
"""Random-label control: accuracy of the probe trained on random 4-class labels
(task `control_random`; chance 25.0).
  * top block: PatchTST per dataset and probing point, 9-run mean and std of the PatchTST summary
    (3 model seeds x 3 probe seeds);
  * bottom block: for each model (PatchTST, the two PatchTST-NoAttn models, PatchTST at P=1, iTransformer
    and CATS), the mean, std (population) and range of its 9-run cell means over the 8 datasets and its
    probing points (Layer 1 only for NoAttn from scratch).
Solar is excluded.

Usage: python code/analysis/aggregate_random_label_control.py [--results results]
Writes results/09_probe_diagnostics/random_label_control/patchtst_random_label_control_9run.csv and
control_all_models_summary.csv in the same folder.
"""
import argparse, collections, csv, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DS8 = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Electricity', 'Exchange', 'Traffic', 'Weather']
LAYERS = ['embed', '1a_attn', '1b_ffn', '2a_attn', '2b_ffn', '3a_attn', '3b_ffn']


def cell_means(path, value='control_random', keep=lambda r: True):
    """9-run mean per (dataset, probing point) of the control accuracy."""
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['dataset'] in DS8 and keep(r) and r.get(value, '') != '':
            g[(r['dataset'], r['layer'])].append(float(r[value]))
    return {k: st.mean(v) for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    a = ap.parse_args()
    rp = a.results
    s = {(r['dataset'], r['layer']): (r['mean_9'], r['std_9'])
         for r in csv.DictReader(open(os.path.join(rp, '01_patchtst_main/patchtst_3x3_probing_summary_9run.csv')))
         if r['task'] == 'control_random'}
    rows, cells = [], []
    for ds in DS8:
        row = dict(dataset=ds)
        for l in LAYERS:
            m, sd = s[(ds, l)]
            row[f'{l}_mean'] = m; row[f'{l}_std'] = sd
            cells.append(float(m))
        rows.append(row)
        print(f'{ds:12s} ' + ' '.join(f'{row[f"{l}_mean"]}±{row[f"{l}_std"]}' for l in LAYERS))
    print(f'{len(cells)} cells: mean {st.mean(cells):.1f}, std {st.pstdev(cells):.1f}, '
          f'range {min(cells):.1f} to {max(cells):.1f} (chance 25.0)')
    out_dir = os.path.join(rp, '09_probe_diagnostics/random_label_control')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'patchtst_random_label_control_9run.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    print(f'wrote {out}')

    models = {
        'PatchTST': cell_means(os.path.join(rp, '01_patchtst_main/patchtst_3x3_probing_perrun.csv')),
        'NoAttn, ablated': cell_means(os.path.join(rp, '02_patchtst_noattn/noattn_ablated_probing_perrun.csv')),
        'NoAttn, from scratch': cell_means(os.path.join(rp, '02_patchtst_noattn/noattn_scratch_probing_perrun.csv'), value='acc_best_test',
                                           keep=lambda r: r['task'] == 'control_random'),
        'PatchTST (P=1)': cell_means(os.path.join(rp, '03_patchtst_p1/patchtst_p1_meanadapter_3x3_probing_perrun.csv')),
        'iTransformer': cell_means(os.path.join(rp, '04_itransformer/itransformer_3x3_probing_perrun.csv')),
        'CATS': cell_means(os.path.join(rp, '05_cats/cats_3x3_probing_perrun.csv')),
    }
    summary = []
    print('\nModel                   cells  mean ± std   range')
    for name, g in models.items():
        v = list(g.values())
        summary.append(dict(model=name, cells=len(v), probing_points=' '.join(sorted({k[1] for k in g})),
                            mean=f'{st.mean(v):.4f}', std=f'{st.pstdev(v):.4f}', min=f'{min(v):.4f}', max=f'{max(v):.4f}'))
        print(f'{name:22s} {len(v):5d}  {st.mean(v):.1f} ± {st.pstdev(v):.1f}   {min(v):.1f} to {max(v):.1f}')
    out = os.path.join(out_dir, 'control_all_models_summary.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator='\n'); w.writeheader(); w.writerows(summary)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
