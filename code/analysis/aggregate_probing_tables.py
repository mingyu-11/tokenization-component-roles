#!/usr/bin/env python
"""Recompute the probing tables reported in the paper from the shipped per-run files.

Constructed tasks: volatility_q4, diff_energy_q4, spectral_entropy_q4 (their average is reported).
Every probing value is the best test accuracy over the probe's training trajectory (`acc_best_test`
in the per-run files with two read-outs).

Recipe: per (dataset, probing point, task), the 9-run mean and the population std, both rounded to 0.1.
The std of a delta combines the stds of its two probing points as sqrt(s_a^2 + s_b^2), and a mean over
tasks or datasets averages the values and their stds (the +/- of the per-dataset tables); means are
rounded (half up) only for printing.
  * the Layer-1 deltas of every model, the per-task tables, the three-layer sums, the component-role
    figure, the means with Solar, the linear-probe rows and the P=1 concatenation adapter take deltas of
    the rounded means;
  * the patch-length sweep, the non-overlapping stride and the MLP-probe rows take deltas of the
    unrounded means.
Also printed: the forecasting MSE without attention and the Informer deltas (mean adapter); for the main
PatchTST runs, the embed-layer accuracy, every probing point on ETTm1 and on Solar, the reg_variance R^2
and the cross-horizon check (the other horizons average the per-run deltas, unrounded).

Usage: python code/analysis/aggregate_probing_tables.py [--results results]
"""
import argparse
import collections
import csv
import json
import math
import os
import statistics as st
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']
SHORT = {'volatility_q4': 'Vol', 'diff_energy_q4': 'DE', 'spectral_entropy_q4': 'SE'}
DS8 = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Exchange', 'Traffic']
DS4 = ['ETTh1', 'ETTm1', 'Weather', 'Electricity']
LAYERS = ['embed', '1a_attn', '1b_ffn', '2a_attn', '2b_ffn', '3a_attn', '3b_ffn']

# one (dataset, probing point, task): the 9-run mean, the same rounded to 0.1, and the population std rounded to 0.1
Cell = collections.namedtuple('Cell', 'exact rounded std')
# the step between two probing points: the delta and its std averaged over TASKS, and [(delta, std) of each task]
Delta = collections.namedtuple('Delta', 'mean std per_task')


# =============================================================================
# Reading and averaging
# =============================================================================

def read(results, name):
    """The rows of one CSV file of the results folder, as dicts."""
    with open(os.path.join(results, name), newline='') as f:
        return list(csv.DictReader(f))


def cells(values):
    """{key: values of the runs} -> {key: Cell}"""
    return {k: Cell(st.mean(v), round(st.mean(v), 1), round(st.pstdev(v), 1)) for k, v in values.items()}


def wide_cells(results, name):
    """Cells of a per-run file with one column per task."""
    values = collections.defaultdict(list)
    for r in read(results, name):
        for t in TASKS:
            values[(r['dataset'], r['layer'], t)].append(float(r[t]))
    return cells(values)


def long_cells(results, name, **where):
    """Cells of a per-run file with one row per task; `where` selects rows, e.g. patch_len='2'."""
    values = collections.defaultdict(list)
    for r in read(results, name):
        if r['task'] in TASKS and all(r[k] == v for k, v in where.items()):
            values[(r['dataset'], r['layer'], r['task'])].append(float(r['acc_best_test']))
    return cells(values)


def delta(C, ds, a, b, rounded=True):
    """Delta from probing point a to b, from the rounded or the unrounded means."""
    per_task = []
    for t in TASKS:
        start, end = C[(ds, a, t)], C[(ds, b, t)]
        change = end.rounded - start.rounded if rounded else end.exact - start.exact
        per_task.append((change, math.hypot(start.std, end.std)))
    return Delta(st.mean(d for d, _ in per_task), st.mean(s for _, s in per_task), per_task)


def layer1(C, datasets, rounded=True):
    """{dataset: (attention delta, FFN delta)} of Layer 1."""
    return {ds: (delta(C, ds, 'embed', '1a_attn', rounded), delta(C, ds, '1a_attn', '1b_ffn', rounded))
            for ds in datasets}


def mean_row(rows):
    """The (attention, FFN) deltas averaged over the datasets, stds included."""
    out = []
    for deltas in zip(*rows.values()):
        per_task = [(st.mean(d.per_task[k][0] for d in deltas), st.mean(d.per_task[k][1] for d in deltas))
                    for k in range(len(TASKS))]
        out.append(Delta(st.mean(d.mean for d in deltas), st.mean(d.std for d in deltas), per_task))
    return tuple(out)


def cats_layer1(cats, datasets):
    """CATS: the accuracy after the first cross-attention and the FFN delta, averaged over tasks and datasets."""
    accuracy = st.mean(st.mean(cats[(ds, '1a_cross', t)].rounded for t in TASKS) for ds in datasets)
    return accuracy, st.mean(delta(cats, ds, '1a_cross', '1b_ffn').mean for ds in datasets)


# =============================================================================
# Printing
# =============================================================================

def rnd(x, q):
    """Rounding half up of the decimal value to the quantum q (16.45 -> 16.5, as printed in the paper)."""
    return float(Decimal(repr(round(x, 9))).quantize(Decimal(q), rounding=ROUND_HALF_UP)) + 0.0   # no -0.0


def r1(x):
    return rnd(x, '0.1')


def pm(d, s):
    return f'{r1(d):+6.1f} +- {r1(s):.1f}'


def show(d):
    """A Delta as 'mean +- std'."""
    return pm(d.mean, d.std)


def print_layer1(L1):
    print('PatchTST Layer-1 Attn / FFN deltas (constructed-task average)')
    for ds in DS8:
        attn, ffn = L1['PatchTST'][ds]
        print(f'  {ds:12s} Attn {show(attn)}   FFN {show(ffn)}')
    attn, ffn = L1['PatchTST']['Mean']
    print(f'  {"Mean":12s} Attn {show(attn)}   FFN {show(ffn)}   FFN/Attn {ffn.mean / attn.mean:.1f}x')

    ratios = []
    for ds in DS8:
        attn, ffn = L1['PatchTST'][ds]
        negligible = abs(r1(attn.mean)) < 1                     # attention delta below 1 pp: no ratio
        ratios.append(f'{ds} alone' if negligible else f'{ds} {ffn.mean / attn.mean:.1f}x')
    print('  Ratio: ' + '  '.join(ratios))


def print_without_attention(L1):
    print('\nLayer-1 deltas without attention; change = difference from PatchTST')
    for ds in DS8:
        attn, ffn = L1['PatchTST'][ds]
        line = []
        for model, name in (('NoAttn, ablated', 'ablated'), ('NoAttn, from scratch', 'from scratch')):
            attn2, ffn2 = L1[model][ds]
            total_change = attn2.mean + ffn2.mean - attn.mean - ffn.mean
            line.append(f'{name}: FFN {show(ffn2)}  FFN change {r1(ffn2.mean - ffn.mean):+5.1f}'
                        f'  total change {r1(total_change):+5.1f}')
        print(f'  {ds:12s} ' + '   '.join(line))
    print('  8-dataset means:')
    for model in ['PatchTST', 'NoAttn, ablated', 'NoAttn, from scratch']:
        attn, ffn = (d.mean for d in L1[model]['Mean'])
        print(f'    {model:22s} Attn {attn:+.2f}  FFN {ffn:+.2f}  total {attn + ffn:+.2f}')


def print_per_task(L1, cats):
    print('\nPer-task Layer-1 deltas (Attn / FFN per task, then the task average)')
    for model in ['PatchTST', 'iTransformer', 'NoAttn, ablated', 'NoAttn, from scratch', 'PatchTST (P=1)']:
        print(f'  {model}')
        for ds in DS8 + ['Mean']:
            attn, ffn = L1[model][ds]
            line = [f'{SHORT[t]} {pm(*attn.per_task[k])} / {pm(*ffn.per_task[k])}' for k, t in enumerate(TASKS)]
            print(f'    {ds:12s} ' + '   '.join(line) + f'   Avg {show(attn)} / {show(ffn)}')

    print('\nCATS cross-attention output (1a_cross, absolute accuracy) and FFN delta per task')
    for ds in DS8:
        ffn = delta(cats, ds, '1a_cross', '1b_ffn')
        line = []
        for k, t in enumerate(TASKS):
            cross = cats[(ds, '1a_cross', t)]
            line.append(f'{SHORT[t]} {cross.rounded:5.1f} +- {cross.std:.1f} / {pm(*ffn.per_task[k])}')
        print(f'  {ds:12s} ' + '   '.join(line))


def print_component_roles(L1, cats):
    print('\nComponent roles: Layer-1 constructed-task deltas, 8-dataset means')
    for model in ['PatchTST', 'iTransformer', 'PatchTST (P=1)']:
        attn, ffn = (d.mean for d in L1[model]['Mean'])
        print(f'  {model:16s} Attn {attn:+.2f}  FFN {ffn:+.2f}  ratio {max(attn, ffn) / min(attn, ffn):.1f}x')
    accuracy, ffn = cats_layer1(cats, DS8)
    print(f'  {"CATS":16s} cross-attention accuracy {accuracy:.2f}  FFN {ffn:+.2f}')


def print_with_solar(C, cats):
    print('\nLayer-1 means over the 8 main datasets and with Solar (8 + Solar); diff of the rounded columns')
    DS9 = DS8 + ['Solar']
    for model in ['PatchTST', 'iTransformer']:
        means = [mean_row(layer1(C[model], rows)) for rows in (DS8, DS9)]
        for name, (d8, d9) in zip(('Attn', 'FFN'), zip(*means)):
            m8, m9 = r1(d8.mean), r1(d9.mean)
            print(f'  {model:12s} {name:15s} {m8:+5.1f}  {m9:+5.1f}  diff {m9 - m8:+.1f}')
    (acc8, ffn8), (acc9, ffn9) = ([r1(x) for x in cats_layer1(cats, rows)] for rows in (DS8, DS9))
    print(f'  {"CATS":12s} {"cross-attn acc.":15s} {acc8:5.1f}  {acc9:5.1f}  diff {acc9 - acc8:+.1f}')
    print(f'  {"CATS":12s} {"FFN":15s} {ffn8:+5.1f}  {ffn9:+5.1f}  diff {ffn9 - ffn8:+.1f}')


def print_three_layer_sums(C):
    print('\nDeltas summed over the three layers (rounded means)')
    table = {}
    for ds in DS8:
        steps16, steps1 = ([delta(C[model], ds, a, b).mean for a, b in zip(LAYERS, LAYERS[1:])]
                           for model in ('PatchTST', 'PatchTST (P=1)'))
        ffn16, attn1, ffn1 = steps16[1::2], steps1[::2], steps1[1::2]           # one value per layer
        table[ds] = [ffn16[0], sum(ffn16), sum(attn1), ffn1[0], sum(ffn1), max(ffn1[1:])]
    table['Mean'] = [st.mean(column) for column in zip(*table.values())]
    for ds, row in table.items():
        ffn16_l1, ffn16_sum, attn1_sum, ffn1_l1, ffn1_sum, ffn1_deeper = (r1(x) for x in row)
        print(f'  {ds:12s} P=16: L1 FFN {ffn16_l1:+5.1f}  sum FFN {ffn16_sum:+5.1f}'
              f'   P=1: sum Attn {attn1_sum:+5.1f}  L1 FFN {ffn1_l1:+5.1f}  sum FFN {ffn1_sum:+5.1f}'
              + ('' if ds == 'Mean' else f'  max deeper FFN {ffn1_deeper:+5.1f}'))


def print_mse_without_attention(results):
    print('\nForecasting MSE without attention (pred_len 96, 3 seeds; mean +- sample std)')
    print('  ablated change: per seed, then averaged; from-scratch change: on the 3-seed means (runs not paired)')
    full, ablated, scratch = (collections.defaultdict(list) for _ in range(3))      # {dataset: MSE of the 3 seeds}
    for r in read(results, '02_patchtst_noattn/noattn_ablated_mse_perseed.csv'):
        full[r['dataset']].append(float(r['mse_patchtst']))
        ablated[r['dataset']].append(float(r['mse_noattn']))
    for r in read(results, '02_patchtst_noattn/noattn_scratch_mse_perseed.csv'):
        scratch[r['dataset']].append(float(r['mse']))

    def mse(values):
        return f'{rnd(st.mean(values), "0.001"):.3f} +- {rnd(st.stdev(values), "0.001"):.3f}'

    def percent(new, old):
        return 100 * (new / old - 1)

    all_changes = []
    for ds in DS8:
        p, ab, s = full[ds], ablated[ds], scratch[ds]
        change = [percent(y, x) for x, y in zip(p, ab)]
        all_changes += change
        print(f'  {ds:12s} PatchTST {mse(p)}   ablated {mse(ab)} '
              f'({r1(st.mean(change)):+.1f} +- {r1(st.stdev(change)):.1f}%)'
              f'   from scratch {mse(s)} ({r1(percent(st.mean(s), st.mean(p))):+.1f}%)')
    p, ab, s = (st.mean(st.mean(v[ds]) for ds in DS8) for v in (full, ablated, scratch))
    print(f'  mean of the {len(all_changes)} per-run ablation changes: {r1(st.mean(all_changes)):+.1f}%')
    print(f'  8-dataset mean MSE: {rnd(p, "0.0001"):.4f} / {rnd(ab, "0.0001"):.4f} ({r1(percent(ab, p)):+.1f}%) / '
          f'{rnd(s, "0.0001"):.4f} ({r1(percent(s, p)):+.1f}%)')


def print_patch_length_sweep(L1, results):
    print('\nLayer-1 Attn / FFN deltas by patch length (P=1 and P=16 (stride 8): rounded means)')
    print(f'{"P (stride)":>10s} ' + ' | '.join(f'{ds:>33s}' for ds in DS4))

    def sweep(P):
        C = long_cells(results, '12_patch_length_sweep/patch_length_sweep_perrun.csv', patch_len=P)
        return layer1(C, DS4, rounded=False)

    nonoverlapping = layer1(long_cells(results, '12_patch_length_sweep/nonoverlap_perrun.csv'), DS4, rounded=False)
    table = {'1 (1)': L1['PatchTST (P=1)'], '2 (1)': sweep('2'), '4 (2)': sweep('4'), '8 (4)': sweep('8'),
             '16 (8)': L1['PatchTST'], '32 (16)': sweep('32'), '16 (16)': nonoverlapping}
    for label, rows in table.items():
        print(f'{label:>10s} ' + ' | '.join(f'{show(rows[ds][0])} / {show(rows[ds][1])}' for ds in DS4))

    line = []
    for ds in ('ETTm1', 'Electricity', 'Weather'):
        ratio = {label: rows[ds][1].mean / rows[ds][0].mean for label, rows in table.items()}
        single_scalar = ratio.pop('1 (1)')
        line.append(f'{ds} P=1 {single_scalar:.2f}x, P>=2 {min(ratio.values()):.2f}x to {max(ratio.values()):.2f}x')
    print('  FFN/Attn ratio (deltas before rounding): ' + '; '.join(line))


def print_concat_adapter(results):
    print('\nP=1 with the concatenation adapter, Layer-1 Attn / FFN (rounded means)')
    C = long_cells(results, '03_patchtst_p1/patchtst_p1_concatadapter_probing_perrun.csv', variant='P1concat')
    for ds, (attn, ffn) in layer1(C, DS4).items():
        print(f'  {ds:12s} {r1(attn.mean):+6.1f} / {r1(ffn.mean):+6.1f}')


def print_mlp_probe(results):
    print('\nLinear vs. MLP probe on PatchTST (embed accuracy / Layer-1 FFN delta, 9-run means)')
    print('  linear rows: delta of the rounded means; MLP rows: rounded delta of the unrounded means')
    values = collections.defaultdict(list)
    for r in read(results, '09_probe_diagnostics/mlp_probe/mlp_probe_4datasets_perrun.csv'):
        values[(r['probe_type'], r['dataset'], r['task'], r['layer'])].append(float(r['acc']))
    mean = {k: st.mean(v) for k, v in values.items()}
    for t in TASKS + ['trend_direction']:
        for probe in ('linear', 'mlp'):
            line = []
            for ds in ('ETTm1', 'ETTh1', 'Weather', 'Electricity'):
                embed, attn, ffn = (mean[(probe, ds, t, layer)] for layer in ('embed', '1a_attn', '1b_ffn'))
                d = r1(ffn) - r1(attn) if probe == 'linear' else ffn - attn
                line.append(f'{ds} {r1(embed):5.1f} {r1(d):+5.1f}')
            print(f'  {t:20s} {probe:6s} ' + '   '.join(line))


def print_informer(results):
    print('\nInformer Layer-1 deltas, mean adapter')
    rows = {r['dataset']: (float(r['attn_delta_mean']), float(r['ffn_delta_mean']))
            for r in read(results, '06_informer/informer_meanadapter_layer1_deltas.csv')}
    for ds in ['ETTm1', 'ETTh1', 'Weather', 'Electricity']:
        attn, ffn = rows[ds]
        print(f'  {ds:12s} Attn {attn:+.2f}  FFN {ffn:+.2f}')
    attn, ffn = (rnd(st.mean(column), '0.01') for column in zip(*rows.values()))
    print(f'  {"Mean":12s} Attn {attn:+.2f}  FFN {ffn:+.2f}')


# ---- the main PatchTST runs: every task and probing point ----

def acc(m, s):
    return f'{round(m, 1):5.1f} +- {round(s, 1):.1f}'                   # rounded as in the summary files


def r2(m, s):
    return f'{rnd(m, "0.001"):6.3f} +- {rnd(s, "0.001"):.3f}'           # R^2, half up from the unrounded values


def print_all_tasks(results):
    rows = read(results, '01_patchtst_main/patchtst_3x3_probing_perrun.csv')
    tasks = [c for c in rows[0] if c not in ('dataset', 'model_seed', 'probe_seed', 'layer')]
    values = collections.defaultdict(list)
    for r in rows:
        for t in tasks:
            values[(r['dataset'], r['layer'], t)].append(float(r[t]))
    A = {k: (st.mean(v), st.pstdev(v)) for k, v in values.items()}              # 9-run mean and population std

    print('\nPatchTST embed-layer accuracy on the intra-token tasks (9-run mean); majority: majority-class rate '
          'of dominant_period in the probe sample (08_data_quality/label_balance.json)')
    with open(os.path.join(results, '08_data_quality/label_balance.json')) as f:
        balance = json.load(f)
    print(f'  {"":12s} {"trend":>6s} {"dom_p":>6s} {"majority":>8s} {"Vol":>6s} {"DE":>6s} {"SE":>6s}')
    for ds in DS8:
        trend, period, *constructed = (f'{round(A[(ds, "embed", t)][0], 1):6.1f}'
                                       for t in ['trend_direction', 'dominant_period'] + TASKS)
        print(f'  {ds:12s} {trend} {period} {balance[ds]["majority"]["dominant_period"]:8.2f} ' + ' '.join(constructed))

    for ds in ('ETTm1', 'Solar'):
        print(f'\nPatchTST on {ds}, every task and probing point (9-run mean +- population std; R^2 for reg_*)')
        print(f'  {"task":22s} ' + ' '.join(f'{layer:>15s}' for layer in LAYERS))
        for t in tasks:
            fmt = r2 if t.startswith('reg_') else acc
            print(f'  {t:22s} ' + ' '.join(f'{fmt(*A[(ds, layer, t)]):>15s}' for layer in LAYERS))

    print('\nPatchTST reg_variance R^2 at embed and 1b_ffn (9-run mean +- population std), their difference, '
          'and reg_slope R^2 at embed (9-run mean)')
    for ds in DS8:
        embed, ffn = (A[(ds, layer, 'reg_variance')] for layer in ('embed', '1b_ffn'))
        slope = A[(ds, 'embed', 'reg_slope')]
        print(f'  {ds:12s} embed {r2(*embed)}   1b_ffn {r2(*ffn)}   difference {rnd(ffn[0] - embed[0], "0.001"):+.3f}'
              f'   reg_slope {rnd(slope[0], "0.001"):.3f}')


def print_horizons(L1, results):
    print('\nPatchTST constructed-task Layer-1 deltas at 4 forecasting horizons (9-run mean). pred_len 96: the main '
          'runs, as in the first table (deltas of the rounded means); 192, 336 and 720: mean of the per-run deltas. '
          'Ratio FFN/Attn, "-" where the attention delta is below 1 pp')
    runs = collections.defaultdict(lambda: collections.defaultdict(dict))       # {(dataset, pred_len): {run: values}}
    for r in read(results, '10_cross_horizon/cross_horizon_perrun.csv'):
        if r['task'] in TASKS:
            run = runs[(r['dataset'], r['pred_len'])][(r['model_seed'], r['probe_seed'])]
            run[(r['layer'], r['task'])] = float(r['value'])

    def mean_delta(nine_runs, a, b):
        assert len(nine_runs) == 9
        return st.mean(st.mean(v[(b, t)] - v[(a, t)] for t in TASKS) for v in nine_runs.values())

    for ds in ('ETTm1', 'ETTh1', 'Weather', 'Electricity'):
        for horizon in ('96', '192', '336', '720'):
            if horizon == '96':
                attn, ffn = (d.mean for d in L1['PatchTST'][ds])
            else:
                attn = mean_delta(runs[(ds, horizon)], 'embed', '1a_attn')
                ffn = mean_delta(runs[(ds, horizon)], '1a_attn', '1b_ffn')
            ratio = '-' if abs(attn) < 1 else f'{rnd(ffn / attn, "0.1"):.1f}x'
            print(f'  {ds:12s} {horizon:>4s}  Attn {r1(attn):+5.1f}  FFN {r1(ffn):+5.1f}  ratio {ratio}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    results = ap.parse_args().results

    C = {'PatchTST': wide_cells(results, '01_patchtst_main/patchtst_3x3_probing_perrun.csv'),
         'NoAttn, ablated': wide_cells(results, '02_patchtst_noattn/noattn_ablated_probing_perrun.csv'),
         'NoAttn, from scratch': long_cells(results, '02_patchtst_noattn/noattn_scratch_probing_perrun.csv'),
         'PatchTST (P=1)': wide_cells(results, '03_patchtst_p1/patchtst_p1_meanadapter_3x3_probing_perrun.csv'),
         'iTransformer': wide_cells(results, '04_itransformer/itransformer_3x3_probing_perrun.csv')}
    cats = wide_cells(results, '05_cats/cats_3x3_probing_perrun.csv')
    L1 = {model: layer1(c, DS8) for model, c in C.items()}
    for rows in L1.values():
        rows['Mean'] = mean_row(rows)

    print_layer1(L1)
    print_without_attention(L1)
    print_per_task(L1, cats)
    print_component_roles(L1, cats)
    print_with_solar(C, cats)
    print_three_layer_sums(C)
    print_mse_without_attention(results)
    print_patch_length_sweep(L1, results)
    print_concat_adapter(results)
    print_mlp_probe(results)
    print_informer(results)
    print_all_tasks(results)
    print_horizons(L1, results)


if __name__ == '__main__':
    main()
