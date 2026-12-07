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
import argparse, collections, csv, json, math, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']
SHORT = {'volatility_q4': 'Vol', 'diff_energy_q4': 'DE', 'spectral_entropy_q4': 'SE'}
DS8 = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Exchange', 'Traffic']
DS4 = ['ETTh1', 'ETTm1', 'Weather', 'Electricity']


# ---- per-run values: {(dataset, probing point, task): [9 values]} ------------------------------
def from_wide_csv(path):
    v = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        for t in TASKS:
            v[(r['dataset'], r['layer'], t)].append(float(r[t]))
    return v


def from_long_csv(path, field='acc_best_test', **where):
    """Rows whose columns equal `where` (e.g. dataset='ETTh1', patch_len='2')."""
    v = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['task'] in TASKS and all(r[k] == w for k, w in where.items()):
            v[(r['dataset'], r['layer'], r['task'])].append(float(r[field]))
    return v


def cell_stats(v):
    """(unrounded mean, mean rounded to 0.1, population std rounded to 0.1) per cell."""
    return {k: (st.mean(x), round(st.mean(x), 1), round(st.pstdev(x), 1)) for k, x in v.items()}


def delta(S, ds, a, b, rounded=True):
    """Task-averaged delta from probing point a to b and its std; also the per-task (delta, std)."""
    i = 1 if rounded else 0
    per = [(S[(ds, b, t)][i] - S[(ds, a, t)][i], math.hypot(S[(ds, a, t)][2], S[(ds, b, t)][2])) for t in TASKS]
    return st.mean(d for d, _ in per), st.mean(s for _, s in per), per


def layer_deltas(S, ds):
    """Attention and FFN deltas of every layer, from the rounded means."""
    out, prev = {}, 'embed'
    for l in (1, 2, 3):
        a, b = f'{l}a_attn', f'{l}b_ffn'
        if (ds, a, TASKS[0]) not in S:
            break
        out[f'attn{l}'] = delta(S, ds, prev, a)[0]
        out[f'ffn{l}'] = delta(S, ds, a, b)[0]
        prev = b
    return out


def rnd(x, q):
    """Rounding half up of the decimal value to the quantum q (16.45 -> 16.5, as printed in the paper)."""
    return float(Decimal(repr(round(x, 9))).quantize(Decimal(q), rounding=ROUND_HALF_UP)) + 0.0   # no -0.0


def r1(x):
    return rnd(x, '0.1')


def pm(d, s):
    return f'{r1(d):+6.1f} +- {r1(s):.1f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    a = ap.parse_args()
    RP = a.results

    S = {'PatchTST': cell_stats(from_wide_csv(os.path.join(RP, '01_patchtst_main/patchtst_3x3_probing_perrun.csv'))),
         'NoAttn, ablated': cell_stats(from_wide_csv(os.path.join(RP, '02_patchtst_noattn/noattn_ablated_probing_perrun.csv'))),
         'NoAttn, from scratch': cell_stats(from_long_csv(os.path.join(RP, '02_patchtst_noattn/noattn_scratch_probing_perrun.csv'))),
         'PatchTST (P=1)': cell_stats(from_wide_csv(os.path.join(RP, '03_patchtst_p1/patchtst_p1_meanadapter_3x3_probing_perrun.csv'))),
         'iTransformer': cell_stats(from_wide_csv(os.path.join(RP, '04_itransformer/itransformer_3x3_probing_perrun.csv')))}
    cats = cell_stats(from_wide_csv(os.path.join(RP, '05_cats/cats_3x3_probing_perrun.csv')))
    L1 = {n: {ds: (delta(s, ds, 'embed', '1a_attn'), delta(s, ds, '1a_attn', '1b_ffn')) for ds in DS8}
          for n, s in S.items()}

    print('PatchTST Layer-1 Attn / FFN deltas (constructed-task average)')
    for ds in DS8:
        (da, sa, _), (df, sf, _) = L1['PatchTST'][ds]
        print(f'  {ds:12s} Attn {pm(da, sa)}   FFN {pm(df, sf)}')
    ma, sa = (st.mean(L1['PatchTST'][ds][0][i] for ds in DS8) for i in (0, 1))
    mf, sf = (st.mean(L1['PatchTST'][ds][1][i] for ds in DS8) for i in (0, 1))
    print(f'  {"Mean":12s} Attn {pm(ma, sa)}   FFN {pm(mf, sf)}   FFN/Attn {mf / ma:.1f}x')
    # Ratio row: FFN/Attn per dataset, 'alone' where the attention delta is negligible (below 1 pp)
    print('  Ratio: ' + '  '.join(f'{ds} ' + ('alone' if abs(r1(L1["PatchTST"][ds][0][0])) < 1
                                               else f'{L1["PatchTST"][ds][1][0] / L1["PatchTST"][ds][0][0]:.1f}x')
                                  for ds in DS8))

    print('\nLayer-1 deltas without attention; change = difference from PatchTST')
    for ds in DS8:
        (pa, _, _), (pf, _, _) = L1['PatchTST'][ds]
        cells = []
        for n in ['NoAttn, ablated', 'NoAttn, from scratch']:
            (na, _, _), (nf, nsf, _) = L1[n][ds]
            cells.append(f'FFN {pm(nf, nsf)}  FFN change {r1(nf - pf):+5.1f}  total change {r1(na + nf - pa - pf):+5.1f}')
        print(f'  {ds:12s} ablated: {cells[0]}   from scratch: {cells[1]}')
    print('  8-dataset means:')
    for n in ['PatchTST', 'NoAttn, ablated', 'NoAttn, from scratch']:
        ma = st.mean(L1[n][ds][0][0] for ds in DS8); mf = st.mean(L1[n][ds][1][0] for ds in DS8)
        print(f'    {n:22s} Attn {ma:+.2f}  FFN {mf:+.2f}  total {ma + mf:+.2f}')

    print('\nPer-task Layer-1 deltas (Attn / FFN per task, then the task average)')
    for n in ['PatchTST', 'iTransformer', 'NoAttn, ablated', 'NoAttn, from scratch', 'PatchTST (P=1)']:
        print(f'  {n}')
        for ds in DS8 + ['Mean']:
            if ds == 'Mean':
                per = [[(st.mean(L1[n][d][j][2][k][0] for d in DS8), st.mean(L1[n][d][j][2][k][1] for d in DS8))
                        for j in (0, 1)] for k in range(3)]
                avg = [(st.mean(L1[n][d][j][0] for d in DS8), st.mean(L1[n][d][j][1] for d in DS8)) for j in (0, 1)]
            else:
                per = [[L1[n][ds][j][2][k] for j in (0, 1)] for k in range(3)]
                avg = [L1[n][ds][j][:2] for j in (0, 1)]
            cells = [f'{SHORT[t]} {pm(*per[k][0])} / {pm(*per[k][1])}' for k, t in enumerate(TASKS)]
            print(f'    {ds:12s} ' + '   '.join(cells) + f'   Avg {pm(*avg[0])} / {pm(*avg[1])}')

    print('\nCATS cross-attention output (1a_cross, absolute accuracy) and FFN delta per task')
    for ds in DS8:
        cells = []
        for t in TASKS:
            _, m, s = cats[(ds, '1a_cross', t)]
            _, _, per = delta(cats, ds, '1a_cross', '1b_ffn')
            d, sd = per[TASKS.index(t)]
            cells.append(f'{SHORT[t]} {m:5.1f} +- {s:.1f} / {pm(d, sd)}')
        print(f'  {ds:12s} ' + '   '.join(cells))

    print('\nComponent roles: Layer-1 constructed-task deltas, 8-dataset means')
    for n in ['PatchTST', 'iTransformer', 'PatchTST (P=1)']:
        ma = st.mean(L1[n][ds][0][0] for ds in DS8); mf = st.mean(L1[n][ds][1][0] for ds in DS8)
        print(f'  {n:16s} Attn {ma:+.2f}  FFN {mf:+.2f}  ratio {max(ma, mf) / min(ma, mf):.1f}x')
    acc = st.mean(st.mean(cats[(ds, '1a_cross', t)][1] for t in TASKS) for ds in DS8)
    ffn = st.mean(delta(cats, ds, '1a_cross', '1b_ffn')[0] for ds in DS8)
    print(f'  {"CATS":16s} cross-attention accuracy {acc:.2f}  FFN {ffn:+.2f}')

    print('\nLayer-1 means over the 8 main datasets and with Solar (8 + Solar); diff of the rounded columns')
    DS9 = DS8 + ['Solar']
    pts = {0: ('embed', '1a_attn'), 1: ('1a_attn', '1b_ffn')}
    for n in ['PatchTST', 'iTransformer']:
        for j, name in ((0, 'Attn'), (1, 'FFN')):
            m8, m9 = (r1(st.mean(delta(S[n], ds, *pts[j])[0] for ds in rows)) for rows in (DS8, DS9))
            print(f'  {n:12s} {name:15s} {m8:+5.1f}  {m9:+5.1f}  diff {m9 - m8:+.1f}')
    a8, a9 = (r1(st.mean(st.mean(cats[(ds, '1a_cross', t)][1] for t in TASKS) for ds in rows)) for rows in (DS8, DS9))
    f8, f9 = (r1(st.mean(delta(cats, ds, '1a_cross', '1b_ffn')[0] for ds in rows)) for rows in (DS8, DS9))
    print(f'  {"CATS":12s} {"cross-attn acc.":15s} {a8:5.1f}  {a9:5.1f}  diff {a9 - a8:+.1f}')
    print(f'  {"CATS":12s} {"FFN":15s} {f8:+5.1f}  {f9:+5.1f}  diff {f9 - f8:+.1f}')

    print('\nDeltas summed over the three layers (rounded means)')
    D = {n: {ds: layer_deltas(S[n], ds) for ds in DS8} for n in ['PatchTST', 'PatchTST (P=1)']}
    for ds in DS8 + ['Mean']:
        rows = DS8 if ds == 'Mean' else [ds]
        f = lambda n, key: r1(st.mean(key(D[n][d]) for d in rows))
        print(f'  {ds:12s} P=16: L1 FFN {f("PatchTST", lambda x: x["ffn1"]):+5.1f}  sum FFN {f("PatchTST", lambda x: sum(x[f"ffn{l}"] for l in (1, 2, 3))):+5.1f}'
              f'   P=1: sum Attn {f("PatchTST (P=1)", lambda x: sum(x[f"attn{l}"] for l in (1, 2, 3))):+5.1f}'
              f'  L1 FFN {f("PatchTST (P=1)", lambda x: x["ffn1"]):+5.1f}'
              f'  sum FFN {f("PatchTST (P=1)", lambda x: sum(x[f"ffn{l}"] for l in (1, 2, 3))):+5.1f}'
              + ('' if ds == 'Mean' else f'  max deeper FFN {r1(max(D["PatchTST (P=1)"][ds]["ffn2"], D["PatchTST (P=1)"][ds]["ffn3"])):+5.1f}'))

    print('\nForecasting MSE without attention (pred_len 96, 3 seeds; mean +- sample std)')
    print('  ablated change: per seed, then averaged; from-scratch change: on the 3-seed means (runs not paired)')
    per = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RP, '02_patchtst_noattn/noattn_ablated_mse_perseed.csv'))):
        p, ab = float(r['mse_patchtst']), float(r['mse_noattn'])
        per[r['dataset']].append((p, ab, 100 * (ab / p - 1)))      # change from the MSEs, not the 2-decimal column
    scr = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RP, '02_patchtst_noattn/noattn_scratch_mse_perseed.csv'))):
        scr[r['dataset']].append(float(r['mse']))
    f3 = lambda x: f'{rnd(x, "0.001"):.3f}'
    mp, ma, ms = [], [], []
    for ds in DS8:
        p, ab, inc = (list(x) for x in zip(*per[ds]))
        s = scr[ds]
        mp.append(st.mean(p)); ma.append(st.mean(ab)); ms.append(st.mean(s))
        print(f'  {ds:12s} PatchTST {f3(st.mean(p))} +- {f3(st.stdev(p))}   ablated {f3(st.mean(ab))} +- {f3(st.stdev(ab))} '
              f'({r1(st.mean(inc)):+.1f} +- {r1(st.stdev(inc)):.1f}%)   from scratch {f3(st.mean(s))} +- {f3(st.stdev(s))} '
              f'({r1(100 * (st.mean(s) / st.mean(p) - 1)):+.1f}%)')
    allinc = [x[2] for ds in DS8 for x in per[ds]]
    p, ab, s = st.mean(mp), st.mean(ma), st.mean(ms)
    print(f'  mean of the {len(allinc)} per-run ablation changes: {r1(st.mean(allinc)):+.1f}%')
    print(f'  8-dataset mean MSE: {rnd(p, "0.0001"):.4f} / {rnd(ab, "0.0001"):.4f} ({r1(100 * (ab / p - 1)):+.1f}%) / '
          f'{rnd(s, "0.0001"):.4f} ({r1(100 * (s / p - 1)):+.1f}%)')

    print('\nLayer-1 Attn / FFN deltas by patch length (P=1 and P=16 (stride 8): rounded means)')
    print(f'{"P (stride)":>10s} ' + ' | '.join(f'{ds:>33s}' for ds in DS4))
    ratio = collections.defaultdict(dict)
    for P in (1, 2, 4, 8, 16, 32, 'nonoverlap'):
        cells = []
        for ds in DS4:
            if P in (1, 16):
                (da, sa, _), (df, sf, _) = L1['PatchTST (P=1)' if P == 1 else 'PatchTST'][ds]
            else:
                if P == 'nonoverlap':
                    v = from_long_csv(os.path.join(RP, '12_patch_length_sweep/nonoverlap_perrun.csv'),
                                      dataset=ds)
                else:
                    v = from_long_csv(os.path.join(RP, '12_patch_length_sweep/patch_length_sweep_perrun.csv'),
                                      dataset=ds, patch_len=str(P))
                s = cell_stats(v)
                (da, sa, _), (df, sf, _) = delta(s, ds, 'embed', '1a_attn', False), delta(s, ds, '1a_attn', '1b_ffn', False)
            cells.append(f'{pm(da, sa)} / {pm(df, sf)}')
            ratio[ds][P] = df / da if abs(da) > 0.5 else None
        label = '16 (16)' if P == 'nonoverlap' else f'{P} ({max(P // 2, 1)})'
        print(f'{label:>10s} ' + ' | '.join(cells))
    print('  FFN/Attn ratio (deltas before rounding): ' + '; '.join(
        f'{ds} P=1 {ratio[ds][1]:.2f}x, P>=2 {min(v for P, v in ratio[ds].items() if P != 1):.2f}x to '
        f'{max(v for P, v in ratio[ds].items() if P != 1):.2f}x' for ds in ('ETTm1', 'Electricity', 'Weather')))

    print('\nP=1 with the concatenation adapter, Layer-1 Attn / FFN (rounded means)')
    for ds in DS4:
        s = cell_stats(from_long_csv(os.path.join(RP, '03_patchtst_p1/patchtst_p1_concatadapter_probing_perrun.csv'),
                                     dataset=ds, variant='P1concat'))
        print(f'  {ds:12s} {r1(delta(s, ds, "embed", "1a_attn")[0]):+6.1f} / {r1(delta(s, ds, "1a_attn", "1b_ffn")[0]):+6.1f}')


    print('\nLinear vs. MLP probe on PatchTST (embed accuracy / Layer-1 FFN delta, 9-run means)')
    print('  linear rows: delta of the rounded means; MLP rows: rounded delta of the unrounded means')
    v = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RP, '09_probe_diagnostics/mlp_probe/mlp_probe_4datasets_perrun.csv'))):
        v[(r['probe_type'], r['dataset'], r['task'], r['layer'])].append(float(r['acc']))
    M = {k: st.mean(x) for k, x in v.items()}
    for t in TASKS + ['trend_direction']:
        for probe in ('linear', 'mlp'):
            cells = []
            for ds in ('ETTm1', 'ETTh1', 'Weather', 'Electricity'):
                e, a, b = (M[(probe, ds, t, l)] for l in ('embed', '1a_attn', '1b_ffn'))
                d = r1(b) - r1(a) if probe == 'linear' else b - a
                cells.append(f'{ds} {r1(e):5.1f} {r1(d):+5.1f}')
            print(f'  {t:20s} {probe:6s} ' + '   '.join(cells))

    print('\nInformer Layer-1 deltas, mean adapter')
    rows = {r['dataset']: r for r in csv.DictReader(open(os.path.join(RP, '06_informer/informer_meanadapter_layer1_deltas.csv')))}
    for ds in ['ETTm1', 'ETTh1', 'Weather', 'Electricity']:
        print(f'  {ds:12s} Attn {float(rows[ds]["attn_delta_mean"]):+.2f}  FFN {float(rows[ds]["ffn_delta_mean"]):+.2f}')
    print(f'  {"Mean":12s} Attn {rnd(st.mean(float(r["attn_delta_mean"]) for r in rows.values()), "0.01"):+.2f}  '
          f'FFN {rnd(st.mean(float(r["ffn_delta_mean"]) for r in rows.values()), "0.01"):+.2f}')

    # ---- the main PatchTST runs: every task and probing point ----
    path = os.path.join(RP, '01_patchtst_main/patchtst_3x3_probing_perrun.csv')
    cols = next(csv.reader(open(path)))[4:]                 # the task columns, after dataset, seeds and layer
    allv = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        for t in cols:
            allv[(r['dataset'], r['layer'], t)].append(float(r[t]))
    A = {k: (st.mean(x), st.pstdev(x)) for k, x in allv.items()}
    acc = lambda m, s: f'{round(m, 1):5.1f} +- {round(s, 1):.1f}'            # rounded as in the summary files
    r2 = lambda m, s: f'{rnd(m, "0.001"):6.3f} +- {rnd(s, "0.001"):.3f}'     # R^2, half up from the unrounded values

    print('\nPatchTST embed-layer accuracy on the intra-token tasks (9-run mean); majority: majority-class rate '
          'of dominant_period in the probe sample (08_data_quality/label_balance.json)')
    lb = json.load(open(os.path.join(RP, '08_data_quality/label_balance.json')))
    print(f'  {"":12s} {"trend":>6s} {"dom_p":>6s} {"majority":>8s} {"Vol":>6s} {"DE":>6s} {"SE":>6s}')
    for ds in DS8:
        e = lambda t: f'{round(A[(ds, "embed", t)][0], 1):6.1f}'
        print(f'  {ds:12s} {e("trend_direction")} {e("dominant_period")} {lb[ds]["majority"]["dominant_period"]:8.2f} '
              f'{e("volatility_q4")} {e("diff_energy_q4")} {e("spectral_entropy_q4")}')

    layers = ['embed', '1a_attn', '1b_ffn', '2a_attn', '2b_ffn', '3a_attn', '3b_ffn']
    for ds in ('ETTm1', 'Solar'):
        print(f'\nPatchTST on {ds}, every task and probing point (9-run mean +- population std; R^2 for reg_*)')
        print(f'  {"task":22s} ' + ' '.join(f'{l:>15s}' for l in layers))
        for t in cols:
            f = r2 if t.startswith('reg_') else acc
            print(f'  {t:22s} ' + ' '.join(f'{f(*A[(ds, l, t)]):>15s}' for l in layers))

    print('\nPatchTST reg_variance R^2 at embed and 1b_ffn (9-run mean +- population std), their difference, '
          'and reg_slope R^2 at embed (9-run mean)')
    for ds in DS8:
        (me, se), (mf, sf), (ms, _) = (A[(ds, l, t)] for l, t in (('embed', 'reg_variance'), ('1b_ffn', 'reg_variance'),
                                                                   ('embed', 'reg_slope')))
        print(f'  {ds:12s} embed {r2(me, se)}   1b_ffn {r2(mf, sf)}   difference {rnd(mf - me, "0.001"):+.3f}'
              f'   reg_slope {rnd(ms, "0.001"):.3f}')

    print('\nPatchTST constructed-task Layer-1 deltas at 4 forecasting horizons (9-run mean). pred_len 96: the main '
          'runs, as in the first table (deltas of the rounded means); 192, 336 and 720: mean of the per-run deltas. '
          'Ratio FFN/Attn, "-" where the attention delta is below 1 pp')
    runs = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(RP, '10_cross_horizon/cross_horizon_perrun.csv'))):
        if r['task'] in TASKS:
            runs[(r['dataset'], r['pred_len'], r['model_seed'], r['probe_seed'])][(r['layer'], r['task'])] = float(r['value'])
    for ds in ('ETTm1', 'ETTh1', 'Weather', 'Electricity'):
        for pl in ('96', '192', '336', '720'):
            if pl == '96':
                da, df = L1['PatchTST'][ds][0][0], L1['PatchTST'][ds][1][0]
            else:
                rs = [v for k, v in runs.items() if k[:2] == (ds, pl)]
                assert len(rs) == 9, (ds, pl, len(rs))
                da = st.mean(st.mean(v[('1a_attn', t)] - v[('embed', t)] for t in TASKS) for v in rs)
                df = st.mean(st.mean(v[('1b_ffn', t)] - v[('1a_attn', t)] for t in TASKS) for v in rs)
            ratio = '-' if abs(da) < 1 else f'{rnd(df / da, "0.1"):.1f}x'
            print(f'  {ds:12s} {pl:>4s}  Attn {r1(da):+5.1f}  FFN {r1(df):+5.1f}  ratio {ratio}')


if __name__ == '__main__':
    main()
