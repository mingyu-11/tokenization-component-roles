#!/usr/bin/env python
"""Activation patching on PatchTST and iTransformer, from the per-sample files in results/11_activation_patching.

Each per-sample row is one test window of one model seed (3 seeds x 100 windows = 300 pairs per cell). It holds
the MSE of the clean run, of the corrupted run, and of the corrupted run with one component's clean output
restored; effect = mse_corrupt - mse_patched is the MSE that restoring the component recovers.

Prints means over the 300 pairs, rounded half up (3 decimals for MSE, 2 for d_z):
  * PatchTST, Layer 1, 8 datasets: damage (mse_corrupt - mse_clean), the attention and FFN effects, their
    difference, Cohen's d_z of the paired difference (mean / sample std over the 300 pairs), and p of a
    two-sided paired t-test on the 100 windows averaged over the seeds;
  * PatchTST, every encoder layer: the attention and FFN effects per dataset;
  * PatchTST at P = 16 and P = 1 (ETTh1, ETTm1): the Layer-1 effects, and d_z and p at P = 1;
  * iTransformer, Layer 1, under temporal and cross-variate corruption: the effects, d_z and p.

Usage: python code/analysis/aggregate_patching.py [--results results]
"""
import argparse, collections, csv, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DS8 = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Exchange', 'Traffic']
TARGETS = ['L1_attn', 'L1_ffn', 'L2_attn', 'L2_ffn', 'L3_attn', 'L3_ffn']


def rnd(x, q):
    """Rounding half up of the decimal value to the quantum q."""
    return float(Decimal(repr(round(x, 9))).quantize(Decimal(q), rounding=ROUND_HALF_UP)) + 0.0   # no -0.0


def f3(x):
    return f'{rnd(x, "0.001"):+.3f}'


def paired(attn, ffn):
    """attn, ffn: {(seed, window): effect}. Returns the mean of ffn - attn, d_z over the pairs, and p of the
    paired t-test on the windows averaged over the seeds."""
    assert sorted(attn) == sorted(ffn) and len(attn) == 300, len(attn)
    d = [ffn[k] - attn[k] for k in attn]
    win = collections.defaultdict(lambda: ([], []))
    for (seed, w), a in attn.items():
        win[w][0].append(a)
        win[w][1].append(ffn[(seed, w)])
    assert len(win) == 100 and all(len(a) == 3 for a, _ in win.values())
    wa = [st.mean(a) for a, _ in win.values()]
    wf = [st.mean(f) for _, f in win.values()]
    return st.mean(d), st.mean(d) / st.stdev(d), stats.ttest_rel(wf, wa).pvalue


def load_patchtst(path):
    """{(dataset, target): {(seed, window): row}} from a PatchTST per-sample file."""
    out = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        out[(r['dataset'], r['target'])][(r['seed'], r['sample_idx'])] = r
    return out


def effects(rows):
    return {k: float(r['effect']) for k, r in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    RP = os.path.join(ap.parse_args().results, '11_activation_patching')

    pt = load_patchtst(os.path.join(RP, 'patching_persample.csv'))
    pt.update(load_patchtst(os.path.join(RP, 'ETTh2_ETTm2_Exchange_Traffic/patching_other_datasets_persample.csv')))

    print('PatchTST, Layer 1 (MSE recovered; mean over the 300 pairs)')
    print(f'  {"":12s} {"damage":>7s} {"L1_attn":>7s} {"L1_ffn":>7s} {"FFN-attn":>8s} {"d_z":>6s} {"p":>8s}')
    for ds in DS8:
        a, f = effects(pt[(ds, 'L1_attn')]), effects(pt[(ds, 'L1_ffn')])
        damage = st.mean(float(r['mse_corrupt']) - float(r['mse_clean']) for r in pt[(ds, 'L1_attn')].values())
        diff, dz, p = paired(a, f)
        print(f'  {ds:12s} {rnd(damage, "0.001"):7.3f} {f3(st.mean(a.values())):>7s} {f3(st.mean(f.values())):>7s} '
              f'{f3(diff):>8s} {rnd(dz, "0.01"):+6.2f} {p:8.1e}')

    print('\nPatchTST, every encoder layer (MSE recovered; mean over the 300 pairs)')
    print(f'  {"":8s} ' + ' '.join(f'{ds:>11s}' for ds in DS8))
    for t in TARGETS:
        print(f'  {t:8s} ' + ' '.join(f'{f3(st.mean(effects(pt[(ds, t)]).values())):>11s}' for ds in DS8))

    p1 = load_patchtst(os.path.join(RP, 'patchtst_p1/patching_p1_persample.csv'))
    print('\nPatchTST, Layer 1 at P = 16 and P = 1 (MSE recovered; mean over the 300 pairs); d_z and p at P = 1')
    for ds in ('ETTh1', 'ETTm1'):
        a16, f16 = (st.mean(effects(pt[(ds, t)]).values()) for t in ('L1_attn', 'L1_ffn'))
        a1, f1 = effects(p1[(ds, 'L1_attn')]), effects(p1[(ds, 'L1_ffn')])
        _, dz, p = paired(a1, f1)
        print(f'  {ds:12s} P=16: L1_attn {f3(a16)}  L1_ffn {f3(f16)}   P=1: L1_attn {f3(st.mean(a1.values()))}  '
              f'L1_ffn {f3(st.mean(f1.values()))}  d_z {rnd(dz, "0.01"):+.2f}  p {p:.1e}')

    print('\niTransformer, Layer 1 (MSE recovered; mean over the 300 pairs)')
    for kind, name in (('temporal', 'itransformer_temporal/itransformer_temporal_patching_persample.csv'),
                       ('cross-variate', 'itransformer_crossvariate/itransformer_crossvariate_patching_persample.csv')):
        eff = collections.defaultdict(lambda: ({}, {}))
        for r in csv.DictReader(open(os.path.join(RP, name))):
            eff[r['dataset']][0][(r['seed'], r['sample'])] = float(r['effect_L1_attn'])
            eff[r['dataset']][1][(r['seed'], r['sample'])] = float(r['effect_L1_ffn'])
        for ds, (a, f) in eff.items():
            _, dz, p = paired(a, f)
            print(f'  {kind:13s} {ds:12s} L1_attn {f3(st.mean(a.values()))}  L1_ffn {f3(st.mean(f.values()))}  '
                  f'd_z {rnd(dz, "0.01"):+.2f}  p {p:.1e}')


if __name__ == '__main__':
    main()
