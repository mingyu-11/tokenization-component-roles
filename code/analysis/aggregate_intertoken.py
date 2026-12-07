#!/usr/bin/env python
"""Inter-token task Layer-1 deltas across architectures (Appendix B.10, Table 21), 8-dataset mean (Solar excluded).

Attn delta = 1a_attn - embed and FFN delta = 1b_ffn - 1a_attn on the 9-run mean accuracy of each task,
computed from the per-run files (means not rounded before the difference); printed values are rounded half up.
For CATS the first difference, 1a_cross (query side) - embed (key/value side), is a side switch rather
than a layer transition (see results/README.md), so Table 21 gives the accuracy after
cross-attention instead (column attn_acc, empty for the other models).

Usage: python code/analysis/aggregate_intertoken.py [--results results]
Writes results/07_intertoken_tasks/intertoken_layer1_deltas_8ds.csv.
"""
import argparse, collections, csv, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['adjacent_similarity', 'relative_magnitude', 'position_quarter', 'trend_consistency']
DS8 = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Exchange', 'Traffic']


def run_means(path):
    """9-run mean per (dataset, layer, task) from a per-run file (one row per dataset, seeds and layer)."""
    v = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        for t in TASKS:
            v[(r['dataset'], r['layer'], t)].append(float(r[t]))
    assert all(len(x) == 9 for (ds, _, _), x in v.items() if ds in DS8), path
    return {k: st.mean(x) for k, x in v.items()}


def r1(x):
    """Rounding half up to 0.1; a small negative delta keeps its sign (-0.0), as in Table 21."""
    return Decimal(repr(round(x, 9))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    rp = ap.parse_args().results
    archs = [
        ('PatchTST', run_means(os.path.join(rp, '01_patchtst_main/patchtst_3x3_probing_perrun.csv')), '1a_attn'),
        ('iTransformer', run_means(os.path.join(rp, '04_itransformer/itransformer_3x3_probing_perrun.csv')), '1a_attn'),
        ('CATS', run_means(os.path.join(rp, '05_cats/cats_3x3_probing_perrun.csv')), '1a_cross'),
        ('PatchTST-NoAttn', run_means(os.path.join(rp, '02_patchtst_noattn/noattn_ablated_probing_perrun.csv')), '1a_attn'),
    ]
    rows = []
    for name, m, mid in archs:
        for t in TASKS:
            a = st.mean(m[(ds, mid, t)] - m[(ds, 'embed', t)] for ds in DS8)
            f = st.mean(m[(ds, '1b_ffn', t)] - m[(ds, mid, t)] for ds in DS8)
            ab = st.mean(m[(ds, mid, t)] for ds in DS8) if name == 'CATS' else None
            rows.append(dict(model=name, task=t, attn_delta=round(a, 2), ffn_delta=round(f, 2),
                             attn_acc='' if ab is None else round(ab, 2)))
            first = f'Attn {r1(a):+6.1f}' if ab is None else f'abs {r1(ab):6.1f}'
            print(f'{name:16s} {t:20s} {first}  FFN {r1(f):+6.1f}')
    out = os.path.join(rp, '07_intertoken_tasks/intertoken_layer1_deltas_8ds.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
