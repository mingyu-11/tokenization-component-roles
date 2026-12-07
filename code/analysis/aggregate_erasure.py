#!/usr/bin/env python
"""Feature-level erasure in frozen PatchTST (Appendix I, Table 42).

Reads results/15_feature_erasure/feature_erasure_perseed.csv (one row per dataset, model seed and constructed
task; in a folder without it, the per-process files feature_erasure_perseed_<tag>.csv)
and prints, per (dataset, task) as means over the 3 model seeds: the share of dimensions INLP removes,
the probe accuracy before and after erasure, the share of representation energy removed by erasure and by
the random-label control, and the cost difference (MSE increase per unit of removed energy, erasure minus
control) with its sample std. Then the numbers quoted in the text of Appendix I.

Usage: python code/analysis/aggregate_erasure.py [--results results]
"""
import argparse, csv, glob, os, statistics as st
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = [(d, t) for d in ('ETTm1', 'Weather', 'Electricity', 'ETTh1')
         for t in ('volatility', 'diff_energy', 'spectral_entropy')]
CAP = 120          # 40 iterations x at most 3 directions


def rnd(x, q):
    return float(Decimal(repr(round(x, 9))).quantize(Decimal(q), rounding=ROUND_HALF_UP)) + 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    rr = ap.parse_args().results
    runs = defaultdict(lambda: defaultdict(list))
    d = os.path.join(rr, '15_feature_erasure')
    merged = os.path.join(d, 'feature_erasure_perseed.csv')
    for f in [merged] if os.path.exists(merged) else sorted(glob.glob(os.path.join(d, 'feature_erasure_perseed_*.csv'))):
        for r in csv.DictReader(open(f)):
            for k, v in r.items():
                if k not in ('dataset', 'task'):
                    runs[(r['dataset'], r['task'])][k].append(float(v))

    print('Table 42 (Removed %, Probe %, Energy % erasure / control, cost difference +- sample std)')
    rows = {}
    for k in ORDER:
        a = runs[k]
        assert len(a['norm_diff']) == 3, (k, len(a['norm_diff']))
        rows[k] = dict(removed=100 * st.mean(a['D_over_d']), before=st.mean(a['inlp_acc_before']),
                       after=st.mean(a['inlp_acc_after']), e_real=100 * st.mean(a['energy_real_inlp']),
                       e_rand=100 * st.mean(a['energy_rand_inlp']), cost=st.mean(a['norm_diff']),
                       cost_sd=st.stdev(a['norm_diff']), capped=sum(d >= CAP for d in a['D_real']))
        r = rows[k]
        print(f'  {k[0]:12s} {k[1]:17s} {rnd(r["removed"], "1"):3.0f}   {rnd(r["before"], "0.1"):4.1f} -> '
              f'{rnd(r["after"], "0.1"):4.1f}   {rnd(r["e_real"], "0.1"):4.1f} / {rnd(r["e_rand"], "0.1"):4.1f}   '
              f'{rnd(r["cost"], "0.01"):+.2f} +- {rnd(r["cost_sd"], "0.01"):.2f}'
              + (f'   ({r["capped"]} of 3 runs at the iteration cap)' if r['capped'] else ''))

    big = {k: r for k, r in rows.items() if k[0] != 'ETTh1'}      # d_model = 128
    print('\nAppendix I, d_model = 128 (ETTm1, Weather, Electricity)')
    print(f'  removed: {rnd(min(r["removed"] for r in big.values()), "1"):.0f} to '
          f'{rnd(max(r["removed"] for r in big.values()), "1"):.0f}%')
    capped = [k for k, r in big.items() if r['capped']]
    print(f'  cells with runs at the cap: {capped}; probe after erasure there: '
          + ', '.join(f'{rnd(big[k]["after"], "0.1"):.1f}' for k in capped))
    above = [k for k, r in big.items() if r['cost'] > 0]
    below = [k for k, r in big.items() if r['cost'] <= 0]
    print(f'  cost above the control in {len(above)} cells, below in {len(below)}: {below}')
    print('  |cost difference| > 1 sample std: '
          + str([(k, 'above' if big[k]['cost'] > 0 else 'below') for k in big if abs(big[k]['cost']) > big[k]['cost_sd']]))


if __name__ == '__main__':
    main()
