#!/usr/bin/env python
"""Probe convergence on the main PatchTST checkpoints (Appendix E.1, Table 30).

Reads the per-run test-accuracy curves (one value every 500 steps) for 3 model seeds x 3 probe seeds:
results/09_probe_diagnostics/convergence/convergence_3x3_curves.json holds them as [dataset][model seed]; in a
folder without it, the per-seed files are read,
  ETTm1: convergence_3x3_ms{42,123,456}_curves.json
  ETTh1, Weather, Electricity: convergence_3x3_<dataset>_ms{42,123,456}_curves.json
takes the best accuracy up to each step count (1k to 80k), and prints the 9-run means of ETTm1 (Table 30,
top), the FFN delta minus the attention delta on the other datasets (Table 30, bottom), which component
leads at each step count, the 30k-to-80k changes quoted in Appendix E.1, and the gap between the 30k
column and the main 9-run probes. Values are rounded half up to 0.1 for printing.

Usage: python code/analysis/aggregate_convergence.py [--results results]
"""
import argparse, csv, json, os
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ['ETTm1', 'ETTh1', 'Weather', 'Electricity']
POINTS = ['embed', '1a_attn', '1b_ffn']
TASKS = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']
STEPS = [1000, 5000, 10000, 20000, 30000, 50000, 80000]


def r1(x):
    return float((Decimal(x.numerator) / Decimal(x.denominator)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)) + 0.0


def load(folder, ds):
    """9-run mean of the best accuracy up to each step count, per (probing point, task, step)."""
    runs = {}
    merged = os.path.join(folder, 'convergence_3x3_curves.json')
    merged = json.load(open(merged)) if os.path.exists(merged) else None
    for s in (42, 123, 456):
        if merged is not None:
            c = merged[ds][str(s)]
        else:
            name = f'convergence_3x3_ms{s}_curves.json' if ds == 'ETTm1' else f'convergence_3x3_{ds}_ms{s}_curves.json'
            c = json.load(open(os.path.join(folder, name)))
        for k, curve in c['runs'].items():
            layer, task, _ = k.split('|')
            best, b = {}, 0.0
            for i, a in enumerate(curve):
                b = max(b, a)
                if (i + 1) * c['eval_every'] in STEPS:
                    best[(i + 1) * c['eval_every']] = b
            runs.setdefault((layer, task), []).append(best)
    mean = {}
    for (layer, task), L in runs.items():
        assert len(L) == 9, (ds, layer, task, len(L))
        for s in STEPS:
            mean[(layer, task, s)] = sum(Fraction(b[s]) for b in L) / 9
    return mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results'))
    rp = ap.parse_args().results
    folder = os.path.join(rp, '09_probe_diagnostics/convergence')
    main30 = {}
    for r in csv.DictReader(open(os.path.join(rp, '01_patchtst_main/patchtst_3x3_probing_perrun.csv'))):
        if r['layer'] in POINTS:
            for t in TASKS:
                main30.setdefault((r['dataset'], r['layer'], t), []).append(Fraction(r[t]))
    M = {ds: load(folder, ds) for ds in DATASETS}
    d = lambda m, t, s: (m[('1a_attn', t, s)] - m[('embed', t, s)], m[('1b_ffn', t, s)] - m[('1a_attn', t, s)])

    print('Table 30, top: ETTm1 probing accuracy (9-run mean) by probe steps')
    print(f'{"point":8s} {"task":18s} ' + ' '.join(f'{s // 1000:>5d}k' for s in STEPS))
    for t in TASKS:
        for p in POINTS:
            print(f'{p:8s} {t[:-3]:18s} ' + ' '.join(f'{r1(M["ETTm1"][(p, t, s)]):6.1f}' for s in STEPS))
    print('\nTable 30, bottom: FFN delta minus Attn delta (pp; positive: the FFN leads)')
    for ds in DATASETS[1:]:
        for t in TASKS:
            print(f'{ds:12s} {t[:-3]:18s} ' + ' '.join(f'{r1(d(M[ds], t, s)[1] - d(M[ds], t, s)[0]):+6.1f}' for s in STEPS))

    print('\nAppendix E.1')
    for ds in DATASETS:
        m = M[ds]
        lead = {t: ''.join('F' if d(m, t, s)[1] > d(m, t, s)[0] else 'A' for s in STEPS) for t in TASKS}
        gain = {t: r1(m[('1b_ffn', t, 80000)] - m[('1b_ffn', t, 30000)]) for t in TASKS}
        gap = {p: max(abs(r1(m[(p, t, 30000)]) - r1(sum(main30[(ds, p, t)]) / len(main30[(ds, p, t)]))) for t in TASKS)
               for p in POINTS}
        print(f'  {ds}: leading component by step (A: attention, F: FFN) '
              + ', '.join(f'{t[:-3]} {lead[t]}' for t in TASKS))
        print(f'    1b_ffn accuracy from 30k to 80k: ' + ', '.join(f'{t[:-3]} {gain[t]:+.1f}' for t in TASKS)
              + f';  largest |30k - main table| per point: ' + ', '.join(f'{p} {gap[p]:.1f}' for p in POINTS))
        if ds == 'ETTm1':
            emb = max(abs(m[('embed', t, s)] - m[('embed', t, 5000)]) for t in TASKS for s in STEPS[1:])
            print(f'    largest embed change after 5k: {r1(emb):.1f} pp;  FFN/Attn ratio 30k -> 80k: '
                  + ', '.join(f'{t[:-3]} {float(d(m, t, 30000)[1] / d(m, t, 30000)[0]):.2f}x -> '
                              f'{float(d(m, t, 80000)[1] / d(m, t, 80000)[0]):.2f}x' for t in TASKS))


if __name__ == '__main__':
    main()
