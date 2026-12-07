#!/usr/bin/env python
"""Component knockout summary (Appendix H, Table 40): MSE rise (%) when the attention or the FFN output is
zeroed in all layers of a frozen model, for PatchTST, iTransformer and CATS on 8 datasets x 3 seeds.

Inputs (per-seed CSVs in results/14_component_knockout/): knockout_patchtst_perseed.csv,
knockout_itransformer_perseed.csv and knockout_cats_perseed.csv.
Per seed, rise = 100 * (MSE_off - MSE_base) / MSE_base. Per dataset: mean and sample std over seeds.
Ratio = mean attention rise over datasets / mean FFN rise over datasets. The leave-one-dataset-out
check recomputes both orderings (FFN rise PatchTST > iTransformer > CATS; ratio PatchTST < iTransformer
< CATS) on each 7-dataset subset.

The second table is Table 41, PatchTST at P = 1 and P = 16: P = 1 from knockout_patchtst_p1_perseed.csv
(ETTh1, ETTm1, Exchange) and from knockout_patchtst_sweep_perseed.csv (Weather); P = 16 from
knockout_patchtst_perseed.csv. The ETTh1 and ETTm1 runs of knockout_patchtst_sweep_perseed.csv, quoted in the caption of
Table 41, are printed separately (that run used a different test batch size).

Usage: python code/analysis/aggregate_knockout.py [--results results/14_component_knockout] [--out <dir>]
Writes knockout_8ds_summary.csv and knockout_8ds_summary.json to --out (default: the --results folder).
"""
import argparse, csv, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DS8 = ['ETTh1', 'ETTm1', 'Weather', 'Electricity', 'ETTh2', 'ETTm2', 'Exchange', 'Traffic']
ARCHS = [('PatchTST', 'knockout_patchtst_perseed.csv'),
         ('iTransformer', 'knockout_itransformer_perseed.csv'),
         ('CATS', 'knockout_cats_perseed.csv')]


def sd(x):
    return st.stdev(x) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', '..', 'results', '14_component_knockout'))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out_dir = a.out or a.results
    os.makedirs(out_dir, exist_ok=True)

    per = {}
    for arch, rel in ARCHS:
        for r in csv.DictReader(open(os.path.join(a.results, rel))):
            b, at, ff = float(r['base_mse']), float(r['attn_off_mse']), float(r['ffn_off_mse'])
            per.setdefault((arch, r['dataset']), []).append(
                (int(r['seed']), 100 * (at - b) / b, 100 * (ff - b) / b, str(r.get('gate_ok', 'True')) == 'True'))

    rows, dsm = [], {}
    for arch, _ in ARCHS:
        print(f'\n== {arch}')
        print(f'{"dataset":12s} {"n":>2s} {"attn_off %":>14s} {"FFN_off %":>14s}  more relied on  gates')
        for ds in DS8:
            v = per.get((arch, ds), [])
            if not v:
                print(f'{ds:12s}  -- missing'); continue
            pa = [x[1] for x in v]; pf = [x[2] for x in v]
            dsm[(arch, ds)] = (st.mean(pa), st.mean(pf))
            who = 'FFN' if st.mean(pf) > st.mean(pa) else 'attn'
            gates = all(x[3] for x in v)
            print(f'{ds:12s} {len(v):2d} {st.mean(pa):+8.1f} ±{sd(pa):4.1f} {st.mean(pf):+8.1f} ±{sd(pf):4.1f}  '
                  f'{who:14s} {gates}')
            rows.append(dict(arch=arch, dataset=ds, n_seeds=len(v), pct_attn_mean=round(st.mean(pa), 2),
                             pct_attn_sd=round(sd(pa), 2), pct_ffn_mean=round(st.mean(pf), 2),
                             pct_ffn_sd=round(sd(pf), 2), more_relied=who, gates_ok=gates))

    summary = {}
    for arch, _ in ARCHS:
        ma = st.mean(dsm[(arch, d)][0] for d in DS8)
        mf = st.mean(dsm[(arch, d)][1] for d in DS8)
        nffn = sum(dsm[(arch, d)][1] > dsm[(arch, d)][0] for d in DS8)
        summary[arch] = dict(attn_off_mean=ma, ffn_off_mean=mf, ratio=ma / mf, ffn_more_relied=nffn, n_ds=8)
        print(f'\n{arch}: attn_off {ma:+.1f}%  FFN_off {mf:+.1f}%  ratio attn/FFN {ma / mf:.2f}  '
              f'FFN relied on more in {nffn}/8')

    loo = []
    for drop in DS8:
        keep = [d for d in DS8 if d != drop]
        v = {arch: (st.mean(dsm[(arch, d)][0] for d in keep), st.mean(dsm[(arch, d)][1] for d in keep))
             for arch, _ in ARCHS}
        ratios = [v[arch][0] / v[arch][1] for arch, _ in ARCHS]
        loo.append(dict(dropped=drop,
                        ffn_order_holds=v['PatchTST'][1] > v['iTransformer'][1] > v['CATS'][1],
                        ratio_order_holds=ratios[0] < ratios[1] < ratios[2],
                        ratios=dict(zip([x for x, _ in ARCHS], ratios))))
    print('\nleave-one-dataset-out: FFN order holds in '
          f'{sum(x["ffn_order_holds"] for x in loo)}/8, ratio order holds in {sum(x["ratio_order_holds"] for x in loo)}/8')
    for arch, _ in ARCHS:
        rs = [x['ratios'][arch] for x in loo]
        print(f'  {arch} ratio range {min(rs):.2f} to {max(rs):.2f}')

    with open(os.path.join(out_dir, 'knockout_8ds_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    json.dump(dict(per_architecture=summary, leave_one_dataset_out=loo),
              open(os.path.join(out_dir, 'knockout_8ds_summary.json'), 'w'), indent=1)
    print(f'\nwrote {out_dir}/knockout_8ds_summary.csv and .json')
    patch_length_table(a.results)


def patch_length_table(results):
    cells, sweep_p1 = {}, {}

    def rise(r):
        b, at, ff = float(r['base_mse']), float(r['attn_off_mse']), float(r['ffn_off_mse'])
        return 100 * (at - b) / b, 100 * (ff - b) / b

    for r in csv.DictReader(open(os.path.join(results, 'knockout_patchtst_p1_perseed.csv'))):
        cells.setdefault((1, r['dataset']), {})[r['seed']] = rise(r)
    for r in csv.DictReader(open(os.path.join(results, 'knockout_patchtst_sweep_perseed.csv'))):
        P, ds = int(r['P']), r['dataset']
        assert P == 1, P
        if ds != 'Weather':
            sweep_p1.setdefault(ds, {})[r['seed']] = rise(r)
        else:
            cells.setdefault((P, ds), {})[r['seed']] = rise(r)
    for r in csv.DictReader(open(os.path.join(results, 'knockout_patchtst_perseed.csv'))):
        cells.setdefault((16, r['dataset']), {})[r['seed']] = rise(r)

    def fmt(v):
        a = [x[0] for x in v.values()]; f = [x[1] for x in v.values()]
        s = (lambda x: f'±{sd(x):4.1f}' if len(x) > 1 else '      ')
        return f'{st.mean(a):+6.1f}{s(a)} {st.mean(f):+6.1f}{s(f)} (n={len(v)})'

    dss = ['ETTh1', 'ETTm1', 'Weather', 'Exchange']
    print('\nTable 41, PatchTST knockout at P = 1 and P = 16: attn_off % / FFN_off % (mean ± sample std over seeds)')
    for P in (1, 16):
        print(f'P={P:2d} ' + ' | '.join(f'{ds}: {fmt(cells[(P, ds)])}' for ds in dss if (P, ds) in cells))
    print('separate P = 1 run, ETTh1 and ETTm1 (other test batch size): ' + ' | '.join(f'{ds}: {fmt(v)}' for ds, v in sweep_p1.items()))


if __name__ == '__main__':
    main()
