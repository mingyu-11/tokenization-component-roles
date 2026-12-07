#!/usr/bin/env python
"""Layer-1 deltas per (dataset, task) for the additional probing targets.

Conventions:
  per-run value = acc_best_test (best test accuracy over the probe's training trajectory);
  embed_acc, attn_acc, ffn_acc = 9-run mean accuracy at embed, 1a_attn and 1b_ffn;
  attn_delta = 1a_attn - embed; ffn_delta = 1b_ffn - 1a_attn, averaged over the 9 runs
  (3 model seeds x 3 probe seeds);
  +/- = sqrt(s_a^2 + s_b^2), where s_a and s_b are the population stds of the
  two probing points over the 9 runs, each rounded to 0.1 (columns attn_delta_pm, ffn_delta_pm);
  also given: the sample std of the per-run deltas and d_z = mean / that std (*_delta_sd, *_dz);
  d_z is left empty when that std is 0 (the same delta in every run).

chance = 25% for the quartile tasks and 50% for the two binary ones. The random control is balanced by
construction; the long-range labels are not (the label rate depends on the data), so a constant prediction
can score above 50% there.

Usage:
  python code/analysis/aggregate_additional_targets.py [--dir <folder>]
Reads <dir>/additional_targets_perrun.csv (one row per dataset, model seed, probe seed, layer and task).
The default folder is the shipped results/13_additional_targets. Writes
<dir>/additional_targets_layer1_deltas.csv and prints per-task tables with the 8-dataset mean.
"""
import argparse, csv, itertools, math, os, statistics as st, sys

SHIPPED = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', '13_additional_targets')

LAYERS = ['embed', '1a_attn', '1b_ffn']
QUART = ['seasonal_strength_q4', 'multiscale_ratio_q4']
BIN = ['longrange_consistency', 'control_binary']
TASKS = QUART + BIN
SEEDS = [42, 123, 456]
DATASETS = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity',
            'Exchange', 'Traffic']
FIELD = 'acc_best_test'


def cell(res, ms, ps, layer, task):
    return res[(str(ms), str(ps), layer, task)]


def load_perrun(targets_dir):
    """{dataset: {(model seed, probe seed, layer, task): acc_best_test}} of the PatchTST rows."""
    out = {}
    p = os.path.join(targets_dir, 'additional_targets_perrun.csv')
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            if r['model'] == 'PatchTST':
                out.setdefault(r['dataset'], {})[(r['model_seed'], r['probe_seed'], r['layer'], r['task'])] = \
                    float(r[FIELD])
    return out


def aggregate(ds, perrun):
    res = perrun.get(ds)
    if not res:
        return None
    out = {}
    for task in TASKS:
        emb, att, ffn, d_a, d_f = [], [], [], [], []
        for ms, ps in itertools.product(SEEDS, SEEDS):
            try:
                e = cell(res, ms, ps, 'embed', task)
                a = cell(res, ms, ps, '1a_attn', task)
                f = cell(res, ms, ps, '1b_ffn', task)
            except KeyError:
                continue
            emb.append(e); att.append(a); ffn.append(f)
            d_a.append(a - e); d_f.append(f - a)
        if len(d_a) < 2:
            continue
        sd_a = st.stdev(d_a); sd_f = st.stdev(d_f)
        s_e, s_a, s_f = (round(st.pstdev(v), 1) for v in (emb, att, ffn))
        out[task] = dict(
            n=len(d_a), embed=st.mean(emb), attn_acc=st.mean(att), ffn_acc=st.mean(ffn),
            d_attn=st.mean(d_a), d_attn_pm=math.hypot(s_e, s_a), d_attn_sd=sd_a,
            d_ffn=st.mean(d_f), d_ffn_pm=math.hypot(s_a, s_f), d_ffn_sd=sd_f,
            dz_attn=(st.mean(d_a) / sd_a if sd_a else float('nan')),
            dz_ffn=(st.mean(d_f) / sd_f if sd_f else float('nan')),
            chance=25.0 if task in QUART else 50.0)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=SHIPPED)
    targets_dir = ap.parse_args().dir
    perrun = load_perrun(targets_dir)
    rows, summary = [], {}
    for ds in DATASETS:
        agg = aggregate(ds, perrun)
        if not agg:
            continue
        summary[ds] = agg
    if not summary:
        sys.exit(f'no PatchTST rows in {targets_dir}/additional_targets_perrun.csv')
    for ds, agg in summary.items():
        for task, r in agg.items():
            rows.append(dict(dataset=ds, task=task, n=r['n'],
                             embed_acc=round(r['embed'], 2),
                             attn_acc=round(r['attn_acc'], 2),
                             ffn_acc=round(r['ffn_acc'], 2),
                             chance=r['chance'],
                             attn_delta=round(r['d_attn'], 2),
                             attn_delta_pm=round(r['d_attn_pm'], 3),
                             attn_delta_sd=round(r['d_attn_sd'], 2),
                             attn_dz=(round(r['dz_attn'], 2) if math.isfinite(r['dz_attn']) else ''),
                             ffn_delta=round(r['d_ffn'], 2),
                             ffn_delta_pm=round(r['d_ffn_pm'], 3),
                             ffn_delta_sd=round(r['d_ffn_sd'], 2),
                             ffn_dz=(round(r['dz_ffn'], 2) if math.isfinite(r['dz_ffn']) else '')))
    if rows:
        out_csv = os.path.join(targets_dir, 'additional_targets_layer1_deltas.csv')
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f'wrote {out_csv} ({len(rows)} rows)\n')

    dz = lambda x: f'{x:+5.2f}' if math.isfinite(x) else '    -'     # '-': the same delta in every run
    for task in TASKS:
        print(f'=== {task} ===')
        ds_rows = [(ds, s[task]) for ds, s in summary.items() if task in s]
        for ds, r in ds_rows:
            print(f'  {ds:12s} n={r["n"]:2d} embed {r["embed"]:5.1f} (chance {r["chance"]:4.1f}) '
                  f'| attn {r["d_attn"]:+6.2f}±{r["d_attn_pm"]:3.1f} (per-run sd {r["d_attn_sd"]:4.2f}, dz {dz(r["dz_attn"])}) '
                  f'| ffn {r["d_ffn"]:+6.2f}±{r["d_ffn_pm"]:3.1f} (per-run sd {r["d_ffn_sd"]:4.2f}, dz {dz(r["dz_ffn"])})')
        if len(ds_rows) >= 2:
            ma = st.mean(r['d_attn'] for _, r in ds_rows)
            mf = st.mean(r['d_ffn'] for _, r in ds_rows)
            nffn = sum(1 for _, r in ds_rows if r['d_ffn'] > r['d_attn'])
            print(f'  MEAN over {len(ds_rows)} ds: attn {ma:+.2f} ffn {mf:+.2f} '
                  f'| FFN>attn in {nffn}/{len(ds_rows)}')
        print()
