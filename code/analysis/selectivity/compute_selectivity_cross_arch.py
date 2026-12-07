"""Step 3: Cross-architecture selectivity (iTransformer, CATS, PatchTST-NoAttn; Appendix F, Tables 33 and 34).

For each architecture, computes:
  - Per-(dataset, layer, task) selectivity = real_acc - control_random
  - 8-dataset aggregate (Solar excluded, Exchange included)
  - Layer 1 a-block delta and b-block delta vs embed
Also prints the CATS within-Q trajectory (Table 34 and the footnote of Table 33).

Outputs:
  selectivity_{arch}_per_dataset.csv
  selectivity_{arch}_aggregated.csv
  selectivity_cross_architecture.csv  -- focused L1 comparison across 4 archs
"""
import os
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd

ROOT = os.environ.get('SELECTIVITY_DIR', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results', '09_probe_diagnostics',
    'selectivity'))

DATASETS_8 = ['ETTm1','ETTm2','ETTh1','ETTh2','Weather','Electricity','Traffic','Exchange']

CORE_CONSTRUCTED = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']
INNATE_ALL       = ['trend_direction', 'dominant_period',
                    'slope_magnitude_q4', 'local_global_trend']
INNATE_STABLE    = ['trend_direction', 'dominant_period', 'local_global_trend']
OTHER_INTRA      = ['change_point']
ALL_TASKS = CORE_CONSTRUCTED + INNATE_ALL + OTHER_INTRA

# Per-architecture: (csv_prefix, a-block layer name, b-block layer name, a_label_for_table)
ARCH_SPEC = {
    'patchtst':         {'cls': 'patchtst_classification_9run.csv',
                         'ctr': 'patchtst_controls_9run.csv',
                         'a_layer': '1a_attn', 'b_layer': '1b_ffn',
                         'a_label': 'attn', 'b_label': 'ffn'},
    'patchtst_noattn':  {'cls': 'patchtst_noattn_classification_9run.csv',
                         'ctr': 'patchtst_noattn_controls_9run.csv',
                         'a_layer': '1a_attn', 'b_layer': '1b_ffn',
                         'a_label': 'attn(ablated)', 'b_label': 'ffn'},
    'itransformer':     {'cls': 'itransformer_classification_9run.csv',
                         'ctr': 'itransformer_controls_9run.csv',
                         'a_layer': '1a_attn', 'b_layer': '1b_ffn',
                         'a_label': 'attn', 'b_label': 'ffn'},
    'cats':             {'cls': 'cats_classification_9run.csv',
                         'ctr': 'cats_controls_9run.csv',
                         'a_layer': '1a_cross', 'b_layer': '1b_ffn',
                         'a_label': 'cross', 'b_label': 'ffn'},
}


def load(arch):
    cls = pd.read_csv(f"{ROOT}/{ARCH_SPEC[arch]['cls']}")
    ctr = pd.read_csv(f"{ROOT}/{ARCH_SPEC[arch]['ctr']}")
    return cls, ctr


def compute_selectivity(cls, ctr):
    merged = cls.merge(ctr[['dataset','layer','control_random']],
                       on=['dataset','layer'], how='left')
    rows = []
    for _, r in merged.iterrows():
        ctrl = r['control_random']
        row = {'dataset': r['dataset'], 'layer': r['layer'],
               'control_random': round(ctrl, 3)}
        for task in ALL_TASKS:
            if task in r and pd.notna(r[task]):
                row[task] = round(r[task] - ctrl, 3)
            else:
                row[task] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(sel_df, datasets):
    sub = sel_df[sel_df['dataset'].isin(datasets)].copy()
    rows = []
    for layer in sorted(sub['layer'].unique(), key=_layer_sort_key):
        lr = sub[sub['layer']==layer]
        out = {'layer': layer, 'n_datasets': len(lr),
               'control_random_mean': round(lr['control_random'].mean(), 3)}
        for task in ALL_TASKS:
            vals = lr[task].dropna().values
            out[f"{task}_sel_mean"] = round(np.mean(vals), 2) if len(vals) else np.nan
            out[f"{task}_sel_std"]  = round(np.std(vals, ddof=1), 2) if len(vals)>1 else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def aggregate_raw(cls, datasets):
    sub = cls[cls['dataset'].isin(datasets)].copy()
    rows = []
    for layer in sorted(sub['layer'].unique(), key=_layer_sort_key):
        lr = sub[sub['layer']==layer]
        out = {'layer': layer}
        for task in ALL_TASKS:
            if task in lr.columns:
                out[f"{task}_raw_mean"] = round(lr[task].mean(), 2)
        rows.append(out)
    return pd.DataFrame(rows)


def _layer_sort_key(L):
    if L == 'embed': return (-1, '')
    if L == 'norm':  return (999, '')
    if len(L) >= 2 and L[0].isdigit():
        return (int(L[0]), L[1:])
    return (998, L)


def layer1_deltas(agg_sel, agg_raw, a_layer, b_layer, task_list):
    """Returns dict of arrays: per-task delta_a (a-block), delta_b (b-block).
    embed → a_layer (delta_a), a_layer → b_layer (delta_b).
    Returns {'sel_a': [...], 'sel_b': [...], 'raw_a': [...], 'raw_b': [...]}.
    """
    sel = agg_sel.set_index('layer')
    raw = agg_raw.set_index('layer')
    out = {'sel_a': [], 'sel_b': [], 'raw_a': [], 'raw_b': []}
    for t in task_list:
        e_s  = sel.loc['embed',  f'{t}_sel_mean']
        a_s  = sel.loc[a_layer,  f'{t}_sel_mean']
        b_s  = sel.loc[b_layer,  f'{t}_sel_mean']
        e_r  = raw.loc['embed',  f'{t}_raw_mean']
        a_r  = raw.loc[a_layer,  f'{t}_raw_mean']
        b_r  = raw.loc[b_layer,  f'{t}_raw_mean']
        out['sel_a'].append(a_s - e_s)
        out['sel_b'].append(b_s - a_s)
        out['raw_a'].append(a_r - e_r)
        out['raw_b'].append(b_r - a_r)
    return out


def cats_q_side(sel):
    """CATS within-Q trajectory (Table 34): constructed-task selectivity at each query-side sub-layer, mean over
    the 8 datasets and the 3 tasks, rounded half up to 0.01; each sub-layer delta is the difference of the
    rounded column, as in the paper."""
    sub = sel[sel['dataset'].isin(DATASETS_8)]
    print("\n  CATS within-Q selectivity trajectory (constructed task average, 8-dataset mean)")
    prev = first = None
    for layer in ['1a_cross', '1b_ffn', '2a_cross', '2b_ffn', '3a_cross', '3b_ffn']:
        vals = [Fraction(repr(float(v))) for v in sub[sub['layer'] == layer][CORE_CONSTRUCTED].values.ravel()]
        assert len(vals) == len(DATASETS_8) * len(CORE_CONSTRUCTED), layer
        m = (Decimal((sum(vals) / len(vals)).numerator) / Decimal((sum(vals) / len(vals)).denominator)).quantize(
            Decimal('0.01'), rounding=ROUND_HALF_UP)
        step = '--- (start; cross-attention output)' if prev is None else f'{m - prev:+.2f}'
        print(f"    {layer:9s} {m:+7.2f}   {step}")
        first = m if first is None else first
        prev = m
    print(f"    total post-1a_cross gain {prev - first:+.2f} over 5 sub-layers")


def main():
    cross_rows = []
    for arch, spec in ARCH_SPEC.items():
        print(f"\n=== {arch} ===")
        cls, ctr = load(arch)
        print(f"  cls {cls.shape}, ctr {ctr.shape}, "
              f"datasets={sorted(cls['dataset'].unique())}")

        sel = compute_selectivity(cls, ctr)
        sel.to_csv(f"{ROOT}/selectivity_{arch}_per_dataset.csv", index=False)

        agg_sel = aggregate(sel, DATASETS_8)
        agg_raw = aggregate_raw(cls, DATASETS_8)
        agg_sel.to_csv(f"{ROOT}/selectivity_{arch}_aggregated.csv", index=False)
        print(f"  → selectivity_{arch}_per_dataset.csv ({len(sel)} rows)")
        print(f"  → selectivity_{arch}_aggregated.csv ({len(agg_sel)} layers)")
        if arch == 'cats':
            cats_q_side(sel)

        # Cross-arch: Layer 1 deltas, constructed average + innate average
        cc = layer1_deltas(agg_sel, agg_raw, spec['a_layer'], spec['b_layer'], CORE_CONSTRUCTED)
        in_stable = layer1_deltas(agg_sel, agg_raw, spec['a_layer'], spec['b_layer'], INNATE_STABLE)
        in_all   = layer1_deltas(agg_sel, agg_raw, spec['a_layer'], spec['b_layer'], INNATE_ALL)

        sel_idx = agg_sel.set_index('layer')
        ctr_e  = sel_idx.loc['embed', 'control_random_mean']
        ctr_a  = sel_idx.loc[spec['a_layer'], 'control_random_mean']
        ctr_b  = sel_idx.loc[spec['b_layer'], 'control_random_mean']

        cross_rows.append({
            'arch': arch,
            'a_block': spec['a_label'],
            'b_block': spec['b_label'],
            # Constructed averages
            'constructed_sel_delta_a':  round(np.mean(cc['sel_a']), 2),
            'constructed_sel_delta_b':  round(np.mean(cc['sel_b']), 2),
            'constructed_sel_delta_total': round(np.mean(cc['sel_a']) + np.mean(cc['sel_b']), 2),
            'constructed_raw_delta_a':  round(np.mean(cc['raw_a']), 2),
            'constructed_raw_delta_b':  round(np.mean(cc['raw_b']), 2),
            'constructed_raw_delta_total': round(np.mean(cc['raw_a']) + np.mean(cc['raw_b']), 2),
            # Innate stable (3 tasks) averages
            'innate_stable_sel_delta_a': round(np.mean(in_stable['sel_a']), 2),
            'innate_stable_sel_delta_b': round(np.mean(in_stable['sel_b']), 2),
            # Innate all (4 tasks)
            'innate_all_sel_delta_a':    round(np.mean(in_all['sel_a']), 2),
            'innate_all_sel_delta_b':    round(np.mean(in_all['sel_b']), 2),
            # Control sanity
            'ctrl_embed': round(ctr_e, 3),
            'ctrl_a':     round(ctr_a, 3),
            'ctrl_b':     round(ctr_b, 3),
            'ctrl_max_drift': round(max(abs(ctr_a-ctr_e), abs(ctr_b-ctr_e), abs(ctr_b-ctr_a)), 3),
        })

        # Per-arch print
        print(f"\n  Layer 1 selectivity & raw deltas (constructed avg):")
        print(f"    {'block':<12s}  {'sel_Δ':>8s}  {'raw_Δ':>8s}  {'discrepancy':>12s}")
        sa = np.mean(cc['sel_a']); ra = np.mean(cc['raw_a'])
        sb = np.mean(cc['sel_b']); rb = np.mean(cc['raw_b'])
        print(f"    {spec['a_label']:<12s}  {sa:>+8.2f}  {ra:>+8.2f}  {ra-sa:>+12.2f}")
        print(f"    {spec['b_label']:<12s}  {sb:>+8.2f}  {rb:>+8.2f}  {rb-sb:>+12.2f}")
        print(f"    total       {sa+sb:>+8.2f}  {ra+rb:>+8.2f}  {(ra+rb)-(sa+sb):>+12.2f}")
        # control flatness
        print(f"  Control random flatness: embed={ctr_e:.2f}, "
              f"{spec['a_label']}={ctr_a:.2f}, {spec['b_label']}={ctr_b:.2f}, "
              f"max drift={max(abs(ctr_a-ctr_e), abs(ctr_b-ctr_e), abs(ctr_b-ctr_a)):.3f}pp")

    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(f"{ROOT}/selectivity_cross_architecture.csv", index=False)
    print(f"\n→ {ROOT}/selectivity_cross_architecture.csv")
    print()
    # Pretty print cross-arch table
    print("="*98)
    print("  CROSS-ARCHITECTURE LAYER 1 SELECTIVITY (8-dataset mean, Solar excluded)")
    print("="*98)
    print(f"  {'arch':<18s} {'a-block':<14s} {'Δa(sel)':>9s} {'Δb(sel)':>9s} {'Δa(raw)':>9s} {'Δb(raw)':>9s}    {'dominant':>10s}")
    for r in cross_rows:
        sel_a = r['constructed_sel_delta_a']
        sel_b = r['constructed_sel_delta_b']
        raw_a = r['constructed_raw_delta_a']
        raw_b = r['constructed_raw_delta_b']
        # Dominant block by selectivity (not defined for CATS: its a-block delta crosses the KV/Q side switch)
        if r['arch'] == 'cats':
            dom = "side switch"
        elif sel_b > sel_a + 1.0:
            dom = f"{r['b_block']} (b)"
        elif sel_a > sel_b + 1.0:
            dom = f"{r['a_block']} (a)"
        else:
            dom = "tie"
        print(f"  {r['arch']:<18s} {r['a_block']:<14s} {sel_a:>+9.2f} {sel_b:>+9.2f} "
              f"{raw_a:>+9.2f} {raw_b:>+9.2f}    {dom:>10s}")

    print("\n  Innate-stable (3 tasks: trend_direction, dominant_period, local_global_trend)")
    print(f"  {'arch':<18s} {'Δa(sel)':>9s} {'Δb(sel)':>9s}")
    for r in cross_rows:
        print(f"  {r['arch']:<18s} {r['innate_stable_sel_delta_a']:>+9.2f} "
              f"{r['innate_stable_sel_delta_b']:>+9.2f}")

    print("\n  Control random flatness check:")
    print(f"  {'arch':<18s} {'embed':>8s} {'a-block':>8s} {'b-block':>8s} {'max drift':>10s}")
    for r in cross_rows:
        print(f"  {r['arch']:<18s} {r['ctrl_embed']:>8.2f} {r['ctrl_a']:>8.2f} "
              f"{r['ctrl_b']:>8.2f} {r['ctrl_max_drift']:>10.3f}")


if __name__ == '__main__':
    main()
