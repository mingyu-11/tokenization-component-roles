"""Step 2: Compute PatchTST selectivity (Appendix F; the selectivity columns of Table 32).

selectivity(dataset, layer, task) = real_acc(dataset, layer, task)
                                  - control_random(dataset, layer)

Aggregate across 8 datasets (Solar excluded; Section 4, Appendix C.3):
    ETTm1, ETTm2, ETTh1, ETTh2, Weather, Electricity, Traffic, Exchange.

Outputs:
    selectivity_patchtst_per_dataset.csv  -- raw selectivity per (dataset, layer, task)
    selectivity_patchtst_aggregated.csv   -- 8-dataset mean & std per (layer, task)
"""
import os
import numpy as np
import pandas as pd

ROOT = os.environ.get('SELECTIVITY_DIR', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results', '09_probe_diagnostics',
    'selectivity'))

DATASETS_8 = ['ETTm1','ETTm2','ETTh1','ETTh2','Weather','Electricity','Traffic','Exchange']
LAYERS_ORDER = ['embed','1a_attn','1b_ffn','2a_attn','2b_ffn','3a_attn','3b_ffn']

CORE_CONSTRUCTED = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']
INNATE          = ['trend_direction', 'dominant_period',
                   'slope_magnitude_q4', 'local_global_trend']
OTHER_INTRA     = ['change_point']
ALL_TASKS = CORE_CONSTRUCTED + INNATE + OTHER_INTRA


def load():
    cls = pd.read_csv(f"{ROOT}/patchtst_classification_9run.csv")
    ctr = pd.read_csv(f"{ROOT}/patchtst_controls_9run.csv")
    return cls, ctr


def compute_selectivity(cls, ctr):
    """Per-(dataset, layer) selectivity for each task."""
    merged = cls.merge(ctr[['dataset','layer','control_random']],
                       on=['dataset','layer'], how='left')
    sel_rows = []
    for _, r in merged.iterrows():
        ctrl = r['control_random']
        row = {'dataset': r['dataset'], 'layer': r['layer'],
               'control_random': round(ctrl, 3)}
        for task in ALL_TASKS:
            if task in r and pd.notna(r[task]):
                row[task] = round(r[task] - ctrl, 3)
            else:
                row[task] = np.nan
        sel_rows.append(row)
    return pd.DataFrame(sel_rows)


def aggregate(sel_df, datasets):
    """8-dataset mean & std per (layer, task)."""
    sub = sel_df[sel_df['dataset'].isin(datasets)].copy()
    rows = []
    for layer in LAYERS_ORDER:
        layer_rows = sub[sub['layer']==layer]
        if layer_rows.empty: continue
        out = {'layer': layer, 'n_datasets': len(layer_rows)}
        out['control_random_mean'] = round(layer_rows['control_random'].mean(), 3)
        for task in ALL_TASKS:
            vals = layer_rows[task].dropna().values
            out[f"{task}_sel_mean"] = round(np.mean(vals), 2) if len(vals) else np.nan
            out[f"{task}_sel_std"]  = round(np.std(vals, ddof=1), 2) if len(vals)>1 else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def aggregate_raw(cls, datasets):
    """8-dataset mean of raw accuracy per (layer, task) — for sanity comparison."""
    sub = cls[cls['dataset'].isin(datasets)].copy()
    rows = []
    for layer in LAYERS_ORDER:
        lr = sub[sub['layer']==layer]
        if lr.empty: continue
        out = {'layer': layer}
        for task in ALL_TASKS:
            if task in lr.columns:
                out[f"{task}_raw_mean"] = round(lr[task].mean(), 2)
        rows.append(out)
    return pd.DataFrame(rows)


def make_layer1_table(agg_sel, agg_raw):
    """Layer 1 focused table: embed → 1a_attn → 1b_ffn for key tasks."""
    print("\n" + "="*82)
    print("  PatchTST Selectivity — Layer 1 (8-dataset mean, Solar excluded)")
    print("="*82)
    layers = ['embed','1a_attn','1b_ffn']
    sel_idx = agg_sel.set_index('layer')
    raw_idx = agg_raw.set_index('layer')

    def line(label, embed_v, attn_v, ffn_v):
        d = ffn_v - embed_v
        d_attn = attn_v - embed_v
        d_ffn  = ffn_v  - attn_v
        return (f"  {label:28s} {embed_v:>+7.2f} {attn_v:>+7.2f} {ffn_v:>+7.2f}"
                f"   {d_attn:>+6.2f} {d_ffn:>+6.2f}   {d:>+7.2f}")

    print(f"  {'Task':28s} {'embed':>7s} {'1a_attn':>7s} {'1b_ffn':>7s}"
          f"   {'Δ_atn':>6s} {'Δ_ffn':>6s}   {'Δ_emb1b':>7s}")
    print("  " + "-"*78)

    print("  >> CORE_CONSTRUCTED (selectivity)")
    cc_means = {L: [] for L in layers}
    for t in CORE_CONSTRUCTED:
        e = sel_idx.loc['embed',  f'{t}_sel_mean']
        a = sel_idx.loc['1a_attn',f'{t}_sel_mean']
        f = sel_idx.loc['1b_ffn', f'{t}_sel_mean']
        print(line(t, e, a, f))
        cc_means['embed'].append(e); cc_means['1a_attn'].append(a); cc_means['1b_ffn'].append(f)
    print(line("[Constructed avg]",
               np.mean(cc_means['embed']), np.mean(cc_means['1a_attn']), np.mean(cc_means['1b_ffn'])))

    print("\n  >> INNATE (selectivity)")
    in_means = {L: [] for L in layers}
    for t in INNATE:
        e = sel_idx.loc['embed',  f'{t}_sel_mean']
        a = sel_idx.loc['1a_attn',f'{t}_sel_mean']
        f = sel_idx.loc['1b_ffn', f'{t}_sel_mean']
        print(line(t, e, a, f))
        in_means['embed'].append(e); in_means['1a_attn'].append(a); in_means['1b_ffn'].append(f)
    print(line("[Innate avg]",
               np.mean(in_means['embed']), np.mean(in_means['1a_attn']), np.mean(in_means['1b_ffn'])))

    print("\n  >> OTHER_INTRA (selectivity)")
    for t in OTHER_INTRA:
        print(line(t, sel_idx.loc['embed', f'{t}_sel_mean'], sel_idx.loc['1a_attn', f'{t}_sel_mean'],
                   sel_idx.loc['1b_ffn', f'{t}_sel_mean']))

    print("\n  >> Sanity: raw accuracy delta vs selectivity delta (Constructed avg)")
    cc_raw = {L: [] for L in layers}
    for t in CORE_CONSTRUCTED:
        for L in layers:
            cc_raw[L].append(raw_idx.loc[L, f'{t}_raw_mean'])
    raw_delta = np.mean(cc_raw['1b_ffn']) - np.mean(cc_raw['embed'])
    sel_delta = np.mean(cc_means['1b_ffn']) - np.mean(cc_means['embed'])
    print(f"    raw_acc(1b_ffn) - raw_acc(embed)       = {raw_delta:+.2f} pp")
    print(f"    selectivity(1b_ffn) - selectivity(embed) = {sel_delta:+.2f} pp")
    print(f"    discrepancy (should be small) = {raw_delta - sel_delta:+.2f} pp")

    print("\n  >> control_random across layers (should be ~25, flat)")
    for L in LAYERS_ORDER:
        cv = sel_idx.loc[L, 'control_random_mean']
        print(f"    {L:8s}: control_random = {cv:.2f}")


def main():
    cls, ctr = load()
    print(f"Loaded:  cls {cls.shape}, ctr {ctr.shape}")
    print(f"Datasets in CSV: {sorted(cls['dataset'].unique())}")
    print(f"Aggregating over: {DATASETS_8} (Solar excluded)\n")

    sel = compute_selectivity(cls, ctr)
    sel_path = f"{ROOT}/selectivity_patchtst_per_dataset.csv"
    sel.to_csv(sel_path, index=False)
    print(f"  → {sel_path}: {len(sel)} rows")

    agg_sel = aggregate(sel, DATASETS_8)
    agg_raw = aggregate_raw(cls, DATASETS_8)
    agg_path = f"{ROOT}/selectivity_patchtst_aggregated.csv"
    agg_sel.to_csv(agg_path, index=False)
    print(f"  → {agg_path}: {len(agg_sel)} layers")

    make_layer1_table(agg_sel, agg_raw)


if __name__ == '__main__':
    main()
