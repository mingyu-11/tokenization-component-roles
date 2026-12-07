"""Step 4: Paired t-test + Cohen's d for selectivity gains (Appendix F: Table 32 and the text above it).

For PatchTST (primary), test whether task selectivity at 1b_ffn
is significantly higher than at embed, across 8 datasets (Solar excluded).

Also test:
  - 1a_attn vs embed (attention-only contribution)
  - 1b_ffn vs 1a_attn (FFN-only contribution)
  - aggregate across constructed tasks (24 paired obs = 3 tasks × 8 datasets)
  - the 8 dataset means of the constructed tasks (task '[DATASET_MEANS]'): the three tasks of a
    dataset are probed on the same forecasters, so the 24 pairs are not independent

Outputs:
  selectivity_patchtst_significance.csv  (per-task & per-comparison stats, rounded to 3 decimals)
The printed tables round the unrounded statistics half up.
"""
import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get('SELECTIVITY_DIR', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results', '09_probe_diagnostics',
    'selectivity'))

DATASETS_8 = ['ETTm1','ETTm2','ETTh1','ETTh2','Weather','Electricity','Traffic','Exchange']

CORE_CONSTRUCTED = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']
INNATE_STABLE    = ['trend_direction', 'dominant_period', 'local_global_trend']
SLOPE_Q4         = ['slope_magnitude_q4']
CHANGE_POINT     = ['change_point']
MEANS_TEST_GROUPS = ['CORE_CONSTRUCTED']    # groups that also get the test on the 8 dataset means


def half_up(x, places=2):
    """x rounded half up (1.585 -> 1.59), formatted with a sign."""
    return f"{Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):+.{places}f}"


def cohens_d_paired(differences):
    """Cohen's d for paired samples = mean(diff) / std(diff, ddof=1)."""
    diffs = np.asarray(differences)
    if len(diffs) < 2:
        return np.nan
    return float(np.mean(diffs) / np.std(diffs, ddof=1))


def effect_label(d):
    a = abs(d)
    if a >= 2.0: return "huge"
    if a >= 1.2: return "very large"
    if a >= 0.8: return "large"
    if a >= 0.5: return "medium"
    if a >= 0.2: return "small"
    return "negligible"


def paired_test(sel_df, layer_a, layer_b, task, datasets):
    """Paired test of sel(layer_b, task) - sel(layer_a, task) > 0 across datasets."""
    sub = sel_df[sel_df['dataset'].isin(datasets)]
    a_vals = []
    b_vals = []
    for ds in datasets:
        rows_a = sub[(sub['dataset']==ds) & (sub['layer']==layer_a)][task].values
        rows_b = sub[(sub['dataset']==ds) & (sub['layer']==layer_b)][task].values
        if len(rows_a) and len(rows_b):
            a_vals.append(rows_a[0])
            b_vals.append(rows_b[0])
    a = np.array(a_vals); b = np.array(b_vals)
    diffs = b - a
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    std_diff  = float(np.std(diffs, ddof=1)) if n > 1 else float('nan')
    # Two-sided paired t-test
    t_stat, p_two = stats.ttest_rel(b, a)
    # One-sided p-value (b > a) — convert two-sided
    if t_stat > 0:
        p_one = p_two / 2.0
    else:
        p_one = 1.0 - p_two / 2.0
    d = cohens_d_paired(diffs)
    return {
        'n': n,
        'mean_diff': round(mean_diff, 3),
        'std_diff':  round(std_diff, 3),
        't_stat':    round(float(t_stat), 3),
        'p_two_sided': p_two,
        'p_one_sided': p_one,
        'cohens_d':   round(d, 3),
        'effect':     effect_label(d),
        'per_dataset_diff': dict(zip(DATASETS_8, [round(x,2) for x in diffs])),
        '_mean_diff': mean_diff, '_std_diff': std_diff, '_t': float(t_stat), '_d': d,
    }


def fmt_p(p):
    if p < 1e-6: return "<1e-6"
    if p < 1e-4: return f"{p:.2e}"
    if p < 1e-3: return f"{p:.4f}"
    return f"{p:.4f}"


def run_arch(arch_label, sel_path, comparisons, task_groups):
    """comparisons = list of (layer_a, layer_b, comparison_label)
       task_groups = dict label -> list of tasks"""
    sel = pd.read_csv(sel_path)
    rows = []
    for cmp_a, cmp_b, cmp_label in comparisons:
        for group_label, tasks in task_groups.items():
            # Per-task tests
            per_task = []
            all_diffs_pooled = []
            for t in tasks:
                r = paired_test(sel, cmp_a, cmp_b, t, DATASETS_8)
                r['arch'] = arch_label
                r['comparison'] = cmp_label
                r['layer_a'] = cmp_a
                r['layer_b'] = cmp_b
                r['group'] = group_label
                r['task'] = t
                rows.append(r)
                per_task.append(r)
                # Pool diffs for group-level test
                sub = sel[sel['dataset'].isin(DATASETS_8)]
                a_vals = sub[sub['layer']==cmp_a].set_index('dataset')[t].reindex(DATASETS_8).values
                b_vals = sub[sub['layer']==cmp_b].set_index('dataset')[t].reindex(DATASETS_8).values
                all_diffs_pooled.extend((b_vals - a_vals).tolist())
            # Group-level pooled test (treat each (dataset, task) as an observation)
            tests = [('[POOLED]', np.array(all_diffs_pooled))]
            if group_label in MEANS_TEST_GROUPS:
                # one observation per dataset: the mean of its tasks' differences
                tests.append(('[DATASET_MEANS]',
                              np.array(all_diffs_pooled).reshape(len(tasks), len(DATASETS_8)).mean(axis=0)))
            for task_label, pooled in tests:
                n = len(pooled)
                mean_diff = float(np.mean(pooled))
                std_diff  = float(np.std(pooled, ddof=1))
                # One-sample t-test against 0
                t_stat, p_two = stats.ttest_1samp(pooled, 0.0)
                p_one = (p_two/2.0) if t_stat > 0 else (1.0 - p_two/2.0)
                d = mean_diff / std_diff if std_diff > 0 else float('nan')
                rows.append({
                    'arch': arch_label,
                    'comparison': cmp_label,
                    'layer_a': cmp_a,
                    'layer_b': cmp_b,
                    'group': group_label,
                    'task': task_label,
                    'n': n,
                    'mean_diff': round(mean_diff, 3),
                    'std_diff':  round(std_diff, 3),
                    't_stat':    round(float(t_stat), 3),
                    'p_two_sided': p_two,
                    'p_one_sided': p_one,
                    'cohens_d':   round(d, 3),
                    'effect':     effect_label(d),
                    'per_dataset_diff': None,
                    '_mean_diff': mean_diff, '_std_diff': std_diff, '_t': float(t_stat), '_d': d,
                })
    return rows


def main():
    task_groups = {
        'CORE_CONSTRUCTED': CORE_CONSTRUCTED,
        'INNATE_STABLE':    INNATE_STABLE,
        'SLOPE_Q4':         SLOPE_Q4,
        'CHANGE_POINT':     CHANGE_POINT,
    }
    comparisons = [
        ('embed',   '1a_attn', 'embed_to_1a'),
        ('1a_attn', '1b_ffn',  '1a_to_1b_FFN'),
        ('embed',   '1b_ffn',  'embed_to_1b'),  # primary headline test
    ]

    rows = run_arch(
        arch_label='patchtst',
        sel_path=f"{ROOT}/selectivity_patchtst_per_dataset.csv",
        comparisons=comparisons,
        task_groups=task_groups,
    )

    df = pd.DataFrame(rows)
    out_path = f"{ROOT}/selectivity_patchtst_significance.csv"
    df.drop(columns=['per_dataset_diff', '_mean_diff', '_std_diff', '_t', '_d']).to_csv(out_path, index=False)
    print(f"  → {out_path} ({len(df)} rows)")

    # Pretty-print headline tables
    print("\n" + "="*98)
    print("  PatchTST: paired-test for selectivity gains (n=8 datasets, Solar excluded)")
    print("="*98)

    for cmp_label in ['embed_to_1a', '1a_to_1b_FFN', 'embed_to_1b']:
        print(f"\n  --- {cmp_label} ---")
        print(f"  {'group':18s} {'task':22s} {'mean_diff':>10s} {'std':>7s} {'t':>7s} "
              f"{'p (1-sided)':>12s} {'Cohen d':>9s}  {'effect':<12s}")
        for r in rows:
            if r['comparison'] != cmp_label: continue
            print(f"  {r['group']:18s} {r['task']:22s} "
                  f"{half_up(r['_mean_diff']):>10s} {half_up(r['_std_diff'])[1:]:>7s} "
                  f"{half_up(r['_t']):>7s} {fmt_p(r['p_one_sided']):>12s} "
                  f"{half_up(r['_d']):>9s}  {r['effect']:<12s}")

    # Per-dataset breakdown for headline result
    print("\n" + "="*98)
    print("  HEADLINE RESULT: PatchTST constructed avg, embed → 1b_ffn, per-dataset diffs")
    print("="*98)
    headline = [r for r in rows
                if r['comparison']=='embed_to_1b'
                and r['group']=='CORE_CONSTRUCTED'
                and r['task']!='[POOLED]']
    print(f"  {'task':22s} " + " ".join(f"{ds[:6]:>7s}" for ds in DATASETS_8) + f"   {'mean':>7s}")
    for r in headline:
        if r['per_dataset_diff'] is None: continue
        per_ds = r['per_dataset_diff']
        print(f"  {r['task']:22s} " + " ".join(f"{per_ds[ds]:>+7.2f}" for ds in DATASETS_8)
              + f"   {half_up(r['_mean_diff']):>7s}")

    pooled = [r for r in rows
              if r['comparison']=='embed_to_1b'
              and r['group']=='CORE_CONSTRUCTED'
              and r['task']=='[POOLED]'][0]
    print(f"\n  POOLED (n={pooled['n']}=3 tasks × 8 datasets):")
    print(f"    mean_diff = {half_up(pooled['_mean_diff'])} pp")
    print(f"    std_diff  = {half_up(pooled['_std_diff'])[1:]} pp")
    print(f"    t = {half_up(pooled['_t'])}, p (one-sided) = {fmt_p(pooled['p_one_sided'])}")
    print(f"    Cohen's d = {half_up(pooled['_d'])}  ({pooled['effect']})")
    means = [r for r in rows
             if r['comparison']=='embed_to_1b'
             and r['group']=='CORE_CONSTRUCTED'
             and r['task']=='[DATASET_MEANS]'][0]
    print(f"  8 DATASET MEANS (n={means['n']}; the 24 pairs above are not independent):")
    print(f"    t = {half_up(means['_t'])}, p (one-sided) = {means['p_one_sided']:.2e}")


if __name__ == '__main__':
    main()
