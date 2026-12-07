#!/usr/bin/env python
"""
run_patchtst_probing_3x3.py — 3 Model Seeds × 3 Probe Seeds = 9 Runs

Loads existing checkpoints (trained with model_seed 42/123/456),
runs probing with probe_seed 42/123/456 for each.

All 9 runs use the 30k-step probe protocol. Per-dataset results that an earlier run of this script
saved (patchtst_<dataset>_3x3.json in --output_dir) are reused, except probe seed 42 when
run_patchtst_probing_modelseed.py has probed that dataset (an older 5k-step protocol, not used in
the paper); that seed is re-run.

Output:
  results/3x3_probing_perrun.csv     — all 9 runs per dataset
  results/3x3_probing_summary.csv     — mean ± std (across 9 runs)
  results/3x3_probing_model_var.csv   — variance decomposition (model vs probe)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import json
import random
import time
import warnings
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')

from run_patchtst_probing import (
    Exp_Main, prepare_all_datasets,
    DATASET_CONFIGS, ALL_DATASETS,
    get_setting,
    CLS_TASKS, REG_TASKS, CTRL_TASKS,
    LinearProbe, RegressionProbe,
    PatchTSTExtractor,
)
from run_patchtst_probing_modelseed import make_args_with_seed

MODEL_SEEDS = [42, 123, 456]
PROBE_SEEDS = [42, 123, 456]

PROBE_STEPS = 30000
PROBE_LR = 1e-3
PROBE_BS = 32768
EVAL_EVERY = 500


# =============================================================================
# SEEDED PROBE TRAINING
# =============================================================================

@torch.no_grad()
def _eval_cls(W, b, Xte, yte):
    return (torch.addmm(b.unsqueeze(0), Xte, W.t()).argmax(-1) == yte).float().mean().item() * 100

@torch.no_grad()
def _eval_reg(W, b, Xte, yte):
    pred = (Xte @ W.t()).squeeze(-1) + b
    return 1 - F.mse_loss(pred, yte).item() / (yte.var().item() + 1e-8)


def train_cls_probe(reps, labels, n_classes, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N = reps.shape[0]
    n_train = int(N * 0.8)
    perm = torch.randperm(N, device=reps.device)
    X_tr, y_tr = reps[perm[:n_train]].contiguous(), labels[perm[:n_train]].contiguous()
    X_te, y_te = reps[perm[n_train:]].contiguous(), labels[perm[n_train:]].contiguous()

    probe = LinearProbe(reps.shape[1], n_classes).to(reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)
    best_acc = 0.0
    bs = min(PROBE_BS, n_train)
    for step in range(1, PROBE_STEPS + 1):
        idx = torch.randint(0, n_train, (bs,), device=reps.device)
        loss = F.cross_entropy(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % EVAL_EVERY == 0:
            acc = _eval_cls(probe.linear.weight.data, probe.linear.bias.data, X_te, y_te)
            best_acc = max(best_acc, acc)
    return round(best_acc, 1)


def train_reg_probe(reps, targets, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    valid = ~torch.isnan(targets)
    reps, targets = reps[valid].contiguous(), targets[valid].contiguous()
    N = reps.shape[0]
    if N < 20: return float('nan')
    n_train = int(N * 0.8)
    perm = torch.randperm(N, device=reps.device)
    X_tr, y_tr = reps[perm[:n_train]].contiguous(), targets[perm[:n_train]].contiguous()
    X_te, y_te = reps[perm[n_train:]].contiguous(), targets[perm[n_train:]].contiguous()

    probe = RegressionProbe(reps.shape[1]).to(reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)
    best_r2 = -1e9
    bs = min(PROBE_BS, n_train)
    for step in range(1, PROBE_STEPS + 1):
        idx = torch.randint(0, n_train, (bs,), device=reps.device)
        loss = F.mse_loss(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % EVAL_EVERY == 0:
            r2 = _eval_reg(probe.linear.weight.data, probe.linear.bias.data, X_te, y_te)
            best_r2 = max(best_r2, r2)
    return round(best_r2, 4)


# =============================================================================
# PROBING FOR MULTIPLE PROBE SEEDS
# =============================================================================

def run_probing_multi_probe(ds_name, reps, patches, probe_seeds, device='cuda'):
    """Run probing with multiple probe seeds. Returns dict of results per seed."""
    layers = list(reps.keys())

    # Pre-compute labels (once)
    cls_labels = {}
    for tname, tfn in CLS_TASKS.items():
        labels, n_cls = tfn(patches)
        cls_labels[tname] = (labels.reshape(-1), n_cls)

    reg_targets = {}
    for tname, tfn in REG_TASKS.items():
        targets = tfn(patches)
        reg_targets[tname] = targets.reshape(-1)

    reps_flat = {}
    for layer in layers:
        reps_flat[layer] = reps[layer].reshape(-1, reps[layer].shape[-1])

    seed_results = {}

    for probe_seed in probe_seeds:
        print(f"      probe_seed={probe_seed}")
        cls_r = {}
        reg_r = {}
        ctrl_r = {}

        for tname in CLS_TASKS:
            labels_flat, n_cls = cls_labels[tname]
            for layer in layers:
                acc = train_cls_probe(
                    reps_flat[layer].to(device), labels_flat.to(device),
                    n_cls, seed=probe_seed)
                cls_r[(layer, tname)] = acc

        for tname in REG_TASKS:
            targets = reg_targets[tname]
            for layer in layers:
                r2 = train_reg_probe(
                    reps_flat[layer].to(device), targets.to(device),
                    seed=probe_seed)
                reg_r[(layer, tname)] = r2

        # Control: label seed varies with probe seed
        torch.manual_seed(probe_seed + 1000)
        for tname, tfn in CTRL_TASKS.items():
            labels, n_cls = tfn(patches)
            labels_flat = labels.reshape(-1)
            for layer in layers:
                acc = train_cls_probe(
                    reps_flat[layer].to(device), labels_flat.to(device),
                    n_cls, seed=probe_seed)
                ctrl_r[(layer, tname)] = acc

        seed_results[probe_seed] = (cls_r, reg_r, ctrl_r)

        # Print summary for this probe seed
        e_vol = cls_r.get(('embed', 'volatility_q4'), '-')
        f_vol = cls_r.get(('1b_ffn', 'volatility_q4'), '-')
        print(f"        volatility_q4: embed={e_vol} 1b_ffn={f_vol}")

    return seed_results, layers


# =============================================================================
# CSV OUTPUT
# =============================================================================

def save_perseed_csv(all_results, output_dir):
    """CSV with all 9 runs per dataset."""
    path = os.path.join(output_dir, '3x3_probing_perrun.csv')
    cls_tasks = list(CLS_TASKS.keys())
    reg_tasks = list(REG_TASKS.keys())
    ctrl_tasks = list(CTRL_TASKS.keys())

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model_seed', 'probe_seed', 'layer'] +
                    cls_tasks + reg_tasks + ctrl_tasks)

        for ds, ms_results in all_results.items():
            for model_seed, (probe_results, layers) in ms_results.items():
                for probe_seed, (cls_r, reg_r, ctrl_r) in probe_results.items():
                    for layer in layers:
                        row = [ds, model_seed, probe_seed, layer]
                        for t in cls_tasks:
                            row.append(cls_r.get((layer, t), ''))
                        for t in reg_tasks:
                            row.append(reg_r.get((layer, t), ''))
                        for t in ctrl_tasks:
                            row.append(ctrl_r.get((layer, t), ''))
                        w.writerow(row)
    print(f"  Saved: {path}")


def save_summary_csv(all_results, output_dir):
    """Summary: mean ± std across all 9 runs."""
    path = os.path.join(output_dir, '3x3_probing_summary.csv')

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'layer', 'task', 'task_type',
                     'mean_9', 'std_9', 'n_runs'])

        for ds, ms_results in all_results.items():
            first_ms = list(ms_results.keys())[0]
            layers = ms_results[first_ms][1]

            for layer in layers:
                for tname in CLS_TASKS:
                    vals = []
                    for ms, (probe_results, _) in ms_results.items():
                        for ps, (cls_r, _, _) in probe_results.items():
                            v = cls_r.get((layer, tname))
                            if v is not None and not np.isnan(v):
                                vals.append(v)
                    if vals:
                        w.writerow([ds, layer, tname, 'cls',
                                    round(np.mean(vals), 1),
                                    round(np.std(vals), 1),
                                    len(vals)])

                for tname in REG_TASKS:
                    vals = []
                    for ms, (probe_results, _) in ms_results.items():
                        for ps, (_, reg_r, _) in probe_results.items():
                            v = reg_r.get((layer, tname))
                            if v is not None and not np.isnan(v):
                                vals.append(v)
                    if vals:
                        w.writerow([ds, layer, tname, 'reg',
                                    round(np.mean(vals), 4),
                                    round(np.std(vals), 4),
                                    len(vals)])

                for tname in CTRL_TASKS:
                    vals = []
                    for ms, (probe_results, _) in ms_results.items():
                        for ps, (_, _, ctrl_r) in probe_results.items():
                            v = ctrl_r.get((layer, tname))
                            if v is not None and not np.isnan(v):
                                vals.append(v)
                    if vals:
                        w.writerow([ds, layer, tname, 'ctrl',
                                    round(np.mean(vals), 1),
                                    round(np.std(vals), 1),
                                    len(vals)])
    print(f"  Saved: {path}")


def save_variance_decomposition_csv(all_results, output_dir):
    """Decompose total variance into model variance vs probe variance."""
    path = os.path.join(output_dir, '3x3_probing_variance_decomp.csv')

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'layer', 'task', 'task_type',
                     'total_std', 'model_std', 'probe_std',
                     'model_var_pct', 'probe_var_pct'])

        for ds, ms_results in all_results.items():
            first_ms = list(ms_results.keys())[0]
            layers = ms_results[first_ms][1]

            all_tasks = ([(t, 'cls', 0) for t in CLS_TASKS] +
                         [(t, 'reg', 1) for t in REG_TASKS])

            for tname, ttype, ridx in all_tasks:
                for layer in layers:
                    # Collect per-model, per-probe values
                    # model_means[ms] = mean over probe seeds
                    # probe_vars[ms] = var over probe seeds
                    model_means = []
                    probe_stds = []
                    all_vals = []

                    for ms in MODEL_SEEDS:
                        if ms not in ms_results:
                            continue
                        probe_results, _ = ms_results[ms]
                        vals_this_model = []
                        for ps in PROBE_SEEDS:
                            if ps not in probe_results:
                                continue
                            result_tuple = probe_results[ps]
                            r = result_tuple[ridx]  # cls_r or reg_r
                            v = r.get((layer, tname))
                            if v is not None and not np.isnan(v):
                                vals_this_model.append(v)
                                all_vals.append(v)
                        if vals_this_model:
                            model_means.append(np.mean(vals_this_model))
                            probe_stds.append(np.std(vals_this_model))

                    if len(all_vals) < 4:
                        continue

                    total_var = np.var(all_vals)
                    model_var = np.var(model_means) if len(model_means) > 1 else 0
                    probe_var = np.mean([s**2 for s in probe_stds]) if probe_stds else 0

                    total_std = np.sqrt(total_var)
                    model_std = np.sqrt(model_var)
                    probe_std_avg = np.sqrt(probe_var)

                    if total_var > 1e-10:
                        model_pct = model_var / total_var * 100
                        probe_pct = probe_var / total_var * 100
                    else:
                        model_pct = 0
                        probe_pct = 0

                    w.writerow([ds, layer, tname, ttype,
                                round(total_std, 2),
                                round(model_std, 2),
                                round(probe_std_avg, 2),
                                round(model_pct, 1),
                                round(probe_pct, 1)])
    print(f"  Saved: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='PatchTST 3×3 probing: 3 model seeds × 3 probe seeds')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS)
    parser.add_argument('--data_src',
                        default=os.environ.get('TS_DATA_SRC', './dataset/forecasting'))
    parser.add_argument('--data_root', default='./dataset/')
    parser.add_argument('--output_dir', default='./results')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--max_seq', type=int, default=5000)
    parser.add_argument('--existing_dir', default='./results',
                        help='Directory with existing modelseed JSON results')
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    prepare_all_datasets(args.data_src, args.data_root, args.datasets)

    # all_results[ds][model_seed] = (probe_results_dict, layers)
    # probe_results_dict[probe_seed] = (cls_r, reg_r, ctrl_r)
    all_results = OrderedDict()

    for ds in args.datasets:
        if ds not in DATASET_CONFIGS:
            continue

        cfg = DATASET_CONFIGS[ds]
        print(f"\n{'#' * 60}")
        print(f"  {ds}  (d_model={cfg['d_model']}, enc_in={cfg['enc_in']})")
        print(f"{'#' * 60}")

        ms_results = OrderedDict()

        # Load existing 3x3 results to reuse probe seeds 123 and 456 (30k-step protocol).
        # Probe seed 42 is re-run when the modelseed JSON exists, since that seed may come from
        # the older 5k-step protocol (final accuracy).
        existing_3x3_json = os.path.join(args.output_dir, f'patchtst_{ds}_3x3.json')
        modelseed_json = os.path.join(args.existing_dir,
                                      f'patchtst_{ds}_probing_modelseed.json')
        existing_data = None
        probe42_is_old = os.path.exists(modelseed_json)
        if os.path.exists(existing_3x3_json):
            with open(existing_3x3_json) as f:
                existing_data = json.load(f)
            print(f"  Loaded existing 3x3 results: {existing_3x3_json}")
            if probe42_is_old:
                print(f"  probe_seed=42 may come from the older 5k-step protocol; re-running it")

        for model_seed in MODEL_SEEDS:
            print(f"\n  --- model_seed={model_seed} ---")

            model_args = make_args_with_seed(ds, args.data_root, model_seed, args.gpu)
            setting = get_setting(model_args, itr=0)
            ckpt_path = os.path.join(model_args.checkpoints, setting, 'checkpoint.pth')

            if not os.path.exists(ckpt_path):
                print(f"  Checkpoint not found: {ckpt_path}, skipping")
                continue

            # Determine which probe seeds need to be run
            probe_results = {}
            missing_seeds = list(PROBE_SEEDS)

            # Reuse probe seeds from the existing 3x3 JSON (30k-step protocol)
            if existing_data and f'model_{model_seed}' in existing_data:
                ms_data = existing_data[f'model_{model_seed}']
                # Probe seeds 123 and 456 always come from this script; probe seed 42 only
                # when there is no modelseed JSON
                reusable_seeds = [123, 456] if probe42_is_old else [42, 123, 456]
                for ps in reusable_seeds:
                    key = f'probe_{ps}'
                    if key in ms_data:
                        ps_data = ms_data[key]
                        cls_r = {tuple(k.split('|')): v
                                 for k, v in ps_data['classification'].items()}
                        reg_r = {tuple(k.split('|')): v
                                 for k, v in ps_data['regression'].items()}
                        ctrl_r = {tuple(k.split('|')): v
                                  for k, v in ps_data['controls'].items()}
                        probe_results[ps] = (cls_r, reg_r, ctrl_r)
                        if ps in missing_seeds:
                            missing_seeds.remove(ps)
                if probe_results:
                    print(f"    Reusing existing probe_seeds: {sorted(probe_results.keys())}")

            # Skip extraction if nothing to run
            if not missing_seeds:
                print(f"    Nothing to run, using cached results")
                # Layers come from any existing probe result's keys
                any_r = next(iter(probe_results.values()))[0]
                layers = sorted({l for (l, t) in any_r.keys()},
                                key=lambda x: (x != 'embed', x))
                ms_results[model_seed] = (probe_results, layers)
                continue

            exp = Exp_Main(model_args)
            exp.model.load_state_dict(
                torch.load(ckpt_path, map_location=exp.device))

            # Extract representations (once per model seed)
            print(f"    Extracting representations...")
            exp.model.eval()
            test_data, test_loader = exp._get_data('test')
            extractor = PatchTSTExtractor(exp.model)
            extractor.register_hooks()
            reps, patches = extractor.extract(
                test_loader, exp.device, max_seq=args.max_seq)
            layers = list(reps.keys())

            # Run missing probe seeds
            if missing_seeds:
                print(f"    Running probe seeds: {missing_seeds}")
                t0 = time.time()
                new_results, _ = run_probing_multi_probe(
                    ds, reps, patches, missing_seeds, exp.device)
                elapsed = time.time() - t0
                print(f"    Probing done in {elapsed / 60:.1f} min")
                probe_results.update(new_results)

            ms_results[model_seed] = (probe_results, layers)

            del reps, patches
            torch.cuda.empty_cache()

        all_results[ds] = ms_results

        # Print per-dataset summary
        print(f"\n  {ds} — 3×3 Summary (key tasks):")
        for tname in ['volatility_q4', 'spectral_entropy_q4']:
            vals = []
            for ms, (pr, _) in ms_results.items():
                for ps, (cls_r, _, _) in pr.items():
                    v = cls_r.get(('1b_ffn', tname))
                    if v is not None:
                        vals.append(v)
            if vals:
                print(f"    {tname:25s} 1b_ffn: {np.mean(vals):.1f} ± {np.std(vals):.1f} (n={len(vals)})")

        # Save per-dataset JSON
        inter_path = os.path.join(args.output_dir, f'patchtst_{ds}_3x3.json')
        os.makedirs(args.output_dir, exist_ok=True)
        inter_data = {'dataset': ds, 'model_seeds': MODEL_SEEDS, 'probe_seeds': PROBE_SEEDS}
        for ms, (pr, lyrs) in ms_results.items():
            inter_data[f'model_{ms}'] = {}
            for ps, (cls_r, reg_r, ctrl_r) in pr.items():
                inter_data[f'model_{ms}'][f'probe_{ps}'] = {
                    'classification': {f'{l}|{t}': v for (l, t), v in cls_r.items()},
                    'regression': {f'{l}|{t}': v for (l, t), v in reg_r.items()},
                    'controls': {f'{l}|{t}': v for (l, t), v in ctrl_r.items()},
                }
        with open(inter_path, 'w') as f:
            json.dump(inter_data, f, indent=2)
        print(f"  Saved: {inter_path}")

    # Final CSVs
    if all_results:
        print(f"\n{'=' * 60}")
        print(f"  Saving final CSV results")
        print(f"{'=' * 60}")
        os.makedirs(args.output_dir, exist_ok=True)
        save_perseed_csv(all_results, args.output_dir)
        save_summary_csv(all_results, args.output_dir)
        save_variance_decomposition_csv(all_results, args.output_dir)

    print(f"\n  Done. Results in {args.output_dir}/")


if __name__ == '__main__':
    main()
