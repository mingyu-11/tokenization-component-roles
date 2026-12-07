#!/usr/bin/env python
"""
run_patchtst_probing_modelseed.py — PatchTST Model-Seed Reproducibility

Trains PatchTST with 3 different random seeds → 3 checkpoints per dataset.
Runs probing on each checkpoint (probe seed fixed at 42).
Reports mean ± std across model seeds.

Flow:
  For each dataset:
    For each model seed (42, 123, 456):
      1. Train PatchTST (if checkpoint doesn't exist)
      2. Extract representations (one-time per seed)
      3. Run probing (probe seed fixed)
    Aggregate results across 3 model seeds

Output:
  results/modelseed_probing_perseed.csv    — per-seed raw results
  results/modelseed_probing_summary.csv    — mean ± std
  results/modelseed_probing_ffn_delta.csv  — FFN delta mean ± std

Usage:
  python run_patchtst_probing_modelseed.py --datasets ETTm1 --gpu 0
  python run_patchtst_probing_modelseed.py --datasets ETTm1 ETTm2 ETTh1 ETTh2 Weather Electricity Traffic Exchange Solar
  python run_patchtst_probing_modelseed.py --probe_only --datasets ETTm1  # skip training
"""

import sys
import os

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
import torch.nn as nn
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

MODEL_SEEDS = [42, 123, 456]
PROBE_SEED = 42  # fixed probe seed


# =============================================================================
# ARGS HELPER (with variable random_seed and model_id)
# =============================================================================

def make_args_with_seed(dataset_name, data_root, model_seed, gpu=0):
    """Create argparse.Namespace with specific model seed."""
    cfg = DATASET_CONFIGS[dataset_name]
    return argparse.Namespace(
        random_seed=model_seed,
        is_training=1,
        model_id=f'{dataset_name}_s{model_seed}_336_96',
        model='PatchTST',
        data=cfg['data'],
        root_path=data_root,
        data_path=cfg['data_path'],
        features='M',
        target='OT',
        freq=cfg['freq'],
        checkpoints='./checkpoints/',
        seq_len=336, label_len=48, pred_len=96,
        fc_dropout=cfg['fc_dropout'],
        head_dropout=cfg['head_dropout'],
        patch_len=16, stride=8,
        padding_patch='end',
        revin=1, affine=0, subtract_last=0,
        decomposition=0, kernel_size=25, individual=0,
        embed_type=0,
        enc_in=cfg['enc_in'], dec_in=cfg['enc_in'], c_out=cfg['enc_in'],
        d_model=cfg['d_model'], n_heads=cfg['n_heads'],
        e_layers=cfg['e_layers'], d_layers=1, d_ff=cfg['d_ff'],
        moving_avg=25, factor=1, distil=True,
        dropout=cfg['dropout'],
        embed='timeF', activation='gelu',
        output_attention=False, do_predict=False,
        num_workers=4, itr=1,
        train_epochs=100,
        batch_size=cfg['batch_size'],
        patience=cfg['patience'],
        learning_rate=cfg['learning_rate'],
        des='Exp', loss='mse',
        lradj=cfg['lradj'], pct_start=cfg['pct_start'],
        use_amp=False,
        use_gpu=torch.cuda.is_available(),
        gpu=gpu, use_multi_gpu=False, devices='0,1,2,3',
        test_flop=False,
    )


# =============================================================================
# SEEDED PROBE TRAINING (probe seed fixed)
# =============================================================================

def train_cls_probe(reps, labels, n_classes, n_epochs=5000, lr=1e-3, seed=PROBE_SEED):
    """Train linear classification probe with fixed seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = reps.shape[0]
    n_train = int(N * 0.8)
    perm = torch.randperm(N, device=reps.device)
    X_tr, y_tr = reps[perm[:n_train]].detach(), labels[perm[:n_train]].detach()
    X_te, y_te = reps[perm[n_train:]].detach(), labels[perm[n_train:]].detach()

    probe = LinearProbe(reps.shape[1], n_classes).to(reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)

    for ep in range(n_epochs):
        idx = torch.randint(0, n_train, (min(256, n_train),), device=reps.device)
        loss = F.cross_entropy(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        acc = (probe(X_te).argmax(-1) == y_te).float().mean().item() * 100
    return round(acc, 1)


def train_reg_probe(reps, targets, n_epochs=5000, lr=1e-3, seed=PROBE_SEED):
    """Train linear regression probe with fixed seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    valid = ~torch.isnan(targets)
    reps, targets = reps[valid], targets[valid]
    N = reps.shape[0]
    if N < 20:
        return float('nan')

    n_train = int(N * 0.8)
    perm = torch.randperm(N, device=reps.device)
    X_tr, y_tr = reps[perm[:n_train]].detach(), targets[perm[:n_train]].detach()
    X_te, y_te = reps[perm[n_train:]].detach(), targets[perm[n_train:]].detach()

    probe = RegressionProbe(reps.shape[1]).to(reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)

    for ep in range(n_epochs):
        idx = torch.randint(0, n_train, (min(256, n_train),), device=reps.device)
        loss = F.mse_loss(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        pred = probe(X_te)
        r2 = 1 - F.mse_loss(pred, y_te).item() / (y_te.var().item() + 1e-8)
    return round(r2, 4)


# =============================================================================
# PROBING PIPELINE (single model seed)
# =============================================================================

def run_probing_single(dataset_name, reps, patches, device='cuda'):
    """Run all probing tasks for one model checkpoint. Returns cls, reg, ctrl dicts."""
    layers = list(reps.keys())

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

    results_cls = {}
    results_reg = {}
    results_ctrl = {}

    # Classification
    for tname in CLS_TASKS:
        labels_flat, n_cls = cls_labels[tname]
        for layer in layers:
            acc = train_cls_probe(
                reps_flat[layer].to(device),
                labels_flat.to(device),
                n_cls)
            results_cls[(layer, tname)] = acc

        e = results_cls.get((layers[0], tname), '-')
        l = results_cls.get((layers[-1], tname), '-')
        print(f"    {tname:25s}  embed={e:>5}  {layers[-1]}={l:>5}")

    # Regression
    for tname in REG_TASKS:
        targets = reg_targets[tname]
        for layer in layers:
            r2 = train_reg_probe(
                reps_flat[layer].to(device),
                targets.to(device))
            results_reg[(layer, tname)] = r2

        e = results_reg.get((layers[0], tname), '-')
        l = results_reg.get((layers[-1], tname), '-')
        print(f"    {tname:25s}  embed={e:>8}  {layers[-1]}={l:>8}")

    # Control
    torch.manual_seed(PROBE_SEED + 1000)
    for tname, tfn in CTRL_TASKS.items():
        labels, n_cls = tfn(patches)
        labels_flat = labels.reshape(-1)
        for layer in layers:
            acc = train_cls_probe(
                reps_flat[layer].to(device),
                labels_flat.to(device),
                n_cls)
            results_ctrl[(layer, tname)] = acc
        e = results_ctrl.get((layers[0], tname), '-')
        print(f"    {tname:25s}  embed={e:>5} (expect ~25%)")

    return results_cls, results_reg, results_ctrl, layers


# =============================================================================
# CSV OUTPUT
# =============================================================================

def save_perseed_csv(all_ds_results, output_dir):
    """CSV 1: per model-seed raw results."""
    path = os.path.join(output_dir, 'modelseed_probing_perseed.csv')
    cls_tasks = list(CLS_TASKS.keys())
    reg_tasks = list(REG_TASKS.keys())
    ctrl_tasks = list(CTRL_TASKS.keys())

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'layer', 'model_seed'] +
                    cls_tasks + reg_tasks + ctrl_tasks)

        for ds, seed_results in all_ds_results.items():
            for model_seed, (cls_r, reg_r, ctrl_r, layers) in seed_results.items():
                for layer in layers:
                    row = [ds, 'PatchTST', layer, model_seed]
                    for t in cls_tasks:
                        row.append(cls_r.get((layer, t), ''))
                    for t in reg_tasks:
                        row.append(reg_r.get((layer, t), ''))
                    for t in ctrl_tasks:
                        row.append(ctrl_r.get((layer, t), ''))
                    w.writerow(row)
    print(f"  Saved: {path}")


def save_summary_csv(all_ds_results, output_dir):
    """CSV 2: mean ± std across model seeds."""
    path = os.path.join(output_dir, 'modelseed_probing_summary.csv')

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'layer', 'task', 'task_type', 'mean', 'std'])

        for ds, seed_results in all_ds_results.items():
            # Get layers from first seed
            first_seed = list(seed_results.keys())[0]
            layers = seed_results[first_seed][3]

            for layer in layers:
                for tname in CLS_TASKS:
                    vals = [seed_results[s][0].get((layer, tname), float('nan'))
                            for s in MODEL_SEEDS if s in seed_results]
                    valid = [v for v in vals if not np.isnan(v)]
                    if valid:
                        w.writerow([ds, layer, tname, 'cls',
                                    round(np.mean(valid), 1),
                                    round(np.std(valid), 1)])

                for tname in REG_TASKS:
                    vals = [seed_results[s][1].get((layer, tname), float('nan'))
                            for s in MODEL_SEEDS if s in seed_results]
                    valid = [v for v in vals if not np.isnan(v)]
                    if valid:
                        w.writerow([ds, layer, tname, 'reg',
                                    round(np.mean(valid), 4),
                                    round(np.std(valid), 4)])

                for tname in CTRL_TASKS:
                    vals = [seed_results[s][2].get((layer, tname), float('nan'))
                            for s in MODEL_SEEDS if s in seed_results]
                    valid = [v for v in vals if not np.isnan(v)]
                    if valid:
                        w.writerow([ds, layer, tname, 'ctrl',
                                    round(np.mean(valid), 1),
                                    round(np.std(valid), 1)])
    print(f"  Saved: {path}")


def save_ffn_delta_csv(all_ds_results, output_dir):
    """CSV 3: FFN delta mean ± std across model seeds."""
    path = os.path.join(output_dir, 'modelseed_probing_ffn_delta.csv')
    delta_tasks = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4',
                   'adjacent_similarity', 'relative_magnitude', 'trend_consistency']

    header = ['dataset']
    for t in delta_tasks:
        header += [f'{t}_attn_delta_mean', f'{t}_attn_delta_std',
                   f'{t}_ffn_delta_mean', f'{t}_ffn_delta_std']

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)

        for ds, seed_results in all_ds_results.items():
            row = [ds]
            for t in delta_tasks:
                attn_deltas = []
                ffn_deltas = []
                for s in MODEL_SEEDS:
                    if s not in seed_results:
                        continue
                    cls_r = seed_results[s][0]
                    embed_v = cls_r.get(('embed', t), 0) or 0
                    attn_v = cls_r.get(('1a_attn', t), embed_v) or embed_v
                    ffn_v = cls_r.get(('1b_ffn', t), attn_v) or attn_v
                    attn_deltas.append(float(attn_v) - float(embed_v))
                    ffn_deltas.append(float(ffn_v) - float(attn_v))

                if attn_deltas:
                    row += [
                        round(np.mean(attn_deltas), 1),
                        round(np.std(attn_deltas), 1),
                        round(np.mean(ffn_deltas), 1),
                        round(np.std(ffn_deltas), 1),
                    ]
                else:
                    row += ['', '', '', '']
            w.writerow(row)
    print(f"  Saved: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='PatchTST model-seed reproducibility: train 3 seeds + probe')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS,
                        help='Datasets to process')
    parser.add_argument('--data_src',
                        default=os.environ.get('TS_DATA_SRC', './dataset/forecasting'),
                        help='Source directory with long-format CSVs')
    parser.add_argument('--data_root', default='./dataset/',
                        help='Working directory for wide-format CSVs')
    parser.add_argument('--output_dir', default='./results',
                        help='Output directory for probing CSVs')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id')
    parser.add_argument('--probe_only', action='store_true',
                        help='Skip training, only probe with existing checkpoints')
    parser.add_argument('--max_seq', type=int, default=5000,
                        help='Max sequences for representation extraction')
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    # --- Step 1: Prepare data ---
    print("\n" + "=" * 60)
    print("  Step 1: Data Preparation")
    print("=" * 60)
    prepare_all_datasets(args.data_src, args.data_root, args.datasets)

    # --- Step 2: Per-dataset, per-model-seed ---
    all_ds_results = OrderedDict()  # ds -> {seed -> (cls, reg, ctrl, layers)}

    for ds in args.datasets:
        if ds not in DATASET_CONFIGS:
            print(f"\n  Skipping unknown dataset: {ds}")
            continue

        cfg = DATASET_CONFIGS[ds]
        data_path = os.path.join(args.data_root, cfg['data_path'])
        if not os.path.exists(data_path):
            print(f"\n  Skipping {ds}: {data_path} not found")
            continue

        print(f"\n{'#' * 60}")
        print(f"  {ds}  (d_model={cfg['d_model']}, layers={cfg['e_layers']})")
        print(f"{'#' * 60}")

        seed_results = OrderedDict()

        for model_seed in MODEL_SEEDS:
            print(f"\n  --- {ds} model_seed={model_seed} ---")

            # Build args with this seed
            model_args = make_args_with_seed(ds, args.data_root, model_seed, args.gpu)
            setting = get_setting(model_args, itr=0)
            ckpt_path = os.path.join(model_args.checkpoints, setting, 'checkpoint.pth')

            # Set all random seeds for training reproducibility
            random.seed(model_seed)
            np.random.seed(model_seed)
            torch.manual_seed(model_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(model_seed)

            exp = Exp_Main(model_args)

            # --- Train or load ---
            if os.path.exists(ckpt_path):
                print(f"  Loading existing checkpoint: {ckpt_path}")
                exp.model.load_state_dict(
                    torch.load(ckpt_path, map_location=exp.device))
            elif not args.probe_only:
                print(f"  Training {ds} with seed={model_seed}...")
                t0 = time.time()
                exp.train(setting)
                elapsed = time.time() - t0
                print(f"  Training done in {elapsed / 60:.1f} min")
            else:
                print(f"  Checkpoint not found and --probe_only: {ckpt_path}")
                continue

            # --- Test MSE ---
            print(f"  Testing...")
            exp.test(setting)

            # --- Extract representations ---
            print(f"  Extracting representations...")
            model = exp.model
            model.eval()
            test_data, test_loader = exp._get_data('test')

            extractor = PatchTSTExtractor(model)
            extractor.register_hooks()
            reps, patches = extractor.extract(
                test_loader, exp.device, max_seq=args.max_seq)

            # --- Run probing ---
            print(f"  Probing (probe_seed={PROBE_SEED})...")
            t0 = time.time()
            cls_r, reg_r, ctrl_r, layers = run_probing_single(
                ds, reps, patches, exp.device)
            elapsed = time.time() - t0
            print(f"  Probing done in {elapsed / 60:.1f} min")

            seed_results[model_seed] = (cls_r, reg_r, ctrl_r, layers)

            # Cleanup
            del reps, patches, model
            torch.cuda.empty_cache()

        all_ds_results[ds] = seed_results

        # --- Print per-dataset summary ---
        if len(seed_results) == len(MODEL_SEEDS):
            print(f"\n{'=' * 60}")
            print(f"  {ds} Results (mean +/- std over {len(MODEL_SEEDS)} model seeds)")
            print(f"{'=' * 60}")
            layers = list(seed_results.values())[0][3]
            for tname in ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']:
                print(f"\n  {tname}:")
                for layer in layers:
                    vals = [seed_results[s][0].get((layer, tname), float('nan'))
                            for s in MODEL_SEEDS]
                    valid = [v for v in vals if not np.isnan(v)]
                    if valid:
                        print(f"    {layer:12s}  {np.mean(valid):6.1f} +/- {np.std(valid):4.1f}")

        # Save per-dataset JSON
        inter_path = os.path.join(args.output_dir,
                                  f'patchtst_{ds}_probing_modelseed.json')
        os.makedirs(args.output_dir, exist_ok=True)
        inter_data = {
            'dataset': ds,
            'model_seeds': MODEL_SEEDS,
            'probe_seed': PROBE_SEED,
        }
        for s in MODEL_SEEDS:
            if s not in seed_results:
                continue
            cls_r, reg_r, ctrl_r, layers_s = seed_results[s]
            inter_data[f'seed_{s}'] = {
                'layers': layers_s,
                'classification': {f'{l}|{t}': v for (l, t), v in cls_r.items()},
                'regression': {f'{l}|{t}': v for (l, t), v in reg_r.items()},
                'controls': {f'{l}|{t}': v for (l, t), v in ctrl_r.items()},
            }
        with open(inter_path, 'w') as f:
            json.dump(inter_data, f, indent=2)
        print(f"  Saved: {inter_path}")

    # --- Step 3: Final CSVs ---
    if all_ds_results:
        print(f"\n{'=' * 60}")
        print(f"  Saving final CSV results")
        print(f"{'=' * 60}")
        os.makedirs(args.output_dir, exist_ok=True)
        save_perseed_csv(all_ds_results, args.output_dir)
        save_summary_csv(all_ds_results, args.output_dir)
        save_ffn_delta_csv(all_ds_results, args.output_dir)

    print(f"\n  Done. Results in {args.output_dir}/")


if __name__ == '__main__':
    main()
