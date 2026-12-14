#!/usr/bin/env python
"""
PatchTST probing: 3 model seeds × 3 probe seeds = 9 runs per dataset, the runs reported in the paper.

Reads the checkpoints of train_multi_seed.py. The runs of each dataset are saved in
<output_dir>/patchtst_<dataset>_3x3.json and reused by the next call; delete that file to run them again.

Output (default folder ./results):
  patchtst_3x3_probing_perrun.csv           one row per run and probing point
  patchtst_3x3_probing_summary_9run.csv     mean and std over the 9 runs
  patchtst_3x3_probing_variance_decomp.csv  variance between model seeds and between probe seeds
The per-run and summary files have the names and columns of those in results/01_patchtst_main of this repository.
The CSVs are rebuilt from all JSON files in the output folder, so the datasets can be split over several calls.

Usage:
  python run_patchtst_probing_3x3.py --datasets ETTm1 ETTh1 --gpu 0
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from probing_common import (
    ALL_DATASETS, CLS_TASKS, CTRL_TASKS, DATASET_CONFIGS, REG_TASKS,
    Exp_Main, PatchTSTExtractor, get_setting, make_args, prepare_all_datasets,
)

MODEL_SEEDS = [42, 123, 456]
PROBE_SEEDS = [42, 123, 456]

PROBE_STEPS = 30000
PROBE_LR = 1e-3
PROBE_BS = 32768
EVAL_EVERY = 500


# =============================================================================
# PROBES
# =============================================================================

class LinearProbe(nn.Module):
    def __init__(self, d_in, n_classes):
        super().__init__()
        self.linear = nn.Linear(d_in, n_classes)

    def forward(self, x):
        return self.linear(x)


class RegressionProbe(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.linear = nn.Linear(d_in, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


@torch.no_grad()
def _eval_cls(W, b, Xte, yte):
    return (torch.addmm(b.unsqueeze(0), Xte, W.t()).argmax(-1) == yte).float().mean().item() * 100


@torch.no_grad()
def _eval_reg(W, b, Xte, yte):
    pred = (Xte @ W.t()).squeeze(-1) + b
    return 1 - F.mse_loss(pred, yte).item() / (yte.var().item() + 1e-8)


def train_cls_probe(reps, labels, n_classes, seed):
    """Train a linear probe on a random 80% of the tokens. Returns the best accuracy (%) on the other 20% over
    the training trajectory."""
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
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0:
            acc = _eval_cls(probe.linear.weight.data, probe.linear.bias.data, X_te, y_te)
            best_acc = max(best_acc, acc)
    return round(best_acc, 1)


def train_reg_probe(reps, targets, seed):
    """Same protocol for a regression target (NaN targets are left out). Returns the best R^2."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    valid = ~torch.isnan(targets)
    reps, targets = reps[valid].contiguous(), targets[valid].contiguous()
    N = reps.shape[0]
    if N < 20:
        return float('nan')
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
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0:
            r2 = _eval_reg(probe.linear.weight.data, probe.linear.bias.data, X_te, y_te)
            best_r2 = max(best_r2, r2)
    return round(best_r2, 4)


def run_probes(reps, patches, probe_seeds, device):
    """All tasks at every layer for each probe seed. Returns {probe_seed: (cls, reg, ctrl)}, three dicts with
    keys (layer, task)."""
    cls_labels = {}
    for task, fn in CLS_TASKS.items():
        labels, n_classes = fn(patches)
        cls_labels[task] = (labels.reshape(-1), n_classes)
    reg_targets = {task: fn(patches).reshape(-1) for task, fn in REG_TASKS.items()}
    reps = {layer: r.reshape(-1, r.shape[-1]) for layer, r in reps.items()}

    runs = {}
    for seed in probe_seeds:
        print(f"      probe_seed={seed}")
        cls, reg, ctrl = {}, {}, {}
        for task, (labels, n_classes) in cls_labels.items():
            for layer in reps:
                cls[(layer, task)] = train_cls_probe(reps[layer].to(device), labels.to(device), n_classes, seed)
        for task, targets in reg_targets.items():
            for layer in reps:
                reg[(layer, task)] = train_reg_probe(reps[layer].to(device), targets.to(device), seed)
        torch.manual_seed(seed + 1000)                  # the random labels differ between probe seeds
        for task, fn in CTRL_TASKS.items():
            labels, n_classes = fn(patches)
            labels = labels.reshape(-1)
            for layer in reps:
                ctrl[(layer, task)] = train_cls_probe(reps[layer].to(device), labels.to(device), n_classes, seed)
        runs[seed] = (cls, reg, ctrl)
        e, f = (cls[(layer, 'volatility_q4')] for layer in ('embed', '1b_ffn'))
        print(f"        volatility_q4: embed={e} 1b_ffn={f}")
    return runs


# =============================================================================
# SAVED RUNS (patchtst_<dataset>_3x3.json)
# =============================================================================

PARTS = ('classification', 'regression', 'controls')


def json_path(output_dir, dataset):
    return os.path.join(output_dir, f'patchtst_{dataset}_3x3.json')


def load_runs(path):
    """{model_seed: {probe_seed: (cls, reg, ctrl)}} from the JSON of an earlier call; empty if there is none."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        saved = json.load(f)
    runs = {}
    for ms in MODEL_SEEDS:
        for ps in PROBE_SEEDS:
            run = saved.get(f'model_{ms}', {}).get(f'probe_{ps}')
            if run:
                runs.setdefault(ms, {})[ps] = tuple(
                    {tuple(key.split('|')): v for key, v in run[part].items()} for part in PARTS)
    return runs


def save_runs(path, dataset, runs):
    out = {'dataset': dataset, 'model_seeds': MODEL_SEEDS, 'probe_seeds': PROBE_SEEDS}
    for ms, by_probe_seed in runs.items():
        out[f'model_{ms}'] = {
            f'probe_{ps}': {part: {f'{layer}|{task}': v for (layer, task), v in values.items()}
                            for part, values in zip(PARTS, run)}
            for ps, run in by_probe_seed.items()}
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"  Saved: {path}")


# =============================================================================
# CSV OUTPUT
# =============================================================================

def layers_of(runs):
    """The probing points of a dataset: embed, 1a_attn, 1b_ffn, 2a_attn, ..."""
    cls = next(iter(next(iter(runs.values())).values()))[0]
    return sorted({layer for layer, _ in cls}, key=lambda x: (x != 'embed', x))


def save_perrun_csv(all_runs, output_dir):
    """One row per run and probing point."""
    path = os.path.join(output_dir, 'patchtst_3x3_probing_perrun.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['dataset', 'model_seed', 'probe_seed', 'layer', *CLS_TASKS, *REG_TASKS, *CTRL_TASKS])
        for ds, runs in all_runs.items():
            for ms, by_probe_seed in runs.items():
                for ps, (cls, reg, ctrl) in by_probe_seed.items():
                    for layer in layers_of(runs):
                        w.writerow([ds, ms, ps, layer] + [cls.get((layer, t), '') for t in CLS_TASKS]
                                   + [reg.get((layer, t), '') for t in REG_TASKS]
                                   + [ctrl.get((layer, t), '') for t in CTRL_TASKS])
    print(f"  Saved: {path}")


def values_of(runs, part, layer, task):
    """The values of one (layer, task) for every run, as a list per model seed. part: 0 cls, 1 reg, 2 ctrl."""
    out = []
    for by_probe_seed in runs.values():
        values = [run[part].get((layer, task)) for run in by_probe_seed.values()]
        out.append([v for v in values if v is not None and not np.isnan(v)])
    return out


def save_summary_csv(all_runs, output_dir):
    """Mean and population std over the runs."""
    path = os.path.join(output_dir, 'patchtst_3x3_probing_summary_9run.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['dataset', 'layer', 'task', 'task_type', 'mean_9', 'std_9', 'n_runs'])
        for ds, runs in all_runs.items():
            for layer in layers_of(runs):
                for part, kind, tasks, digits in ((0, 'cls', CLS_TASKS, 1), (1, 'reg', REG_TASKS, 4),
                                                  (2, 'ctrl', CTRL_TASKS, 1)):
                    for task in tasks:
                        vals = sum(values_of(runs, part, layer, task), [])
                        if vals:
                            w.writerow([ds, layer, task, kind, round(np.mean(vals), digits),
                                        round(np.std(vals), digits), len(vals)])
    print(f"  Saved: {path}")


def save_variance_decomposition_csv(all_runs, output_dir):
    """Total variance, split into the variance between model seeds and the variance between probe seeds."""
    path = os.path.join(output_dir, 'patchtst_3x3_probing_variance_decomp.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['dataset', 'layer', 'task', 'task_type', 'total_std', 'model_std', 'probe_std',
                    'model_var_pct', 'probe_var_pct'])
        for ds, runs in all_runs.items():
            for part, kind, tasks in ((0, 'cls', CLS_TASKS), (1, 'reg', REG_TASKS)):
                for task in tasks:
                    for layer in layers_of(runs):
                        groups = [g for g in values_of(runs, part, layer, task) if g]
                        vals = sum(groups, [])
                        if len(vals) < 4:
                            continue
                        total_var = np.var(vals)
                        model_var = np.var([np.mean(g) for g in groups]) if len(groups) > 1 else 0
                        probe_var = np.mean([np.std(g) ** 2 for g in groups])
                        stds = [round(np.sqrt(v), 2) for v in (total_var, model_var, probe_var)]
                        shares = [round(v / total_var * 100, 1) if total_var > 1e-10 else 0
                                  for v in (model_var, probe_var)]
                        w.writerow([ds, layer, task, kind] + stds + shares)
    print(f"  Saved: {path}")


# =============================================================================
# MAIN
# =============================================================================

def probe_checkpoint(args, ckpt_path, probe_seeds, max_seq):
    """Load one checkpoint, collect its representations on the test windows and run the probes."""
    exp = Exp_Main(args)
    exp.model.load_state_dict(torch.load(ckpt_path, map_location=exp.device))
    exp.model.eval()
    print("    Extracting representations...")
    _, test_loader = exp._get_data('test')
    extractor = PatchTSTExtractor(exp.model)
    extractor.register_hooks()
    reps, patches = extractor.extract(test_loader, exp.device, max_seq=max_seq)

    print(f"    Running probe seeds: {probe_seeds}")
    t0 = time.time()
    runs = run_probes(reps, patches, probe_seeds, exp.device)
    print(f"    Probing done in {(time.time() - t0) / 60:.1f} min")
    torch.cuda.empty_cache()
    return runs


def main():
    parser = argparse.ArgumentParser(description='PatchTST probing: 3 model seeds × 3 probe seeds')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS, choices=ALL_DATASETS)
    parser.add_argument('--data_src', default=os.environ.get('TS_DATA_SRC', './dataset/forecasting'),
                        help='Folder with the long-format CSVs')
    parser.add_argument('--data_root', default='./dataset/', help='Folder for the wide-format CSVs')
    parser.add_argument('--output_dir', default='./results')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--max_seq', type=int, default=5000, help='Number of test sequences (window × variate)')
    args = parser.parse_args()

    prepare_all_datasets(args.data_src, args.data_root, args.datasets)
    os.makedirs(args.output_dir, exist_ok=True)

    for ds in args.datasets:
        print(f"\n{'#' * 60}")
        print(f"  {ds}  (d_model={DATASET_CONFIGS[ds]['d_model']}, enc_in={DATASET_CONFIGS[ds]['enc_in']})")
        print(f"{'#' * 60}")
        path = json_path(args.output_dir, ds)
        saved, runs = load_runs(path), {}               # {model_seed: {probe_seed: (cls, reg, ctrl)}}

        for ms in MODEL_SEEDS:
            print(f"\n  --- model_seed={ms} ---")
            model_args = make_args(ds, args.data_root, ms, args.gpu)
            ckpt_path = os.path.join(model_args.checkpoints, get_setting(model_args), 'checkpoint.pth')
            done = saved.get(ms, {})
            missing = [ps for ps in PROBE_SEEDS if ps not in done]
            if done:
                print(f"    Reusing the saved runs of probe seeds {list(done)}")
            if missing and os.path.exists(ckpt_path):
                done.update(probe_checkpoint(model_args, ckpt_path, missing, args.max_seq))
            elif missing:
                print(f"    Checkpoint not found: {ckpt_path}")
            if done:
                runs[ms] = done

        if not runs:
            print(f"\n  {ds}: no checkpoints and no saved runs; train_multi_seed.py trains the checkpoints")
            continue
        save_runs(path, ds, runs)
        print(f"\n  {ds}, mean ± std over the runs:")
        for task in ('volatility_q4', 'spectral_entropy_q4'):
            vals = sum(values_of(runs, 0, '1b_ffn', task), [])
            print(f"    {task:25s} 1b_ffn: {np.mean(vals):.1f} ± {np.std(vals):.1f} (n={len(vals)})")

    all_runs = {ds: load_runs(json_path(args.output_dir, ds)) for ds in ALL_DATASETS}
    all_runs = {ds: runs for ds, runs in all_runs.items() if runs}
    if all_runs:
        print()
        save_perrun_csv(all_runs, args.output_dir)
        save_summary_csv(all_runs, args.output_dir)
        save_variance_decomposition_csv(all_runs, args.output_dir)


if __name__ == '__main__':
    main()
