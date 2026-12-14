#!/usr/bin/env python
"""
CATS probing: 3 model seeds × 3 probe seeds × 9 datasets, the runs reported in the paper.

Reads the checkpoints of train_multi_seed.py from ./checkpoints/. The representations are collected once per
checkpoint, then every task is probed at every layer with the 3 probe seeds.

Output (./results):
  cats_<dataset>_cs<model seed>_probing_3x3.json     the 3 runs of one checkpoint
  cats_3x3_probing_perrun.csv                        one row per run and probing point
  cats_3x3_probing_summary_9run.csv                  mean and std over the 9 runs
  cats_3x3_ffn_delta.csv                             Layer-1 deltas, mean and std over the 9 runs
The per-run and summary files have the names and columns of those in results/05_cats of this repository.
The CSVs are rebuilt from all JSON files in ./results, so the datasets can be split over several calls:

  python run_cats_probing_3x3.py --gpu 0 --datasets ETTm1 ETTm2 ETTh1 ETTh2 Exchange
  python run_cats_probing_3x3.py --gpu 1 --datasets Weather Electricity Solar Traffic
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.data_factory import data_provider
from models.CATS import Model
from train_multi_seed import get_setting, make_args

PROBE_STEPS = 30000
PROBE_LR = 1e-3
PROBE_BS = 32768
EVAL_EVERY = 500
MAX_BATCHES = {'ETTm1': 200, 'ETTm2': 200, 'ETTh1': 200, 'ETTh2': 200, 'Weather': 200, 'Electricity': 50,
               'Solar': 100, 'Traffic': 30, 'Exchange': 200}        # test batches that are read per dataset
ALL_DATASETS = list(MAX_BATCHES)

MODEL_SEEDS = [42, 123, 456]
PROBE_SEEDS = [42, 123, 456]

# embed: the patches of the input window, which are the keys and values (K/V) of every cross-attention.
# The other points: the queries (Q), one per future patch, after each cross-attention and each FFN.
LAYERS = ['embed', '1a_cross', '1b_ffn', '2a_cross', '2b_ffn', '3a_cross', '3b_ffn']
SIDE = {layer: 'kv' if layer == 'embed' else 'q' for layer in LAYERS}


def log(msg):
    print(msg, flush=True)


# =============================================================================
# Tasks on each patch
# =============================================================================
# p: [n_series, n_patches, patch_len], the patches of one variate and window in order. A classification task returns
# the labels [n_series, n_patches] and the number of classes.

def _quartile_labels(v):
    """Labels 0 to 3 by the quartiles of v over all patches."""
    q = torch.quantile(v.float().reshape(-1), torch.tensor([.25, .5, .75]))
    labels = torch.zeros_like(v, dtype=torch.long)
    labels[v > q[0]] = 1
    labels[v > q[1]] = 2
    labels[v > q[2]] = 3
    return labels


def task_trend_direction(p):
    """Last value above the first."""
    return (p[:, :, -1] - p[:, :, 0] > 0).long(), 2


def task_volatility_q4(p):
    """Quartile of the variance."""
    return _quartile_labels(p.var(dim=-1)), 4


def task_diff_energy_q4(p):
    """Quartile of the mean squared first difference."""
    return _quartile_labels((p[:, :, 1:] - p[:, :, :-1]).pow(2).mean(-1)), 4


def task_spectral_entropy_q4(p):
    """Quartile of the entropy of the normalized power spectrum."""
    power = torch.fft.rfft(p, dim=-1).abs().pow(2) + 1e-8
    power = power / power.sum(-1, keepdim=True)
    return _quartile_labels(-(power * power.log()).sum(-1)), 4


def task_slope_magnitude_q4(p):
    """Quartile of the absolute least-squares slope."""
    t = torch.arange(p.shape[-1], dtype=p.dtype, device=p.device).float()
    t = t - t.mean()
    return _quartile_labels(((p * t).sum(-1) / (t * t).sum()).abs()), 4


def task_dominant_period(p):
    """The one of four frequency bands with the largest amplitude."""
    amplitude = torch.fft.rfft(p, dim=-1).abs()
    n_freq = amplitude.shape[-1]
    width = max(n_freq // 4, 1)
    bands = [amplitude[:, :, i * width:min((i + 1) * width, n_freq)].sum(-1) for i in range(4)]
    return torch.stack(bands, -1).argmax(-1), 4


def task_change_point(p):
    """Difference between the means of the two halves among the top 30%."""
    half = p.shape[-1] // 2
    jump = (p[:, :, half:].mean(-1) - p[:, :, :half].mean(-1)).abs()
    return (jump > float(np.quantile(jump.float().reshape(-1).numpy(), 0.7))).long(), 2


def task_local_global_trend(p):
    """The patch changes in the same direction as the whole sequence of patches."""
    local = p[:, :, -1] - p[:, :, 0]
    whole = p[:, -1:, -1] - p[:, :1, 0]
    return ((local > 0) == (whole.expand_as(local) > 0)).long(), 2


def task_adjacent_similarity(p):
    """Cosine similarity with the next patch above the median (last patch: 0)."""
    a, b = p[:, :-1, :], p[:, 1:, :]
    cosine = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)
    median = float(np.median(cosine.float().reshape(-1).numpy()))
    return F.pad((cosine > median).long(), (0, 1), value=0), 2


def task_relative_magnitude(p):
    """Mean above the average over the patches of the sequence."""
    m = p.mean(-1)
    return (m > m.mean(-1, keepdim=True)).long(), 2


def task_position_quarter(p):
    """Quarter of the patch index."""
    n_patches = p.shape[1]
    quarter = (torch.arange(n_patches, device=p.device) * 4 // n_patches).clamp(max=3)
    return quarter.unsqueeze(0).expand(p.shape[0], -1), 4


def task_trend_consistency(p):
    """Same direction as both neighboring patches (first and last patch: 0)."""
    up = p[:, :, -1] - p[:, :, 0] > 0
    labels = torch.zeros_like(up, dtype=torch.long)
    labels[:, 1:-1] = ((up[:, :-2] == up[:, 1:-1]) & (up[:, 1:-1] == up[:, 2:])).long()
    return labels, 2


def task_reg_variance(p):
    return p.var(dim=-1)


def task_reg_slope(p):
    """Last value minus the first."""
    return p[:, :, -1] - p[:, :, 0]


def task_reg_next_patch_mean(p):
    """Mean of the next patch (last patch: NaN, left out of the probe)."""
    target = torch.full_like(p[:, :, 0], float('nan'))
    target[:, :-1] = p[:, 1:, :].mean(-1)
    return target


def task_control_random(p):
    """Random labels (chance 25%)."""
    return torch.randint(0, 4, (p.shape[0], p.shape[1]), device=p.device), 4


CLS_TASKS = {
    'trend_direction': task_trend_direction, 'volatility_q4': task_volatility_q4,
    'diff_energy_q4': task_diff_energy_q4, 'spectral_entropy_q4': task_spectral_entropy_q4,
    'slope_magnitude_q4': task_slope_magnitude_q4, 'dominant_period': task_dominant_period,
    'change_point': task_change_point, 'local_global_trend': task_local_global_trend,
    'adjacent_similarity': task_adjacent_similarity, 'relative_magnitude': task_relative_magnitude,
    'position_quarter': task_position_quarter, 'trend_consistency': task_trend_consistency,
}
REG_TASKS = {
    'reg_variance': task_reg_variance, 'reg_slope': task_reg_slope, 'reg_next_patch_mean': task_reg_next_patch_mean,
}
CTRL_TASKS = {'control_random': task_control_random}

# the result files keep one block per kind of task
PARTS = {'classification': [*CLS_TASKS], 'regression': [*REG_TASKS], 'controls': [*CTRL_TASKS]}


# =============================================================================
# Probes
# =============================================================================

@torch.no_grad()
def _eval_cls(W, b, Xte, yte):
    return (torch.addmm(b.unsqueeze(0), Xte, W.t()).argmax(-1) == yte).float().mean().item() * 100


@torch.no_grad()
def _eval_reg(W, b, Xte, yte):
    pred = (Xte @ W.t()).squeeze(-1) + b
    return 1 - F.mse_loss(pred, yte).item() / (yte.var().item() + 1e-8)


def _split(reps, targets):
    """Random 80/20 split of the tokens: X_train, y_train, X_test, y_test."""
    n_train = int(reps.shape[0] * 0.8)
    perm = torch.randperm(reps.shape[0], device=reps.device)
    train, test = perm[:n_train], perm[n_train:]
    return reps[train], targets[train], reps[test], targets[test]


def train_cls_probe(reps, labels, n_classes):
    """Train a linear probe on 80% of the tokens. Returns the best accuracy (%) on the other 20% over the
    training trajectory."""
    X_tr, y_tr, X_te, y_te = _split(reps, labels)
    probe = nn.Linear(reps.shape[1], n_classes, device=reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)
    best_acc = 0.0
    bs = min(PROBE_BS, len(X_tr))
    for step in range(1, PROBE_STEPS + 1):
        idx = torch.randint(0, len(X_tr), (bs,), device=reps.device)
        loss = F.cross_entropy(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0:
            best_acc = max(best_acc, _eval_cls(probe.weight.data, probe.bias.data, X_te, y_te))
    return round(best_acc, 1)


def train_reg_probe(reps, targets):
    """Same protocol for a regression target (NaN targets are left out). Returns the best R^2."""
    valid = ~torch.isnan(targets)
    reps, targets = reps[valid], targets[valid]
    if reps.shape[0] < 20:
        return float('nan')
    X_tr, y_tr, X_te, y_te = _split(reps, targets)
    probe = nn.Linear(reps.shape[1], 1, device=reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)
    best_r2 = -1e9
    bs = min(PROBE_BS, len(X_tr))
    for step in range(1, PROBE_STEPS + 1):
        idx = torch.randint(0, len(X_tr), (bs,), device=reps.device)
        loss = F.mse_loss(probe(X_tr[idx]).squeeze(-1), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0:
            best_r2 = max(best_r2, _eval_reg(probe.weight.data, probe.bias.data, X_te, y_te))
    return round(best_r2, 4)


# =============================================================================
# Representations and labels
# =============================================================================

def load_model(args, ckpt_path, device):
    model = Model(args).float()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model.eval().to(device)


def setup_hooks(model):
    """Hooks that keep the output of every probing point; a sub-layer is read after its residual and norm."""
    outs, hooks = {}, []

    def keep(name):
        def fn(module, inputs, output):
            outs[name] = output.detach()
        return fn

    backbone = model.model.backbone
    hooks.append(backbone.dropout.register_forward_hook(keep('embed')))     # after the positional encoding
    for i, layer in enumerate(backbone.decoder.layers):
        hooks.append(layer.norm_attn.register_forward_hook(keep(f'{i + 1}a_cross')))
        hooks.append(layer.norm_ffn.register_forward_hook(keep(f'{i + 1}b_ffn')))
    return outs, hooks


def collect(model, args, device, max_batches):
    """Run the first max_batches test batches. Returns {layer: [n_series, n_patches, d_model]} and the patches behind
    the labels: those of the input window (for embed) and those of the forecast horizon (for the Q side), both
    normalized by the mean and std of the input window."""
    outs, hooks = setup_hooks(model)
    reps, inputs, futures = {layer: [] for layer in LAYERS}, [], []
    _, loader = data_provider(args, 'test')
    for i, (x, y, _, _) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.float(), y[:, -args.pred_len:, :].float()
        with torch.no_grad():
            model(x.to(device))
        for layer in LAYERS:
            reps[layer].append(outs[layer].cpu())

        x, y = x.permute(0, 2, 1), y.permute(0, 2, 1)       # [windows, variates, time]
        mean = x.mean(2, keepdim=True)
        std = torch.sqrt(x.var(dim=2, keepdim=True, unbiased=False) + 1e-5)
        x, y = (x - mean) / std, (y - mean) / std
        x = F.pad(x, (0, args.stride))                      # pads with zeros; the model repeats the last value
        inputs.append(x.unfold(-1, args.patch_len, args.stride).flatten(0, 1))
        futures.append(y.unfold(-1, args.patch_len, args.patch_len).flatten(0, 1))
    for h in hooks:
        h.remove()
    return {layer: torch.cat(r, 0) for layer, r in reps.items()}, torch.cat(inputs, 0), torch.cat(futures, 0)


def compute_labels(patches, device):
    """Labels of every task, one per patch, and the number of classes of the classification tasks."""
    labels, n_classes = {}, {}
    for task, fn in CLS_TASKS.items():
        labels[task], n_classes[task] = fn(patches)
    for task, fn in REG_TASKS.items():
        labels[task] = fn(patches)
    torch.manual_seed(9999)                                 # the random labels are the same for every probe seed
    for task, fn in CTRL_TASKS.items():
        labels[task], n_classes[task] = fn(patches)
    return {task: lb.reshape(-1).to(device) for task, lb in labels.items()}, n_classes


# =============================================================================
# Main
# =============================================================================

def probe_all(reps, labels, n_classes):
    """One run: {part: {layer: {task: accuracy or R^2}}}. The random stream runs on from probe to probe, so the
    order of the layers and tasks is part of the protocol."""
    res = {part: {} for part in PARTS}
    for layer, r in reps.items():
        for part, tasks in PARTS.items():
            res[part][layer] = {}
            for t in tasks:
                y = labels[SIDE[layer]][t]
                if part == 'regression':
                    res[part][layer][t] = train_reg_probe(r, y)
                else:
                    res[part][layer][t] = train_cls_probe(r, y, n_classes[t])
    return res


def json_path(dataset, model_seed):
    return f'./results/cats_{dataset}_cs{model_seed}_probing_3x3.json'


def main():
    parser = argparse.ArgumentParser(description='CATS probing: 3 model seeds × 3 probe seeds')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS, choices=ALL_DATASETS)
    cli = parser.parse_args()
    device = torch.device(f'cuda:{cli.gpu}')
    os.makedirs('./results', exist_ok=True)
    start = time.time()

    for ds in cli.datasets:
        for ms in MODEL_SEEDS:
            args = make_args(ds, ms, cli.gpu)
            ckpt_path = os.path.join(args.checkpoints, get_setting(args, ms), 'checkpoint.pth')
            if not os.path.exists(ckpt_path):
                log(f"  WARNING: {ckpt_path} not found, skipping")
                continue
            log(f"\n{'=' * 60}\n  {ds} | model_seed={ms}\n{'=' * 60}")

            model = load_model(args, ckpt_path, device)
            reps, input_patches, future_patches = collect(model, args, device, MAX_BATCHES[ds])
            del model
            torch.cuda.empty_cache()
            log(f"  Collected {len(input_patches)} series")

            labels = {}
            labels['kv'], n_classes = compute_labels(input_patches, device)
            labels['q'], _ = compute_labels(future_patches, device)
            reps = {layer: r.reshape(-1, args.d_model).to(device) for layer, r in reps.items()}

            runs = {}
            for ps in PROBE_SEEDS:
                torch.manual_seed(ps)
                np.random.seed(ps)
                t0 = time.time()
                res = runs[ps] = probe_all(reps, labels, n_classes)
                log(f"  probe_seed={ps}: vol(3b_ffn)={res['classification']['3b_ffn']['volatility_q4']:.1f}% "
                    f"ctrl={res['controls']['3b_ffn']['control_random']:.1f}% ({time.time() - t0:.0f}s)")

            with open(json_path(ds, ms), 'w') as f:
                json.dump(runs, f, indent=2)
            del reps, labels
            torch.cuda.empty_cache()

    all_results = load_results()
    save_all_csvs(all_results)
    print_summary(all_results)
    log(f"\nTotal time: {time.time() - start:.0f}s")


# =============================================================================
# Output files
# =============================================================================

DELTA_TASKS = {'vol': 'volatility_q4', 'de': 'diff_energy_q4', 'se': 'spectral_entropy_q4'}


def load_results():
    """The runs of every JSON file in ./results: {dataset: {model seed: {probe seed: result of probe_all}}}."""
    all_results = {}
    for ds in ALL_DATASETS:
        for ms in MODEL_SEEDS:
            if os.path.exists(json_path(ds, ms)):
                with open(json_path(ds, ms)) as f:
                    all_results.setdefault(ds, {})[ms] = json.load(f)
    return all_results


def runs_of(results):
    """The runs of one dataset as (model seed, probe seed, result)."""
    return [(ms, ps, res) for ms, by_probe_seed in results.items() for ps, res in by_probe_seed.items()]


def layer1_deltas(results, task):
    """Cross-attention and FFN deltas of Layer 1, one value per run. The queries hold no input before the first
    cross-attention, so its delta is the accuracy itself."""
    acc = [res['classification'] for _, _, res in runs_of(results)]
    return [a['1a_cross'][task] for a in acc], [a['1b_ffn'][task] - a['1a_cross'][task] for a in acc]


def save_all_csvs(all_results):
    tasks = [(part, t) for part in PARTS for t in PARTS[part]]
    with open('./results/cats_3x3_probing_perrun.csv', 'w') as f:
        f.write(','.join(['dataset', 'model_seed', 'probe_seed', 'layer', 'side'] + [t for _, t in tasks]) + '\n')
        for ds, results in all_results.items():
            for ms, ps, res in runs_of(results):
                for layer in LAYERS:
                    row = [ds, ms, ps, layer, SIDE[layer]] + [res[part][layer][t] for part, t in tasks]
                    f.write(','.join(str(v) for v in row) + '\n')

    tasks = [(part, t) for part, t in tasks if part != 'regression']
    with open('./results/cats_3x3_probing_summary_9run.csv', 'w') as f:
        f.write('dataset,layer,side,' + ','.join(f'{t}_mean,{t}_std' for _, t in tasks) + '\n')
        for ds, results in all_results.items():
            for layer in LAYERS:
                cells = []
                for part, t in tasks:
                    v = [res[part][layer][t] for _, _, res in runs_of(results)]
                    cells.append(f'{np.mean(v):.1f},{np.std(v):.1f}')
                f.write(f"{ds},{layer},{SIDE[layer]},{','.join(cells)}\n")

    with open('./results/cats_3x3_ffn_delta.csv', 'w') as f:
        columns = [f'{k}_{c}' for k in DELTA_TASKS for c in ('cross', 'ffn')]
        f.write('dataset,' + ','.join(f'{c}_mean,{c}_std' for c in columns) + '\n')
        for ds, results in all_results.items():
            deltas = [d for t in DELTA_TASKS.values() for d in layer1_deltas(results, t)]
            f.write(f"{ds},{','.join(f'{np.mean(d):.1f},{np.std(d):.1f}' for d in deltas)}\n")

    log("\nCSVs saved: results/cats_3x3_{probing_perrun,probing_summary_9run,ffn_delta}.csv")


def print_summary(all_results):
    log(f"\n{'=' * 80}\n  CATS 3×3 Probing Summary (mean ± std over 9 runs)\n{'=' * 80}")
    columns = {'Trend': ('classification', 'trend_direction'), 'Vol': ('classification', 'volatility_q4'),
               'DE': ('classification', 'diff_energy_q4'), 'SE': ('classification', 'spectral_entropy_q4'),
               'Ctrl': ('controls', 'control_random')}
    for ds, results in all_results.items():
        log(f"\n[CATS] {ds}")
        log(' '.join([f"{'Layer':<12}", 'Side'] + [f'{c:>12}' for c in columns]))
        for layer in LAYERS:
            cells = []
            for part, t in columns.values():
                v = [res[part][layer][t] for _, _, res in runs_of(results)]
                cells.append(f"{np.mean(v):.1f}±{np.std(v):.1f}")
            log(' '.join([f'{layer:<12}', f'{SIDE[layer]:>4}'] + [f'{c:>12}' for c in cells]))
        for t in DELTA_TASKS.values():
            cross, ffn = layer1_deltas(results, t)
            log(f"  Layer 1 {t}: cross {np.mean(cross):.1f}±{np.std(cross):.1f}  "
                f"ffn {np.mean(ffn):+.1f}±{np.std(ffn):.1f}")


if __name__ == '__main__':
    main()
