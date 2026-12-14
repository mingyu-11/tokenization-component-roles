#!/usr/bin/env python
"""
iTransformer probing: 3 model seeds × 3 probe seeds × 9 datasets, the runs reported in the paper.

Reads the checkpoints of train_3seeds.sh from ./checkpoints/. The representations are collected once per
checkpoint, then every task is probed at every layer with the 3 probe seeds.

Output (./results):
  itransformer_<dataset>_cs<model seed>_probing.json     the 3 runs of one checkpoint
  itransformer_3x3_probing_perrun.csv                    one row per run and probing point
  itransformer_3x3_probing_summary_9run.csv              mean and std over the 9 runs
  itransformer_3x3_ffn_delta.csv                         Layer-1 deltas, mean and std over the 9 runs
The per-run and summary files have the names and columns of those in results/04_itransformer of this repository.

Usage: python run_itransformer_probing_3x3.py   (all 9 datasets, on cuda:0)
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Solar
from model.iTransformer import Model

DEVICE = torch.device('cuda:0')
PROBE_STEPS = 30000
PROBE_LR = 1e-3
PROBE_BS = 32768
EVAL_EVERY = 500
MAX_SAMPLES = 50000         # variate tokens per dataset
SEQ_LEN = 96

MODEL_SEEDS = [42, 123, 456]
PROBE_SEEDS = [42, 123, 456]


def log(msg):
    print(msg, flush=True)


# =============================================================================
# Dataset settings (those of train_3seeds.sh)
# =============================================================================

DATASET_CONFIGS = {
    'ETTm1': dict(model_id='ETTm1_96_96', data='ETTm1', data_class=Dataset_ETT_minute,
                  root_path='./dataset/ETT-small/', data_path='ETTm1.csv',
                  enc_in=7, d_model=128, d_ff=128, n_heads=8, e_layers=2),
    'ETTm2': dict(model_id='ETTm2_96_96', data='ETTm2', data_class=Dataset_ETT_minute,
                  root_path='./dataset/ETT-small/', data_path='ETTm2.csv',
                  enc_in=7, d_model=128, d_ff=128, n_heads=8, e_layers=2),
    'ETTh1': dict(model_id='ETTh1_96_96', data='ETTh1', data_class=Dataset_ETT_hour,
                  root_path='./dataset/ETT-small/', data_path='ETTh1.csv',
                  enc_in=7, d_model=256, d_ff=256, n_heads=8, e_layers=2),
    'ETTh2': dict(model_id='ETTh2_96_96', data='ETTh2', data_class=Dataset_ETT_hour,
                  root_path='./dataset/ETT-small/', data_path='ETTh2.csv',
                  enc_in=7, d_model=128, d_ff=128, n_heads=8, e_layers=2),
    'Weather': dict(model_id='weather_96_96', data='custom', data_class=Dataset_Custom,
                    root_path='./dataset/weather/', data_path='weather.csv',
                    enc_in=21, d_model=512, d_ff=512, n_heads=8, e_layers=3),
    'Electricity': dict(model_id='ECL_96_96', data='custom', data_class=Dataset_Custom,
                        root_path='./dataset/electricity/', data_path='electricity.csv',
                        enc_in=321, d_model=512, d_ff=512, n_heads=8, e_layers=3),
    'Solar': dict(model_id='solar_96_96', data='Solar', data_class=Dataset_Solar,
                  root_path='./dataset/Solar/', data_path='solar_AL.txt',
                  enc_in=137, d_model=512, d_ff=512, n_heads=8, e_layers=2),
    'Traffic': dict(model_id='traffic_96_96', data='custom', data_class=Dataset_Custom,
                    root_path='./dataset/traffic/', data_path='traffic.csv',
                    enc_in=862, d_model=512, d_ff=512, n_heads=8, e_layers=4),
    'Exchange': dict(model_id='Exchange_96_96', data='custom', data_class=Dataset_Custom,
                     root_path='./dataset/exchange_rate/', data_path='exchange_rate.csv',
                     enc_in=8, d_model=128, d_ff=128, n_heads=8, e_layers=2),
}


def ckpt_dir(dataset, seed):
    """The checkpoint folder that run.py writes. In upstream's name format the labels are one field off: the
    number after ft is seq_len, sl label_len, ll pred_len, pl d_model, dm n_heads, nh e_layers, el d_layers,
    dl d_ff and df factor."""
    c = DATASET_CONFIGS[dataset]
    return (f"{c['model_id']}_s{seed}_iTransformer_{c['data']}_M_ft96_sl48_ll96"
            f"_pl{c['d_model']}_dm{c['n_heads']}_nh{c['e_layers']}_el1_dl{c['d_ff']}_df1"
            f"_fctimeF_ebTrue_dtExp_projection_0")


# =============================================================================
# Tasks on each variate token
# =============================================================================
# Intra-token tasks take the lookback series of every token, s: [n_tokens, SEQ_LEN]. Inter-token tasks take whole
# windows, x: [windows, variates, SEQ_LEN], and compare the variates of a window. A classification task returns
# the labels and the number of classes.

def _quartile_labels(v):
    """Labels 0 to 3 by the quartiles of v over all tokens."""
    q = torch.quantile(v.float(), torch.tensor([.25, .5, .75], device=v.device))
    labels = torch.zeros_like(v, dtype=torch.long)
    labels[v > q[0]] = 1
    labels[v > q[1]] = 2
    labels[v > q[2]] = 3
    return labels


def _least_squares_slope(s):
    t = torch.arange(s.shape[-1], dtype=s.dtype, device=s.device).float()
    t = t - t.mean()
    return (s * t).sum(-1) / (t * t).sum()


def task_trend_direction(s):
    """Mean of the second half above the mean of the first half."""
    half = s.shape[-1] // 2
    return (s[:, half:].mean(-1) > s[:, :half].mean(-1)).long(), 2


def task_volatility_q4(s):
    """Quartile of the variance."""
    return _quartile_labels(s.var(dim=-1)), 4


def task_diff_energy_q4(s):
    """Quartile of the mean squared first difference."""
    return _quartile_labels((s[:, 1:] - s[:, :-1]).pow(2).mean(-1)), 4


def task_spectral_entropy_q4(s):
    """Quartile of the entropy of the normalized power spectrum."""
    power = torch.fft.rfft(s, dim=-1).abs().pow(2) + 1e-8
    power = power / power.sum(-1, keepdim=True)
    return _quartile_labels(-(power * power.log()).sum(-1)), 4


def task_slope_magnitude_q4(s):
    """Quartile of the absolute least-squares slope."""
    return _quartile_labels(_least_squares_slope(s).abs()), 4


def task_dominant_period(s):
    """The one of four frequency bands with the largest amplitude (zero frequency left out)."""
    amplitude = torch.fft.rfft(s, dim=-1).abs()
    amplitude[:, 0] = 0
    n_freq = amplitude.shape[-1]
    width = max(n_freq // 4, 1)
    bands = [amplitude[:, i * width:min((i + 1) * width, n_freq)].sum(-1) for i in range(4)]
    return torch.stack(bands, -1).argmax(-1), 4


def task_change_point(s):
    """Range of the four quarter means among the top 30%."""
    L = s.shape[-1]
    quarter = L // 4
    means = torch.stack([s[:, i * quarter:min((i + 1) * quarter, L)].mean(-1) for i in range(4)], -1)
    spread = means.max(-1).values - means.min(-1).values
    return (spread > torch.quantile(spread.float(), torch.tensor(0.7, device=spread.device))).long(), 2


def task_local_global_trend(s):
    """The change over the first half has the same sign as the change over the whole series."""
    half = s.shape[-1] // 2
    return ((s[:, half] - s[:, 0] > 0) == (s[:, -1] - s[:, 0] > 0)).long(), 2


def task_adjacent_similarity(x):
    """Positive correlation with the next variate (the last variate: with the one before it)."""
    n_windows, n_vars, _ = x.shape
    labels = torch.zeros(n_windows, n_vars, dtype=torch.long, device=x.device)
    if n_vars > 1:
        for v in range(n_vars):
            neighbor = v + 1 if v < n_vars - 1 else v - 1
            a = x[:, v, :] - x[:, v, :].mean(-1, keepdim=True)
            b = x[:, neighbor, :] - x[:, neighbor, :].mean(-1, keepdim=True)
            labels[:, v] = ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8) > 0).long()
    return labels.reshape(-1), 2


def task_relative_magnitude(x):
    """Mean above the average over the variates of the window."""
    m = x.mean(-1)
    return (m > m.mean(-1, keepdim=True)).long().reshape(-1), 2


def task_position_quarter(x):
    """Quarter of the variate index."""
    n_windows, n_vars, _ = x.shape
    quarter = (torch.arange(n_vars, device=x.device) * 4 // n_vars).clamp(max=3)
    return quarter.unsqueeze(0).expand(n_windows, -1).reshape(-1), 4


def task_trend_consistency(x):
    """Same trend sign (last minus first value) as the majority of the variates in the window."""
    up = x[:, :, -1] - x[:, :, 0] > 0
    return (up == (up.float().mean(-1, keepdim=True) > 0.5)).long().reshape(-1), 2


def task_reg_variance(s):
    return s.var(dim=-1)


def task_reg_slope(s):
    return _least_squares_slope(s)


def task_reg_next_segment_mean(s):
    """Mean of the last quarter of the series."""
    return s[:, 3 * s.shape[-1] // 4:].mean(-1)


def task_control_random(s):
    """Random labels (chance 25%)."""
    return torch.randint(0, 4, (s.shape[0],), device=s.device), 4


INTRA_TASKS = {
    'trend_direction': task_trend_direction, 'volatility_q4': task_volatility_q4,
    'diff_energy_q4': task_diff_energy_q4, 'spectral_entropy_q4': task_spectral_entropy_q4,
    'slope_magnitude_q4': task_slope_magnitude_q4, 'dominant_period': task_dominant_period,
    'change_point': task_change_point, 'local_global_trend': task_local_global_trend,
}
INTER_TASKS = {
    'adjacent_similarity': task_adjacent_similarity, 'relative_magnitude': task_relative_magnitude,
    'position_quarter': task_position_quarter, 'trend_consistency': task_trend_consistency,
}
REG_TASKS = {
    'reg_variance': task_reg_variance, 'reg_slope': task_reg_slope,
    'reg_next_segment_mean': task_reg_next_segment_mean,
}
CTRL_TASKS = {'control_random': task_control_random}

# the result files keep one block per kind of task
PARTS = {'classification': [*INTRA_TASKS, *INTER_TASKS], 'regression': [*REG_TASKS], 'controls': [*CTRL_TASKS]}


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
    """Same protocol for a regression target. Returns the best R^2."""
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

def load_model(cfg, ckpt_path):
    args = argparse.Namespace(
        seq_len=96, pred_len=96, label_len=48, output_attention=False, use_norm=True,
        d_model=cfg['d_model'], embed='timeF', freq='h', dropout=0.1, e_layers=cfg['e_layers'],
        n_heads=cfg['n_heads'], d_ff=cfg['d_ff'], factor=1, activation='gelu',
        class_strategy='projection', enc_in=cfg['enc_in'])
    model = Model(args)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    return model.eval().to(DEVICE)


def get_layers(e_layers):
    """Probing points: embed, then {l}a_attn and {l}b_ffn for every layer l, then the final norm."""
    return ['embed'] + [f'{l}{part}' for l in range(1, e_layers + 1) for part in ('a_attn', 'b_ffn')] + ['norm']


def setup_hooks(model):
    """Hooks that keep the output of every probing point; a sub-layer is read after its residual and norm."""
    outs, hooks = {}, []

    def keep(name):
        def fn(module, inputs, output):
            outs[name] = (output[0] if isinstance(output, tuple) else output).detach()
        return fn

    hooks.append(model.enc_embedding.register_forward_hook(keep('embed')))
    for i, layer in enumerate(model.encoder.attn_layers):
        hooks.append(layer.norm1.register_forward_hook(keep(f'{i + 1}a_attn')))
        hooks.append(layer.norm2.register_forward_hook(keep(f'{i + 1}b_ffn')))
    hooks.append(model.encoder.norm.register_forward_hook(keep('norm')))
    return outs, hooks


def collect(model, cfg, layers):
    """Run the test windows until MAX_SAMPLES variate tokens are reached. Returns {layer: [n_tokens, d_model]} and
    the input windows, a list of [windows, variates, SEQ_LEN]."""
    n_vars = cfg['enc_in']
    dataset = cfg['data_class'](root_path=cfg['root_path'], data_path=cfg['data_path'], flag='test',
                                size=[96, 48, 96], features='M', target='OT', timeenc=1, freq='h')
    bs = min(32, max(1, MAX_SAMPLES // n_vars))
    max_batches = max(10, MAX_SAMPLES // (bs * n_vars) + 1)
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, drop_last=True, num_workers=4)

    outs, hooks = setup_hooks(model)
    reps, windows, total = {layer: [] for layer in layers}, [], 0
    for i, (x, _, x_mark, _) in enumerate(loader):
        if i >= max_batches or total >= MAX_SAMPLES:
            break
        x = x.float().to(DEVICE)
        x_mark = None if cfg['data'] == 'Solar' else x_mark.float().to(DEVICE)      # Solar has no time stamps
        with torch.no_grad():
            model(x, x_mark, None, None)
        for layer in layers:
            reps[layer].append(outs[layer][:, :n_vars, :].cpu())    # the tokens after n_vars are the time features
        windows.append(x.cpu().permute(0, 2, 1))
        total += x.shape[0] * n_vars
    for h in hooks:
        h.remove()
    log(f"  Collected {total} samples")
    return {layer: torch.cat(r, 0).reshape(-1, cfg['d_model']) for layer, r in reps.items()}, windows


def compute_labels(windows):
    """Labels of every task and the number of classes of the classification tasks."""
    series = torch.cat([x.reshape(-1, SEQ_LEN) for x in windows], 0).to(DEVICE)
    labels, n_classes = {}, {}
    for task, fn in INTRA_TASKS.items():
        labels[task], n_classes[task] = fn(series)
    for task, fn in INTER_TASKS.items():
        parts = [fn(x.to(DEVICE)) for x in windows]
        labels[task], n_classes[task] = torch.cat([lb for lb, _ in parts], 0), parts[0][1]
    for task, fn in REG_TASKS.items():
        labels[task] = fn(series)
    for task, fn in CTRL_TASKS.items():
        labels[task], n_classes[task] = fn(series)
    return labels, n_classes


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
                if part == 'regression':
                    res[part][layer][t] = train_reg_probe(r, labels[t])
                else:
                    res[part][layer][t] = train_cls_probe(r, labels[t], n_classes[t])
    return res


def main():
    os.makedirs('./results', exist_ok=True)
    start = time.time()
    all_results = {}                                    # {dataset: {model seed: {probe seed: result of probe_all}}}

    for ds, cfg in DATASET_CONFIGS.items():
        all_results[ds] = {}
        for ms in MODEL_SEEDS:
            ckpt_path = os.path.join('./checkpoints', ckpt_dir(ds, ms), 'checkpoint.pth')
            if not os.path.exists(ckpt_path):
                log(f"  WARNING: {ckpt_path} not found, skipping")
                continue
            log(f"\n{'=' * 60}\n  {ds} | model_seed={ms}\n{'=' * 60}")

            model = load_model(cfg, ckpt_path)
            reps, windows = collect(model, cfg, get_layers(cfg['e_layers']))
            del model
            torch.cuda.empty_cache()

            torch.manual_seed(9999)                     # the random labels are the same for every probe seed
            labels, n_classes = compute_labels(windows)
            reps = {layer: r.to(DEVICE) for layer, r in reps.items()}

            all_results[ds][ms] = {}
            for ps in PROBE_SEEDS:
                torch.manual_seed(ps)
                np.random.seed(ps)
                t0 = time.time()
                res = all_results[ds][ms][ps] = probe_all(reps, labels, n_classes)
                log(f"  probe_seed={ps}: vol(norm)={res['classification']['norm']['volatility_q4']:.1f}% "
                    f"ctrl={res['controls']['norm']['control_random']:.1f}% ({time.time() - t0:.0f}s)")

            with open(f'./results/itransformer_{ds}_cs{ms}_probing.json', 'w') as f:
                json.dump(all_results[ds][ms], f, indent=2)
            del reps, labels
            torch.cuda.empty_cache()

    save_all_csvs(all_results)
    print_summary(all_results)
    log(f"\nTotal time: {time.time() - start:.0f}s")


# =============================================================================
# Output files
# =============================================================================

DELTA_TASKS = {'vol': 'volatility_q4', 'de': 'diff_energy_q4', 'se': 'spectral_entropy_q4'}


def runs_of(results):
    """The runs of one dataset as (model seed, probe seed, result)."""
    return [(ms, ps, res) for ms, by_probe_seed in results.items() for ps, res in by_probe_seed.items()]


def layer1_deltas(results, task):
    """Attention and FFN deltas of Layer 1, one value per run."""
    acc = [res['classification'] for _, _, res in runs_of(results)]
    return ([a['1a_attn'][task] - a['embed'][task] for a in acc],
            [a['1b_ffn'][task] - a['1a_attn'][task] for a in acc])


def save_all_csvs(all_results):
    all_results = {ds: r for ds, r in all_results.items() if r}
    tasks = [(part, t) for part in PARTS for t in PARTS[part]]
    with open('./results/itransformer_3x3_probing_perrun.csv', 'w') as f:
        f.write(','.join(['dataset', 'model_seed', 'probe_seed', 'layer'] + [t for _, t in tasks]) + '\n')
        for ds, results in all_results.items():
            for ms, ps, res in runs_of(results):
                for layer in get_layers(DATASET_CONFIGS[ds]['e_layers']):
                    row = [ds, ms, ps, layer] + [res[part][layer][t] for part, t in tasks]
                    f.write(','.join(str(v) for v in row) + '\n')

    tasks = [(part, t) for part, t in tasks if part != 'regression']
    with open('./results/itransformer_3x3_probing_summary_9run.csv', 'w') as f:
        f.write('dataset,layer,' + ','.join(f'{t}_mean,{t}_std' for _, t in tasks) + '\n')
        for ds, results in all_results.items():
            for layer in get_layers(DATASET_CONFIGS[ds]['e_layers']):
                cells = []
                for part, t in tasks:
                    v = [res[part][layer][t] for _, _, res in runs_of(results)]
                    cells.append(f'{np.mean(v):.1f},{np.std(v):.1f}')
                f.write(f"{ds},{layer},{','.join(cells)}\n")

    with open('./results/itransformer_3x3_ffn_delta.csv', 'w') as f:
        columns = [f'{k}_{c}' for k in DELTA_TASKS for c in ('attn', 'ffn')]
        f.write('dataset,' + ','.join(f'{c}_mean,{c}_std' for c in columns) + '\n')
        for ds, results in all_results.items():
            deltas = [d for t in DELTA_TASKS.values() for d in layer1_deltas(results, t)]
            f.write(f"{ds},{','.join(f'{np.mean(d):.1f},{np.std(d):.1f}' for d in deltas)}\n")

    log("\nCSVs saved: results/itransformer_3x3_{probing_perrun,probing_summary_9run,ffn_delta}.csv")


def print_summary(all_results):
    log(f"\n{'=' * 80}\n  iTransformer 3×3 Probing Summary (mean ± std over 9 runs)\n{'=' * 80}")
    columns = {'Trend': ('classification', 'trend_direction'), 'Vol': ('classification', 'volatility_q4'),
               'DE': ('classification', 'diff_energy_q4'), 'SE': ('classification', 'spectral_entropy_q4'),
               'Ctrl': ('controls', 'control_random')}
    for ds, results in all_results.items():
        if not results:
            continue
        log(f"\n[iTransformer] {ds}")
        log(' '.join([f"{'Layer':<12}"] + [f'{c:>12}' for c in columns]))
        for layer in get_layers(DATASET_CONFIGS[ds]['e_layers']):
            cells = []
            for part, t in columns.values():
                v = [res[part][layer][t] for _, _, res in runs_of(results)]
                cells.append(f"{np.mean(v):.1f}±{np.std(v):.1f}")
            log(' '.join([f'{layer:<12}'] + [f'{c:>12}' for c in cells]))
        for t in DELTA_TASKS.values():
            attn, ffn = layer1_deltas(results, t)
            log(f"  Layer 1 {t}: attn {np.mean(attn):+.1f}±{np.std(attn):.1f}  "
                f"ffn {np.mean(ffn):+.1f}±{np.std(ffn):.1f}")


if __name__ == '__main__':
    main()
