#!/usr/bin/env python
"""
run_patchtst_probing.py — shared PatchTST probing code, and an earlier single-run driver

Holds what run_patchtst_probing_3x3.py and run_patchtst_probing_modelseed.py share: data preparation,
the dataset settings, the 15 temporal property tasks (12 cls + 3 reg) and the random-label control, and
the hook-based extraction of layer representations.

Run on its own, it trains PatchTST on the given datasets and probes each checkpoint once with an earlier
probe protocol (5k steps, final test accuracy) that the paper does not use; the paper's 9 runs come from
run_patchtst_probing_3x3.py.

Output (run on its own):
  results/patchtst_probing_classification.csv
  results/patchtst_probing_regression.csv
  results/patchtst_probing_controls.csv
  results/patchtst_ffn_delta.csv

Usage:
  python run_patchtst_probing.py --datasets ETTm1 --gpu 0
  python run_patchtst_probing.py --datasets ETTm1 ETTm2 ETTh1 ETTh2 Weather Electricity Traffic Exchange Solar
  python run_patchtst_probing.py --probe_only --datasets ETTm1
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
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')

from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from data_provider.data_factory import data_provider
from models.PatchTST import Model as PatchTSTModel
from exp.exp_main import Exp_Main as _Exp_Main


class Exp_Main(_Exp_Main):
    """Exp_Main with fixed GPU device handling.

    The original _acquire_device sets CUDA_VISIBLE_DEVICES=N then uses cuda:N,
    which breaks when N>0 (only 1 GPU visible, must be cuda:0).
    This override uses cuda:N directly without touching CUDA_VISIBLE_DEVICES.
    """

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            device = torch.device(f'cuda:{self.args.gpu}')
            print(f'Use GPU: cuda:{self.args.gpu}')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

# =============================================================================
# 1. DATA PREPARATION — long-format [date,data,cols] → wide-format
# =============================================================================

def _dates_monotonic(path):
    dates = pd.to_datetime(pd.read_csv(path, usecols=['date'])['date'])
    return bool(dates.is_monotonic_increasing)


def prepare_wide_csv(src_path, dst_path):
    """Convert long-format CSV to wide format expected by PatchTST data loader.

    Rows are written in chronological order of the parsed timestamps. Pivoting on the raw date
    string alone sorts it lexicographically, which scrambles files whose dates are not zero-padded
    (Exchange: '1990/1/1', '1990/1/10', '1990/1/11', ...). An existing output that is not in
    chronological order is rebuilt.
    """
    if os.path.exists(dst_path):
        if _dates_monotonic(dst_path):
            return
        print(f"  {os.path.basename(dst_path)} is not in chronological order; rebuilding it")
    print(f"  Pivoting {os.path.basename(src_path)} → {os.path.basename(dst_path)} ...")
    df = pd.read_csv(src_path)
    feature_order = list(df['cols'].unique())
    wide = df.pivot(index='date', columns='cols', values='data')
    wide = wide[feature_order]
    wide = wide.iloc[np.argsort(pd.to_datetime(wide.index).values, kind='stable')]
    wide.reset_index(inplace=True)
    # Ensure 'OT' column exists (Dataset_Custom requires it as default target)
    if 'OT' not in wide.columns:
        wide = wide.rename(columns={feature_order[-1]: 'OT'})
    wide.to_csv(dst_path, index=False)
    print(f"    → {len(wide)} rows × {len(wide.columns)-1} features")


def prepare_all_datasets(src_dir, dst_dir, requested):
    """Prepare wide-format CSVs for requested datasets."""
    os.makedirs(dst_dir, exist_ok=True)
    FILE_MAP = {
        'ETTh1': 'ETTh1.csv', 'ETTh2': 'ETTh2.csv',
        'ETTm1': 'ETTm1.csv', 'ETTm2': 'ETTm2.csv',
        'Weather': 'Weather.csv', 'Electricity': 'Electricity.csv',
        'Solar': 'Solar.csv', 'Traffic': 'Traffic.csv',
        'Exchange': 'Exchange.csv',
    }
    for ds in requested:
        src_file = FILE_MAP.get(ds)
        if src_file is None:
            print(f"  Unknown dataset: {ds}")
            continue
        src_path = os.path.join(src_dir, src_file)
        # Use lowercase output names to match PatchTST conventions
        dst_path = os.path.join(dst_dir, DATASET_CONFIGS[ds]['data_path'])
        if not os.path.exists(src_path):
            print(f"  Warning: {src_path} not found, skipping {ds}")
            continue
        prepare_wide_csv(src_path, dst_path)


# =============================================================================
# 2. DATASET CONFIGURATIONS (official PatchTST scripts; Exchange and Solar: scripts/PatchTST/exchange.sh, solar.sh)
# =============================================================================

DATASET_CONFIGS = {
    'ETTh1': dict(
        data='ETTh1', data_path='ETTh1.csv', enc_in=7,
        d_model=16, n_heads=4, e_layers=3, d_ff=128,
        dropout=0.3, fc_dropout=0.3, head_dropout=0.0,
        batch_size=128, learning_rate=1e-4,
        lradj='type3', patience=100, pct_start=0.3, freq='h',
    ),
    'ETTh2': dict(
        data='ETTh2', data_path='ETTh2.csv', enc_in=7,
        d_model=16, n_heads=4, e_layers=3, d_ff=128,
        dropout=0.3, fc_dropout=0.3, head_dropout=0.0,
        batch_size=128, learning_rate=1e-4,
        lradj='type3', patience=100, pct_start=0.3, freq='h',
    ),
    'ETTm1': dict(
        data='ETTm1', data_path='ETTm1.csv', enc_in=7,
        d_model=128, n_heads=16, e_layers=3, d_ff=256,
        dropout=0.2, fc_dropout=0.2, head_dropout=0.0,
        batch_size=128, learning_rate=1e-4,
        lradj='TST', patience=20, pct_start=0.4, freq='t',
    ),
    'ETTm2': dict(
        data='ETTm2', data_path='ETTm2.csv', enc_in=7,
        d_model=128, n_heads=16, e_layers=3, d_ff=256,
        dropout=0.2, fc_dropout=0.2, head_dropout=0.0,
        batch_size=128, learning_rate=1e-4,
        lradj='TST', patience=20, pct_start=0.4, freq='t',
    ),
    'Weather': dict(
        data='custom', data_path='weather.csv', enc_in=21,
        d_model=128, n_heads=16, e_layers=3, d_ff=256,
        dropout=0.2, fc_dropout=0.2, head_dropout=0.0,
        batch_size=128, learning_rate=1e-4,
        lradj='type3', patience=20, pct_start=0.3, freq='h',
    ),
    'Electricity': dict(
        data='custom', data_path='electricity.csv', enc_in=321,
        d_model=128, n_heads=16, e_layers=3, d_ff=256,
        dropout=0.2, fc_dropout=0.2, head_dropout=0.0,
        batch_size=32, learning_rate=1e-4,
        lradj='TST', patience=10, pct_start=0.2, freq='h',
    ),
    'Solar': dict(
        data='custom', data_path='solar_AL.csv', enc_in=137,
        d_model=128, n_heads=16, e_layers=3, d_ff=256,
        dropout=0.2, fc_dropout=0.2, head_dropout=0.0,
        batch_size=32, learning_rate=1e-4,
        lradj='TST', patience=10, pct_start=0.2, freq='h',
    ),
    'Traffic': dict(
        data='custom', data_path='traffic.csv', enc_in=862,
        d_model=128, n_heads=16, e_layers=3, d_ff=256,
        dropout=0.2, fc_dropout=0.2, head_dropout=0.0,
        batch_size=24, learning_rate=1e-4,
        lradj='TST', patience=10, pct_start=0.2, freq='h',
    ),
    'Exchange': dict(
        data='custom', data_path='exchange_rate.csv', enc_in=8,
        d_model=16, n_heads=4, e_layers=3, d_ff=128,
        dropout=0.3, fc_dropout=0.3, head_dropout=0.0,
        batch_size=128, learning_rate=1e-4,
        lradj='type3', patience=100, pct_start=0.3, freq='h',
    ),
}

ALL_DATASETS = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Solar', 'Traffic', 'Exchange']


# =============================================================================
# 3. ARGS & SETTING HELPERS
# =============================================================================

def make_args(dataset_name, data_root, gpu=0):
    """Create argparse.Namespace matching run_longExp.py expectations."""
    cfg = DATASET_CONFIGS[dataset_name]
    return argparse.Namespace(
        random_seed=2021,
        is_training=1,
        model_id=f'{dataset_name}_336_96',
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


def get_setting(args, itr=0):
    """Generate checkpoint directory name (matches run_longExp.py)."""
    return (f'{args.model_id}_{args.model}_{args.data}_ft{args.features}'
            f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}'
            f'_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}'
            f'_dl{args.d_layers}_df{args.d_ff}_fc{args.factor}'
            f'_eb{args.embed}_dt{args.distil}_{args.des}_{itr}')


# =============================================================================
# 4. TASK DEFINITIONS — 12 classification + 3 regression + 1 control
# =============================================================================
# All tasks: patches shape [B, N_patches, patch_len] → labels [B, N_patches]

# --- A. Intra-patch Classification (8) ---

def task_trend_direction(patches):
    """Patch end > start? 2-class."""
    slopes = patches[:, :, -1] - patches[:, :, 0]
    return (slopes > 0).long(), 2


def task_volatility_q4(patches):
    """Patch variance quartile. 4-class."""
    var = patches.var(dim=-1)
    q = torch.quantile(var.float().reshape(-1),
                       torch.tensor([0.25, 0.5, 0.75]).to(var.device))
    labels = torch.zeros_like(var, dtype=torch.long)
    labels[var > q[0]] = 1
    labels[var > q[1]] = 2
    labels[var > q[2]] = 3
    return labels, 4


def task_diff_energy_q4(patches):
    """First-difference energy quartile. 4-class."""
    diff = patches[:, :, 1:] - patches[:, :, :-1]
    energy = diff.pow(2).mean(dim=-1)
    q = torch.quantile(energy.float().reshape(-1),
                       torch.tensor([0.25, 0.5, 0.75]).to(energy.device))
    labels = torch.zeros_like(energy, dtype=torch.long)
    labels[energy > q[0]] = 1
    labels[energy > q[1]] = 2
    labels[energy > q[2]] = 3
    return labels, 4


def task_spectral_entropy_q4(patches):
    """Spectral entropy quartile. 4-class."""
    spec = torch.fft.rfft(patches, dim=-1).abs().pow(2) + 1e-8
    spec_norm = spec / spec.sum(dim=-1, keepdim=True)
    entropy = -(spec_norm * spec_norm.log()).sum(dim=-1)
    q = torch.quantile(entropy.float().reshape(-1),
                       torch.tensor([0.25, 0.5, 0.75]).to(entropy.device))
    labels = torch.zeros_like(entropy, dtype=torch.long)
    labels[entropy > q[0]] = 1
    labels[entropy > q[1]] = 2
    labels[entropy > q[2]] = 3
    return labels, 4


def task_slope_magnitude_q4(patches):
    """Slope magnitude quartile. 4-class."""
    P = patches.shape[-1]
    t = torch.arange(P, dtype=patches.dtype, device=patches.device).float()
    t = t - t.mean()
    slope = (patches * t).sum(dim=-1) / (t * t).sum()
    slope_abs = slope.abs()
    q = torch.quantile(slope_abs.float().reshape(-1),
                       torch.tensor([0.25, 0.5, 0.75]).to(slope_abs.device))
    labels = torch.zeros_like(slope_abs, dtype=torch.long)
    labels[slope_abs > q[0]] = 1
    labels[slope_abs > q[1]] = 2
    labels[slope_abs > q[2]] = 3
    return labels, 4


def task_dominant_period(patches):
    """FFT peak frequency band. 4-class."""
    spec = torch.fft.rfft(patches, dim=-1).abs()
    n_freq = spec.shape[-1]
    band_size = max(n_freq // 4, 1)
    band_energy = []
    for i in range(4):
        start = i * band_size
        end = min((i + 1) * band_size, n_freq)
        band_energy.append(spec[:, :, start:end].sum(dim=-1))
    bands = torch.stack(band_energy, dim=-1)
    return bands.argmax(dim=-1), 4


def task_change_point(patches):
    """Large first/second-half mean difference. 2-class."""
    P = patches.shape[-1]
    first = patches[:, :, :P // 2].mean(dim=-1)
    second = patches[:, :, P // 2:].mean(dim=-1)
    diff = (second - first).abs()
    threshold = torch.quantile(diff.float().reshape(-1),
                               torch.tensor(0.7).to(diff.device))
    return (diff > threshold).long(), 2


def task_local_global_trend(patches):
    """Local patch trend agrees with global sequence trend. 2-class."""
    local_slope = patches[:, :, -1] - patches[:, :, 0]
    global_slope = patches[:, -1:, -1] - patches[:, :1, 0]
    global_slope = global_slope.expand_as(local_slope)
    agree = ((local_slope > 0) == (global_slope > 0))
    return agree.long(), 2


# --- B. Inter-patch Classification (4) ---

def task_adjacent_similarity(patches):
    """Adjacent patch cosine similarity above median. 2-class."""
    p_curr = patches[:, :-1, :]
    p_next = patches[:, 1:, :]
    dot = (p_curr * p_next).sum(dim=-1)
    norm = p_curr.norm(dim=-1) * p_next.norm(dim=-1) + 1e-8
    corr = dot / norm
    median = corr.float().reshape(-1).median()
    labels = (corr > median).long()
    labels = F.pad(labels, (0, 1), value=0)  # pad last patch
    return labels, 2


def task_relative_magnitude(patches):
    """Patch mean above sequence mean. 2-class."""
    patch_mean = patches.mean(dim=-1)
    seq_mean = patch_mean.mean(dim=-1, keepdim=True)
    return (patch_mean > seq_mean).long(), 2


def task_position_quarter(patches):
    """Which quarter of the sequence the patch belongs to. 4-class."""
    N_patches = patches.shape[1]
    quarter = torch.arange(N_patches, device=patches.device) * 4 // N_patches
    quarter = quarter.clamp(max=3)
    return quarter.unsqueeze(0).expand(patches.shape[0], -1), 4


def task_trend_consistency(patches):
    """Three consecutive patches share the same trend direction. 2-class."""
    slopes = patches[:, :, -1] - patches[:, :, 0]
    signs = (slopes > 0).long()
    consistent = torch.zeros_like(signs)
    if signs.shape[1] >= 3:
        consistent[:, 1:-1] = (
            (signs[:, :-2] == signs[:, 1:-1]) &
            (signs[:, 1:-1] == signs[:, 2:])
        ).long()
    return consistent, 2


# --- C. Regression (3) ---

def task_reg_variance(patches):
    """Patch variance. R²."""
    return patches.var(dim=-1)


def task_reg_slope(patches):
    """Patch slope (end - start). R²."""
    return patches[:, :, -1] - patches[:, :, 0]


def task_reg_next_patch_mean(patches):
    """Next patch mean. R². Last patch = NaN."""
    target = torch.full_like(patches[:, :, 0], float('nan'))
    target[:, :-1] = patches[:, 1:, :].mean(dim=-1)
    return target


# --- D. Control ---

def task_control_random(patches):
    """Random labels. 4-class. Expect ~25%."""
    return torch.randint(0, 4, (patches.shape[0], patches.shape[1]),
                         device=patches.device), 4


# Task registries
CLS_TASKS = OrderedDict([
    ('trend_direction', task_trend_direction),
    ('volatility_q4', task_volatility_q4),
    ('diff_energy_q4', task_diff_energy_q4),
    ('spectral_entropy_q4', task_spectral_entropy_q4),
    ('slope_magnitude_q4', task_slope_magnitude_q4),
    ('dominant_period', task_dominant_period),
    ('change_point', task_change_point),
    ('local_global_trend', task_local_global_trend),
    ('adjacent_similarity', task_adjacent_similarity),
    ('relative_magnitude', task_relative_magnitude),
    ('position_quarter', task_position_quarter),
    ('trend_consistency', task_trend_consistency),
])

REG_TASKS = OrderedDict([
    ('reg_variance', task_reg_variance),
    ('reg_slope', task_reg_slope),
    ('reg_next_patch_mean', task_reg_next_patch_mean),
])

CTRL_TASKS = OrderedDict([
    ('control_random', task_control_random),
])


# =============================================================================
# 5. PROBE MODELS & TRAINING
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


def train_cls_probe(reps, labels, n_classes, n_epochs=5000, lr=1e-3, batch_size=2048):
    """Train a linear classification probe with the earlier single-run protocol. Returns the final test
    accuracy (%).

    Each of the n_epochs steps trains on a random draw from the 80% training part.
    """
    N = reps.shape[0]
    n_train = int(N * 0.8)
    perm = torch.randperm(N, device=reps.device)
    X_tr, y_tr = reps[perm[:n_train]].detach(), labels[perm[:n_train]].detach()
    X_te, y_te = reps[perm[n_train:]].detach(), labels[perm[n_train:]].detach()

    probe = LinearProbe(reps.shape[1], n_classes).to(reps.device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)

    for ep in range(n_epochs):
        idx = torch.randint(0, n_train, (min(batch_size, n_train),), device=reps.device)
        loss = F.cross_entropy(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for i in range(0, len(X_te), 4096):
            chunk = X_te[i:i + 4096]
            pred = probe(chunk).argmax(-1)
            correct += (pred == y_te[i:i + 4096]).sum().item()
            total += len(chunk)
        acc = correct / total * 100
    return round(acc, 1)


def train_reg_probe(reps, targets, n_epochs=5000, lr=1e-3, batch_size=2048):
    """Train linear regression probe. Returns R²."""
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
        idx = torch.randint(0, n_train, (min(batch_size, n_train),), device=reps.device)
        loss = F.mse_loss(probe(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        pred = probe(X_te)
        mse = F.mse_loss(pred, y_te).item()
        var = y_te.var().item()
        r2 = 1 - mse / (var + 1e-8)
    return round(r2, 4)


# =============================================================================
# 6. REPRESENTATION EXTRACTION (hook-based)
# =============================================================================

class PatchTSTExtractor:
    """Extract per-layer representations from a trained PatchTST model.

    Capture points (for a 3-layer model):
      embed    — after patch projection + positional encoding
      1a_attn  — layer 1 attention sublayer output (after norm)
      1b_ffn   — layer 1 full output (attention + FFN + norm)
      2a_attn  — layer 2 attention sublayer output
      2b_ffn   — layer 2 full output
      3a_attn  — layer 3 attention sublayer output
      3b_ffn   — layer 3 full output
    """

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self._layer_outputs = OrderedDict()
        self._raw_patches = []

    def _get_backbone(self):
        """Navigate Model → PatchTST_backbone → TSTiEncoder."""
        # Handle DataParallel wrapper
        m = self.model.module if hasattr(self.model, 'module') else self.model
        # Model.model is PatchTST_backbone (when decomposition=0)
        ptst_bb = m.model
        backbone = ptst_bb.backbone  # TSTiEncoder
        return ptst_bb, backbone

    def register_hooks(self):
        """Register forward hooks on embedding, attention norms, FFN norms."""
        _, backbone = self._get_backbone()
        encoder = backbone.encoder  # TSTEncoder
        n_layers = len(encoder.layers)

        # --- Patches: a pre-hook on W_P captures its input, the RevIN-normalized patches the labels use ---
        def patch_pre_hook(module, args):
            # W_P input: [bs, nvars, patch_num, patch_len]
            x = args[0]
            self._raw_patches.append(x.detach().cpu())

        self.hooks.append(
            backbone.W_P.register_forward_pre_hook(patch_pre_hook))

        # --- Embedding: hook on dropout (output of W_P + W_pos + dropout) ---
        def make_hook(name):
            def hook_fn(module, inp, output):
                out = output[0] if isinstance(output, tuple) else output
                if name not in self._layer_outputs:
                    self._layer_outputs[name] = []
                self._layer_outputs[name].append(out.detach().cpu())
            return hook_fn

        self.hooks.append(
            backbone.dropout.register_forward_hook(make_hook('embed')))

        # --- Each encoder layer: norm_attn and norm_ffn ---
        for i in range(n_layers):
            layer = encoder.layers[i]
            self.hooks.append(
                layer.norm_attn.register_forward_hook(
                    make_hook(f'{i + 1}a_attn')))
            self.hooks.append(
                layer.norm_ffn.register_forward_hook(
                    make_hook(f'{i + 1}b_ffn')))

        print(f"    Hooks registered: embed + {n_layers} layers × 2 = "
              f"{1 + n_layers * 2} capture points")

    def extract(self, dataloader, device, max_seq=5000):
        """Extract representations from dataloader.

        Returns:
            reps:    OrderedDict[layer_name] → Tensor[N_seq, patch_num, d_model]
            patches: Tensor[N_seq, patch_num, patch_len]
        """
        self.model.eval()
        self._layer_outputs.clear()
        self._raw_patches.clear()

        total_seq = 0
        with torch.no_grad():
            for batch_idx, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(dataloader):
                batch_x = batch_x.float().to(device)
                self.model(batch_x)  # triggers hooks
                bs, seq_len, nvars = batch_x.shape
                total_seq += bs * nvars
                if total_seq >= max_seq:
                    break

        # --- Combine the captured patches ---
        # Each element: [bs, nvars, patch_num, patch_len]
        patches = torch.cat(self._raw_patches, dim=0)  # [total_bs, nvars, pn, pl]
        patches = patches.reshape(-1, patches.shape[2], patches.shape[3])  # [N_seq, pn, pl]

        # --- Combine layer representations ---
        # Each element: [bs*nvars, patch_num, d_model]
        reps = OrderedDict()
        for name, tensors in self._layer_outputs.items():
            reps[name] = torch.cat(tensors, dim=0)  # [N_seq, pn, d_model]

        # --- Align lengths ---
        min_seq = min(patches.shape[0], min(r.shape[0] for r in reps.values()))
        min_seq = min(min_seq, max_seq)
        patches = patches[:min_seq]
        for name in reps:
            reps[name] = reps[name][:min_seq]

        layers = list(reps.keys())
        n_seq = patches.shape[0]
        pn = patches.shape[1]
        dm = reps[layers[0]].shape[-1]
        print(f"    Extracted: {n_seq} seqs × {pn} patches × {dm} dim")
        print(f"    Layers: {layers}")

        self._remove_hooks()
        return reps, patches

    def _remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


# =============================================================================
# 7. PROBING PIPELINE
# =============================================================================

def run_all_probing(dataset_name, reps, patches, device='cuda'):
    """Run 15 probing tasks + controls on extracted representations.

    Returns: (cls_results, reg_results, ctrl_results, layers)
    """
    layers = list(reps.keys())

    results_cls = {}
    results_reg = {}
    results_ctrl = {}

    # ---- Classification ----
    print(f"\n  Classification ({len(CLS_TASKS)} tasks)")
    for tname, tfn in CLS_TASKS.items():
        labels, n_cls = tfn(patches)          # [N_seq, patch_num]
        labels_flat = labels.reshape(-1)      # [N_total]
        for layer in layers:
            rep_flat = reps[layer].reshape(-1, reps[layer].shape[-1])
            acc = train_cls_probe(
                rep_flat.to(device), labels_flat.to(device), n_cls)
            results_cls[(layer, tname)] = acc

        e = results_cls.get((layers[0], tname), '-')
        l = results_cls.get((layers[-1], tname), '-')
        print(f"    {tname:25s}  embed={e:>5}  {layers[-1]}={l:>5}")

    # ---- Regression ----
    print(f"\n  Regression ({len(REG_TASKS)} tasks)")
    for tname, tfn in REG_TASKS.items():
        targets = tfn(patches)
        targets_flat = targets.reshape(-1)
        for layer in layers:
            rep_flat = reps[layer].reshape(-1, reps[layer].shape[-1])
            r2 = train_reg_probe(
                rep_flat.to(device), targets_flat.to(device))
            results_reg[(layer, tname)] = r2

        e = results_reg.get((layers[0], tname), '-')
        l = results_reg.get((layers[-1], tname), '-')
        print(f"    {tname:25s}  embed={e:>8}  {layers[-1]}={l:>8}")

    # ---- Control: random labels ----
    print(f"\n  Controls")
    for tname, tfn in CTRL_TASKS.items():
        labels, n_cls = tfn(patches)
        labels_flat = labels.reshape(-1)
        for layer in layers:
            rep_flat = reps[layer].reshape(-1, reps[layer].shape[-1])
            acc = train_cls_probe(
                rep_flat.to(device), labels_flat.to(device), n_cls)
            results_ctrl[(layer, tname)] = acc
        e = results_ctrl.get((layers[0], tname), '-')
        print(f"    {tname:25s}  embed={e:>5} (expect ~25%)")

    return results_cls, results_reg, results_ctrl, layers


def run_untrained_control(dataset_name, args, dataloader, device,
                          reps_trained, patches):
    """Run probing with an untrained (randomly initialised) model."""
    print(f"\n  Control: untrained model")
    # Build a fresh model with same architecture but random weights
    model_untrained = PatchTSTModel(args).float().to(device)
    model_untrained.eval()

    extractor = PatchTSTExtractor(model_untrained)
    extractor.register_hooks()
    reps_u, _ = extractor.extract(dataloader, device,
                                  max_seq=patches.shape[0])

    layers = list(reps_u.keys())
    ctrl_untrained = {}

    # Run a subset of classification tasks on untrained representations
    test_tasks = ['volatility_q4', 'spectral_entropy_q4',
                  'adjacent_similarity', 'position_quarter']
    for tname in test_tasks:
        tfn = CLS_TASKS[tname]
        labels, n_cls = tfn(patches[:reps_u[layers[0]].shape[0]])
        labels_flat = labels.reshape(-1)
        for layer in layers:
            rep_flat = reps_u[layer].reshape(-1, reps_u[layer].shape[-1])
            n = min(rep_flat.shape[0], labels_flat.shape[0])
            acc = train_cls_probe(
                rep_flat[:n].to(device), labels_flat[:n].to(device), n_cls)
            ctrl_untrained[(layer, f'untrained_{tname}')] = acc
        e = ctrl_untrained.get((layers[0], f'untrained_{tname}'), '-')
        print(f"    untrained_{tname:20s}  embed={e:>5}")

    del model_untrained
    torch.cuda.empty_cache()
    return ctrl_untrained


# =============================================================================
# 8. CSV OUTPUT
# =============================================================================

def save_all_results(all_results, output_dir):
    """Save probing results to 4 CSV files."""
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Classification CSV ---
    path = os.path.join(output_dir, 'patchtst_probing_classification.csv')
    task_names = list(CLS_TASKS.keys())
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'layer'] + task_names)
        for ds in all_results:
            cls_r, _, _, layers = all_results[ds]
            for layer in layers:
                row = [ds, layer] + [cls_r.get((layer, t), '') for t in task_names]
                w.writerow(row)
    print(f"  Saved: {path}")

    # --- 2. Regression CSV ---
    path = os.path.join(output_dir, 'patchtst_probing_regression.csv')
    task_names = list(REG_TASKS.keys())
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'layer'] + task_names)
        for ds in all_results:
            _, reg_r, _, layers = all_results[ds]
            for layer in layers:
                row = [ds, layer] + [reg_r.get((layer, t), '') for t in task_names]
                w.writerow(row)
    print(f"  Saved: {path}")

    # --- 3. Controls CSV ---
    path = os.path.join(output_dir, 'patchtst_probing_controls.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        # Collect all control task names across datasets
        all_ctrl_tasks = set()
        for ds in all_results:
            _, _, ctrl_r, _ = all_results[ds]
            for (layer, tname) in ctrl_r:
                all_ctrl_tasks.add(tname)
        all_ctrl_tasks = sorted(all_ctrl_tasks)
        w.writerow(['dataset', 'layer'] + all_ctrl_tasks)
        for ds in all_results:
            _, _, ctrl_r, layers = all_results[ds]
            for layer in layers:
                row = [ds, layer] + [ctrl_r.get((layer, t), '') for t in all_ctrl_tasks]
                w.writerow(row)
    print(f"  Saved: {path}")

    # --- 4. FFN Delta CSV ---
    path = os.path.join(output_dir, 'patchtst_ffn_delta.csv')
    delta_tasks = ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4',
                   'adjacent_similarity', 'relative_magnitude', 'trend_consistency']
    header = ['dataset']
    for t in delta_tasks:
        header += [f'{t}_attn_delta', f'{t}_ffn_delta']
    header += ['avg_ffn_attn_ratio']

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for ds in all_results:
            cls_r, _, _, layers = all_results[ds]
            row = [ds]
            attn_deltas = []
            ffn_deltas = []
            for t in delta_tasks:
                embed_v = cls_r.get(('embed', t), 0) or 0
                attn_v = cls_r.get(('1a_attn', t), embed_v) or embed_v
                ffn_v = cls_r.get(('1b_ffn', t), attn_v) or attn_v
                ad = round(float(attn_v) - float(embed_v), 1)
                fd = round(float(ffn_v) - float(attn_v), 1)
                row += [ad, fd]
                attn_deltas.append(ad)
                ffn_deltas.append(fd)
            avg_ratio = round(
                sum(ffn_deltas) / (sum(attn_deltas) + 1e-8), 1)
            row.append(avg_ratio)
            w.writerow(row)
    print(f"  Saved: {path}")


# =============================================================================
# 9. MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='PatchTST 15-task layer-wise probing')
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
    parser.add_argument('--seed', type=int, default=2021, help='Random seed')
    args = parser.parse_args()

    # --- Seed ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --- Step 1: Prepare wide-format data ---
    print("\n" + "=" * 60)
    print("  Step 1: Data Preparation")
    print("=" * 60)
    prepare_all_datasets(args.data_src, args.data_root, args.datasets)

    # --- Step 2: Train & Probe each dataset ---
    all_results = {}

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
        print(f"  {ds}")
        print(f"{'#' * 60}")

        # Build args
        model_args = make_args(ds, args.data_root, args.gpu)
        setting = get_setting(model_args, itr=0)
        ckpt_path = os.path.join(model_args.checkpoints, setting, 'checkpoint.pth')

        # --- Train or load ---
        if args.probe_only and not os.path.exists(ckpt_path):
            print(f"  Checkpoint not found: {ckpt_path}")
            print(f"  Skipping {ds} (--probe_only mode)")
            continue

        exp = Exp_Main(model_args)

        if os.path.exists(ckpt_path):
            print(f"  Loading checkpoint: {ckpt_path}")
            exp.model.load_state_dict(
                torch.load(ckpt_path, map_location=exp.device))
        elif not args.probe_only:
            print(f"  Training {ds}...")
            t0 = time.time()
            exp.train(setting)
            elapsed = time.time() - t0
            print(f"  Training done in {elapsed / 60:.1f} min")

        # --- Verify: quick test MSE ---
        print(f"\n  Testing {ds}...")
        exp.test(setting)

        # --- Extract representations ---
        print(f"\n  Extracting representations...")
        model = exp.model
        model.eval()

        # Get test data loader
        test_data, test_loader = exp._get_data('test')
        print(f"    Test set size: {len(test_data)}")

        extractor = PatchTSTExtractor(model)
        extractor.register_hooks()
        reps, patches = extractor.extract(
            test_loader, exp.device, max_seq=args.max_seq)

        # --- Run probing ---
        print(f"\n{'=' * 60}")
        print(f"  PatchTST Probing: {ds}")
        print(f"  Config: d_model={cfg['d_model']}, layers={cfg['e_layers']}, "
              f"seq_len=336, pred_len=96")
        print(f"{'=' * 60}")

        cls_r, reg_r, ctrl_r, layers = run_all_probing(
            ds, reps, patches, exp.device)

        # --- Control: untrained model ---
        ctrl_untrained = run_untrained_control(
            ds, model_args, test_loader, exp.device, reps, patches)
        ctrl_r.update(ctrl_untrained)

        all_results[ds] = (cls_r, reg_r, ctrl_r, layers)

        # --- Save intermediate JSON ---
        inter_path = os.path.join(args.output_dir, f'patchtst_{ds}_probing.json')
        os.makedirs(args.output_dir, exist_ok=True)
        inter_data = {
            'dataset': ds,
            'layers': layers,
            'classification': {f'{l}|{t}': v for (l, t), v in cls_r.items()},
            'regression': {f'{l}|{t}': v for (l, t), v in reg_r.items()},
            'controls': {f'{l}|{t}': v for (l, t), v in ctrl_r.items()},
        }
        with open(inter_path, 'w') as f:
            json.dump(inter_data, f, indent=2)
        print(f"\n  Saved intermediate: {inter_path}")

        # --- Print summary table ---
        print(f"\n  {'=' * 60}")
        print(f"  Summary: {ds}")
        print(f"  {'=' * 60}")
        print(f"  {'Layer':<12}", end='')
        for t in ['trend_direction', 'volatility_q4', 'diff_energy_q4',
                   'spectral_entropy_q4']:
            print(f"  {t[:8]:>8}", end='')
        print()
        for layer in layers:
            print(f"  {layer:<12}", end='')
            for t in ['trend_direction', 'volatility_q4', 'diff_energy_q4',
                       'spectral_entropy_q4']:
                v = cls_r.get((layer, t), '')
                print(f"  {str(v):>8}", end='')
            print()

        # FFN delta summary
        print(f"\n  L1 FFN Delta:")
        for t in ['volatility_q4', 'diff_energy_q4', 'spectral_entropy_q4']:
            e = float(cls_r.get(('embed', t), 0) or 0)
            a = float(cls_r.get(('1a_attn', t), e) or e)
            ff = float(cls_r.get(('1b_ffn', t), a) or a)
            print(f"    {t:25s}  Attn Δ={a - e:+.1f}  FFN Δ={ff - a:+.1f}")

        # Cleanup
        del reps, patches, model
        torch.cuda.empty_cache()

    # --- Final CSV output ---
    if all_results:
        print(f"\n{'=' * 60}")
        print(f"  Saving final CSV results")
        print(f"{'=' * 60}")
        save_all_results(all_results, args.output_dir)

    print(f"\n  Done. Results in {args.output_dir}/")


if __name__ == '__main__':
    main()
