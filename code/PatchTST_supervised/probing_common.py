"""
Shared PatchTST code of train_multi_seed.py and run_patchtst_probing_3x3.py: data preparation, dataset settings,
the 15 temporal property tasks (12 classification, 3 regression) and the random-label control, and the hooks that
collect the layer representations.
"""

import argparse
import os
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')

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
    """Write the wide-format CSV of each requested dataset from <src_dir>/<dataset>.csv (long format)."""
    os.makedirs(dst_dir, exist_ok=True)
    for ds in requested:
        src_path = os.path.join(src_dir, f'{ds}.csv')
        dst_path = os.path.join(dst_dir, DATASET_CONFIGS[ds]['data_path'])
        if os.path.exists(src_path):
            prepare_wide_csv(src_path, dst_path)
        elif os.path.exists(dst_path):
            print(f"  {ds}: using the existing {dst_path}")
        else:
            print(f"  Warning: neither {src_path} nor {dst_path} found")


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

def make_args(dataset_name, data_root, model_seed, gpu=0):
    """The arguments of upstream's run_longExp.py for one dataset and model seed."""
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

def _quartile_labels(x):
    """Labels 0 to 3 by the quartiles of x over all patches."""
    q = torch.quantile(x.float().reshape(-1), torch.tensor([0.25, 0.5, 0.75]).to(x.device))
    labels = torch.zeros_like(x, dtype=torch.long)
    labels[x > q[0]] = 1
    labels[x > q[1]] = 2
    labels[x > q[2]] = 3
    return labels


# --- A. Intra-patch Classification (8) ---

def task_trend_direction(patches):
    """Patch end > start? 2-class."""
    slopes = patches[:, :, -1] - patches[:, :, 0]
    return (slopes > 0).long(), 2


def task_volatility_q4(patches):
    """Patch variance quartile. 4-class."""
    return _quartile_labels(patches.var(dim=-1)), 4


def task_diff_energy_q4(patches):
    """First-difference energy quartile. 4-class."""
    diff = patches[:, :, 1:] - patches[:, :, :-1]
    energy = diff.pow(2).mean(dim=-1)
    return _quartile_labels(energy), 4


def task_spectral_entropy_q4(patches):
    """Spectral entropy quartile. 4-class."""
    spec = torch.fft.rfft(patches, dim=-1).abs().pow(2) + 1e-8
    spec_norm = spec / spec.sum(dim=-1, keepdim=True)
    entropy = -(spec_norm * spec_norm.log()).sum(dim=-1)
    return _quartile_labels(entropy), 4


def task_slope_magnitude_q4(patches):
    """Slope magnitude quartile. 4-class."""
    P = patches.shape[-1]
    t = torch.arange(P, dtype=patches.dtype, device=patches.device).float()
    t = t - t.mean()
    slope = (patches * t).sum(dim=-1) / (t * t).sum()
    return _quartile_labels(slope.abs()), 4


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
# 5. REPRESENTATION EXTRACTION (hook-based)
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
