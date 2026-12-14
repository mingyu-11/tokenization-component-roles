#!/usr/bin/env python
"""Statistics of the PatchTST probe sample computed from the datasets alone (no model needed).
  * Volatility quartile boundaries and the share of near-zero-variance patches, and the mean
    inter-channel correlation: data_quality_tables.json.
  * Label distributions and majority-class rates of the intra- and inter-token tasks, including the
    dominant_period majority rates: label_balance.json.
The probe sample is that of PatchTST: the first 5,000 channel-sequences of the test split (input length 336),
RevIN without affine parameters, end replication padding of 8 steps, and 42 patches of 16 points (stride 8).

Usage: python code/analysis/data_quality_tables.py --data_dir <folder with the wide CSVs> [--out_dir DIR]
The data folder holds the standard wide files: ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv, weather.csv,
electricity.csv, exchange_rate.csv (md5 2fc11972378a4c8817c1adfdde522bf9), traffic.csv and solar_AL.csv.
Outputs go to results/08_data_quality/ by default.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEQ_LEN, PATCH_LEN, STRIDE, MAX_SEQ = 336, 16, 8, 5000
FILES = {'ETTm1': 'ETTm1.csv', 'ETTm2': 'ETTm2.csv', 'ETTh1': 'ETTh1.csv', 'ETTh2': 'ETTh2.csv',
         'Weather': 'weather.csv', 'Electricity': 'electricity.csv', 'Solar': 'solar_AL.csv',
         'Traffic': 'traffic.csv', 'Exchange': 'exchange_rate.csv'}
LABEL_DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Exchange', 'Traffic']


def load(data_dir, ds):
    """Test split [time, variates], standardized with the training statistics, as in PatchTST's data loaders. Its first
    window starts SEQ_LEN steps before the split."""
    df = pd.read_csv(os.path.join(data_dir, FILES[ds]))
    if ds.startswith('ETT'):
        month = 30 * 24 * (4 if ds.startswith('ETTm') else 1)
        train_end, test_start, test_end = 12 * month, 16 * month, 20 * month
    else:                                                       # column OT last, as in the loaders
        df = df[['date'] + [c for c in df.columns if c not in ('date', 'OT')] + ['OT']]
        test_end = len(df)
        train_end, test_start = int(test_end * 0.7), test_end - int(test_end * 0.2)
    data = df[df.columns[1:]].values.astype(np.float64)
    train = data[:train_end]
    return ((data - train.mean(0)) / train.std(0))[test_start - SEQ_LEN:test_end]


def patches_for(data_dir, ds):
    """(5000, 42, 16) RevIN-normalized, end-padded patches, and the number of variates."""
    x = load(data_dir, ds)
    n_vars = x.shape[1]
    n_windows = int(np.ceil(MAX_SEQ / n_vars))
    w = np.stack([x[i:i + SEQ_LEN] for i in range(n_windows)])                          # [windows, time, variates]
    w = (w - w.mean(1, keepdims=True)) / np.sqrt(w.var(1, keepdims=True) + 1e-5)
    w = w.transpose(0, 2, 1)                                                            # [windows, variates, time]
    w = np.concatenate([w, np.repeat(w[:, :, -1:], STRIDE, axis=2)], axis=2)            # end replication padding
    starts = range(0, w.shape[2] - PATCH_LEN + 1, STRIDE)
    patches = np.stack([w[:, :, i:i + PATCH_LEN] for i in starts], axis=2)              # [windows, variates, 42, 16]
    return patches.reshape(-1, len(starts), PATCH_LEN)[:MAX_SEQ], n_vars


def data_quality(p, n_vars):
    """Volatility quartile boundaries, share of near-zero-variance patches, and inter-channel correlation."""
    p = p.astype(np.float32)
    var = p.astype(np.float64).var(-1, ddof=1).reshape(-1)                              # unbiased, as torch .var
    q1, q2, q3 = np.quantile(var, [0.25, 0.5, 0.75])

    # mean correlation between the variates of a window, over the first 20 windows
    n_windows = p.shape[0] // n_vars
    n_check = min(20, n_windows)
    series = p[:n_windows * n_vars].reshape(n_windows, n_vars, -1).astype(np.float64)
    corr = np.zeros((n_vars, n_vars))
    for s in series[:n_check]:
        s = s - s.mean(-1, keepdims=True)
        s = s / (np.linalg.norm(s, axis=-1, keepdims=True) + 1e-8)
        corr += s @ s.T
    corr = (corr / n_check)[~np.eye(n_vars, dtype=bool)]                                # pairs of different variates
    return {'Q1': round(q1, 3), 'Q2': round(q2, 3), 'Q3': round(q3, 3),
            'zero': round((var < 1e-6).mean() * 100, 1), 'nvars': n_vars,
            'corr': round(corr.mean(), 3), 'gt05': round((corr > 0.5).mean() * 100, 1), 'n_check': n_check}


def label_balance(p):
    """Share (%) of the positive label of every two-class task, the label distribution of the four-class tasks, and
    the majority-class rates. The tasks are those of the PatchTST probing scripts."""
    def percent(labels):
        return round(float(labels.mean() * 100), 2)

    def distribution(labels):
        return (np.bincount(labels.reshape(-1), minlength=4) / labels.size * 100).round(2).tolist()

    n_seq, n_patch, _ = p.shape
    change = p[:, :, -1] - p[:, :, 0]
    up = change > 0

    spectrum = np.abs(np.fft.rfft(p, axis=-1))
    width = max(spectrum.shape[-1] // 4, 1)
    bands = [spectrum[..., i * width:(i + 1) * width].sum(-1) for i in range(4)]
    dominant_period = np.stack(bands, -1).argmax(-1)

    half = PATCH_LEN // 2
    jump = np.abs(p[:, :, half:].mean(-1) - p[:, :, :half].mean(-1))
    whole = p[:, -1:, -1] - p[:, :1, 0]
    mean = p.mean(-1)

    consistent = np.zeros_like(up)                                                      # first and last patch: 0
    consistent[:, 1:-1] = (up[:, :-2] == up[:, 1:-1]) & (up[:, 1:-1] == up[:, 2:])

    a, b = p[:, :-1], p[:, 1:]
    cosine = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
    similar = np.zeros_like(up)                                                         # last patch: 0
    similar[:, :-1] = cosine > np.median(cosine)

    positive = {'trend_direction': percent(up),
                'change_point': percent(jump > np.quantile(jump, 0.7)),
                'local_global_trend': percent(up == (whole > 0)),
                'relative_magnitude': percent(mean > mean.mean(-1, keepdims=True)),
                'trend_consistency': percent(consistent),
                'adjacent_similarity': percent(similar)}
    period, position = distribution(dominant_period), distribution(np.arange(n_patch) * 4 // n_patch)
    majority = {t: round(max(v, 100 - v), 2) for t, v in positive.items()}
    return {'n_seq': n_seq, 'n_patch': n_patch, 'dominant_period_dist': period,
            **{f'{t}_pos': v for t, v in positive.items()}, 'position_quarter_dist': position,
            'majority': {'dominant_period': max(period), **majority, 'position_quarter': max(position)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', default=os.path.join(HERE, '..', '..', 'results', '08_data_quality'))
    a = ap.parse_args()

    quality, balance = {}, {}
    for ds in FILES:
        patches, n_vars = patches_for(a.data_dir, ds)
        quality[ds] = data_quality(patches, n_vars)
        print(ds, json.dumps(quality[ds]), flush=True)
        if ds in LABEL_DATASETS:
            b = balance[ds] = label_balance(patches)
            print('   dominant_period', json.dumps(b['dominant_period_dist']),
                  'majority', b['majority']['dominant_period'])

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, 'data_quality_tables.json'), 'w') as f:
        json.dump(quality, f, indent=1)
    with open(os.path.join(a.out_dir, 'label_balance.json'), 'w') as f:
        json.dump({ds: balance[ds] for ds in LABEL_DATASETS}, f, indent=1)


if __name__ == '__main__':
    main()
