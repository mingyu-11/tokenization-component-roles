#!/usr/bin/env python
"""Statistics of the PatchTST probe sample computed from the datasets alone (no model needed).
  * Volatility quartile boundaries and the share of near-zero-variance patches (Appendix C.1, Table 25),
    and the mean inter-channel correlation (Appendix C.2, Table 26): data_quality_tables.json.
  * Label distributions and majority-class rates of the intra- and inter-token tasks, including the
    dominant_period majority rates (Table 9 and Appendix A, "Labels"): label_balance.json.
The probe sample is that of PatchTST: the first 5,000 channel-sequences of the test split (input length 336),
RevIN without affine parameters, end replication padding of 8 steps, and 42 patches of 16 points (stride 8).

Usage: python code/analysis/data_quality_tables.py --data_dir <folder with the wide CSVs> [--out_dir DIR]
The data folder holds the standard wide files: ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv, weather.csv,
electricity.csv, exchange_rate.csv (md5 2fc11972378a4c8817c1adfdde522bf9), traffic.csv and solar_AL.csv.
Outputs go to results/08_data_quality/ by default.
"""
import argparse, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEQ, P, S, MAXSEQ = 336, 16, 8, 5000
CFG = {'ETTm1': ('ETTm1.csv', 'ettm'), 'ETTm2': ('ETTm2.csv', 'ettm'), 'ETTh1': ('ETTh1.csv', 'etth'),
       'ETTh2': ('ETTh2.csv', 'etth'), 'Weather': ('weather.csv', 'custom'), 'Electricity': ('electricity.csv', 'custom'),
       'Solar': ('solar_AL.csv', 'custom'), 'Traffic': ('traffic.csv', 'custom'), 'Exchange': ('exchange_rate.csv', 'custom')}
LABEL_DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Exchange', 'Traffic']


def load(data_dir, ds):
    """Test split, standardized with the training statistics, as in PatchTST's data loaders."""
    f, kind = CFG[ds]
    df = pd.read_csv(os.path.join(data_dir, f))
    if kind == 'custom':
        cols = list(df.columns); cols.remove('OT'); cols.remove('date'); df = df[['date'] + cols + ['OT']]
        n = len(df); ntr = int(n * 0.7); nte = int(n * 0.2); nva = n - ntr - nte
        b1 = [0, ntr - SEQ, n - nte - SEQ]; b2 = [ntr, ntr + nva, n]
    elif kind == 'etth':
        b1 = [0, 12 * 30 * 24 - SEQ, 12 * 30 * 24 + 4 * 30 * 24 - SEQ]
        b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    else:
        b1 = [0, 12 * 30 * 24 * 4 - SEQ, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - SEQ]
        b2 = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    data = df[df.columns[1:]].values.astype(np.float64)
    tr = data[b1[0]:b2[0]]; mu = tr.mean(0); sd = tr.std(0)
    return ((data - mu) / sd)[b1[2]:b2[2]]


def patches_for(data_dir, ds):
    """(5000, 42, 16) RevIN-normalized, end-padded patches, and the number of variates."""
    x = load(data_dir, ds); nv = x.shape[1]; nsamp = int(np.ceil(MAXSEQ / nv))
    W = np.stack([x[i:i + SEQ] for i in range(nsamp)])                         # [ns, SEQ, nv]
    m = W.mean(1, keepdims=True); s = np.sqrt(W.var(1, keepdims=True) + 1e-5)
    W = ((W - m) / s).transpose(0, 2, 1)                                        # [ns, nv, SEQ]
    W = np.concatenate([W, np.repeat(W[:, :, -1:], S, axis=2)], axis=2)        # end replication pad
    idx = np.arange(0, W.shape[2] - P + 1, S)
    pt = np.stack([W[:, :, i:i + P] for i in idx], axis=2)                     # [ns, nv, 42, 16]
    return pt.reshape(-1, len(idx), P)[:MAXSEQ], nv


def data_quality(p, nv):
    p = p.astype(np.float32)
    var = p.astype(np.float64).var(-1, ddof=1).reshape(-1)                     # torch .var default (unbiased)
    q = np.quantile(var, [0.25, 0.5, 0.75]); zero = (var < 1e-6).mean() * 100
    ns = p.shape[0] // nv; ts = p[:ns * nv].reshape(ns, nv, -1).astype(np.float64)
    C = np.zeros((nv, nv)); k = min(20, ns)
    for i in range(k):
        a = ts[i] - ts[i].mean(-1, keepdims=True); a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8); C += a @ a.T
    C /= k; off = C[~np.eye(nv, dtype=bool)]
    return dict(Q1=round(q[0], 3), Q2=round(q[1], 3), Q3=round(q[2], 3), zero=round(zero, 1), nvars=nv,
                corr=round(off.mean(), 3), gt05=round((off > 0.5).mean() * 100, 1), n_check=k)


def label_balance(p):
    def dist(lab, k):
        return np.bincount(lab.reshape(-1), minlength=k) / lab.size * 100

    def maj(pos):
        return round(max(pos, 100 - pos), 2)
    spec = np.abs(np.fft.rfft(p, axis=-1)); nf = spec.shape[-1]; bs = max(nf // 4, 1)
    dom = np.stack([spec[..., i * bs:min((i + 1) * bs, nf)].sum(-1) for i in range(4)], -1).argmax(-1)
    r = dict(n_seq=p.shape[0], n_patch=p.shape[1], dominant_period_dist=dist(dom, 4).round(2).tolist())
    slope = p[:, :, -1] - p[:, :, 0]
    r['trend_direction_pos'] = round(float((slope > 0).mean() * 100), 2)
    d = np.abs(p[:, :, P // 2:].mean(-1) - p[:, :, :P // 2].mean(-1))          # change_point: top 30%
    r['change_point_pos'] = round(float((d > np.quantile(d, 0.7)).mean() * 100), 2)
    gl = p[:, -1:, -1] - p[:, :1, 0]
    r['local_global_trend_pos'] = round(float(((slope > 0) == (gl > 0)).mean() * 100), 2)
    pm = p.mean(-1); r['relative_magnitude_pos'] = round(float((pm > pm.mean(-1, keepdims=True)).mean() * 100), 2)
    sg = (slope > 0).astype(int); cons = np.zeros_like(sg)
    cons[:, 1:-1] = ((sg[:, :-2] == sg[:, 1:-1]) & (sg[:, 1:-1] == sg[:, 2:])).astype(int)
    r['trend_consistency_pos'] = round(float(cons.mean() * 100), 2)
    a, b = p[:, :-1], p[:, 1:]                                                  # median split, last patch 0
    cs = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
    lab = np.concatenate([(cs > np.median(cs)).astype(int), np.zeros((p.shape[0], 1), int)], 1)
    r['adjacent_similarity_pos'] = round(float(lab.mean() * 100), 2)
    q = (np.arange(p.shape[1]) * 4 // p.shape[1]).clip(max=3)
    r['position_quarter_dist'] = (np.bincount(q, minlength=4) / len(q) * 100).round(2).tolist()
    r['majority'] = {'dominant_period': max(r['dominant_period_dist']), 'trend_direction': maj(r['trend_direction_pos']),
                     'change_point': maj(r['change_point_pos']), 'local_global_trend': maj(r['local_global_trend_pos']),
                     'relative_magnitude': maj(r['relative_magnitude_pos']),
                     'trend_consistency': maj(r['trend_consistency_pos']),
                     'adjacent_similarity': maj(r['adjacent_similarity_pos']), 'position_quarter': max(r['position_quarter_dist'])}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', default=os.path.join(HERE, '..', '..', 'results', '08_data_quality'))
    a = ap.parse_args()
    dq, lb = {}, {}
    for ds in CFG:
        p, nv = patches_for(a.data_dir, ds)
        dq[ds] = data_quality(p, nv)
        print(ds, json.dumps(dq[ds]), flush=True)
        if ds in LABEL_DATASETS:
            lb[ds] = label_balance(p)
            print('   dominant_period', json.dumps(lb[ds]['dominant_period_dist']), 'majority', lb[ds]['majority']['dominant_period'])
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(dq, open(os.path.join(a.out_dir, 'data_quality_tables.json'), 'w'), indent=1)
    json.dump({ds: lb[ds] for ds in LABEL_DATASETS}, open(os.path.join(a.out_dir, 'label_balance.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
