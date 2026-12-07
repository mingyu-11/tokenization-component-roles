#!/usr/bin/env python
"""
iTransformer Probing: 3 ckpt seeds × 3 probe seeds × 9 datasets
Collect reps once per (ckpt_seed, dataset), then train probes with 3 seeds.
"""

import sys, os, json, time, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.iTransformer import Model
from data_provider.data_loader import (
    Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Solar
)

DEVICE = torch.device('cuda:0')
PROBE_STEPS = 30000
PROBE_LR = 1e-3
PROBE_BS = 32768
EVAL_EVERY = 500
MAX_SAMPLES = 50000
SEQ_LEN = 96

CKPT_SEEDS = [42, 123, 456]
PROBE_SEEDS = [42, 123, 456]

P = lambda msg: print(msg, flush=True)

# =============================================================================
# Dataset configs (9 datasets, checkpoints in checkpoints_3seeds/)
# =============================================================================

def ckpt_dir(dataset_key, seed):
    """Construct checkpoint directory name for a given dataset and seed."""
    mapping = {
        'ETTm1':       ('ETTm1_96_96',  'ETTm1', 128, 128, 8, 2),
        'ETTm2':       ('ETTm2_96_96',  'ETTm2', 128, 128, 8, 2),
        'ETTh1':       ('ETTh1_96_96',  'ETTh1', 256, 256, 8, 2),
        'ETTh2':       ('ETTh2_96_96',  'ETTh2', 128, 128, 8, 2),
        'Weather':     ('weather_96_96','custom', 512, 512, 8, 3),
        'Electricity': ('ECL_96_96',    'custom', 512, 512, 8, 3),
        'Solar':       ('solar_96_96',  'Solar',  512, 512, 8, 2),
        'Traffic':     ('traffic_96_96','custom', 512, 512, 8, 4),
        'Exchange':    ('Exchange_96_96','custom',128, 128, 8, 2),
    }
    prefix, data, dm, dff, nh, el = mapping[dataset_key]
    return (f"{prefix}_s{seed}_iTransformer_{data}_M_ft96_sl48_ll96"
            f"_pl{dm}_dm{nh}_nh{el}_el1_dl{dff}_df1"
            f"_fctimeF_ebTrue_dtExp_projection_0")

DATASET_CONFIGS = {
    'ETTm1': dict(data_class=Dataset_ETT_minute, root_path='./dataset/ETT-small/', data_path='ETTm1.csv',
                  enc_in=7, d_model=128, d_ff=128, n_heads=8, e_layers=2, is_solar=False),
    'ETTm2': dict(data_class=Dataset_ETT_minute, root_path='./dataset/ETT-small/', data_path='ETTm2.csv',
                  enc_in=7, d_model=128, d_ff=128, n_heads=8, e_layers=2, is_solar=False),
    'ETTh1': dict(data_class=Dataset_ETT_hour, root_path='./dataset/ETT-small/', data_path='ETTh1.csv',
                  enc_in=7, d_model=256, d_ff=256, n_heads=8, e_layers=2, is_solar=False),
    'ETTh2': dict(data_class=Dataset_ETT_hour, root_path='./dataset/ETT-small/', data_path='ETTh2.csv',
                  enc_in=7, d_model=128, d_ff=128, n_heads=8, e_layers=2, is_solar=False),
    'Weather': dict(data_class=Dataset_Custom, root_path='./dataset/weather/', data_path='weather.csv',
                    enc_in=21, d_model=512, d_ff=512, n_heads=8, e_layers=3, is_solar=False),
    'Electricity': dict(data_class=Dataset_Custom, root_path='./dataset/electricity/', data_path='electricity.csv',
                        enc_in=321, d_model=512, d_ff=512, n_heads=8, e_layers=3, is_solar=False),
    'Solar': dict(data_class=Dataset_Solar, root_path='./dataset/Solar/', data_path='solar_AL.txt',
                  enc_in=137, d_model=512, d_ff=512, n_heads=8, e_layers=2, is_solar=True),
    'Traffic': dict(data_class=Dataset_Custom, root_path='./dataset/traffic/', data_path='traffic.csv',
                    enc_in=862, d_model=512, d_ff=512, n_heads=8, e_layers=4, is_solar=False),
    'Exchange': dict(data_class=Dataset_Custom, root_path='./dataset/exchange_rate/', data_path='exchange_rate.csv',
                     enc_in=8, d_model=128, d_ff=128, n_heads=8, e_layers=2, is_solar=False),
}

# =============================================================================
# Tasks on each variate token (the variate's lookback series)
# =============================================================================

def vtask_trend_direction(s):
    L = s.shape[-1]; return (s[:, L//2:].mean(-1) > s[:, :L//2].mean(-1)).long(), 2

def vtask_volatility_q4(s):
    v = s.var(dim=-1)
    q = torch.quantile(v.float(), torch.tensor([.25,.5,.75], device=v.device))
    lb = torch.zeros(s.shape[0], dtype=torch.long, device=s.device)
    lb[v>q[0]]=1; lb[v>q[1]]=2; lb[v>q[2]]=3; return lb, 4

def vtask_diff_energy_q4(s):
    e = (s[:,1:]-s[:,:-1]).pow(2).mean(-1)
    q = torch.quantile(e.float(), torch.tensor([.25,.5,.75], device=e.device))
    lb = torch.zeros(s.shape[0], dtype=torch.long, device=s.device)
    lb[e>q[0]]=1; lb[e>q[1]]=2; lb[e>q[2]]=3; return lb, 4

def vtask_spectral_entropy_q4(s):
    sp = torch.fft.rfft(s, dim=-1).abs().pow(2)+1e-8
    sp = sp/sp.sum(-1,keepdim=True); ent = -(sp*sp.log()).sum(-1)
    q = torch.quantile(ent.float(), torch.tensor([.25,.5,.75], device=ent.device))
    lb = torch.zeros(s.shape[0], dtype=torch.long, device=s.device)
    lb[ent>q[0]]=1; lb[ent>q[1]]=2; lb[ent>q[2]]=3; return lb, 4

def vtask_slope_magnitude_q4(s):
    L = s.shape[-1]; t = torch.arange(L, dtype=s.dtype, device=s.device).float(); t=t-t.mean()
    sa = ((s*t).sum(-1)/(t*t).sum()).abs()
    q = torch.quantile(sa.float(), torch.tensor([.25,.5,.75], device=sa.device))
    lb = torch.zeros(s.shape[0], dtype=torch.long, device=s.device)
    lb[sa>q[0]]=1; lb[sa>q[1]]=2; lb[sa>q[2]]=3; return lb, 4

def vtask_dominant_period(s):
    sp = torch.fft.rfft(s, dim=-1).abs(); sp[:,0]=0; nf=sp.shape[-1]; bs_=max(nf//4,1)
    bands = [sp[:,i*bs_:min((i+1)*bs_,nf)].sum(-1) for i in range(4)]
    return torch.stack(bands,-1).argmax(-1), 4

def vtask_change_point(s):
    L=s.shape[-1]; q_=L//4
    ms = torch.stack([s[:,i*q_:min((i+1)*q_,L)].mean(-1) for i in range(4)],-1)
    d = ms.max(-1).values - ms.min(-1).values
    return (d > torch.quantile(d.float(), torch.tensor(0.7, device=d.device))).long(), 2

def vtask_local_global_trend(s):
    L=s.shape[-1]; return ((s[:,L//2]-s[:,0]>0)==(s[:,-1]-s[:,0]>0)).long(), 2

def vtask_relative_magnitude(xf):
    m=xf.mean(-1); return (m>m.mean(-1,keepdim=True)).long().reshape(-1), 2

def vtask_adjacent_var_similarity(xf):
    B,V,L=xf.shape; lb=torch.zeros(B,V,dtype=torch.long,device=xf.device)
    if V>1:
        for v in range(V):
            nb=v+1 if v<V-1 else v-1
            c=xf[:,v,:]-xf[:,v,:].mean(-1,keepdim=True); n=xf[:,nb,:]-xf[:,nb,:].mean(-1,keepdim=True)
            lb[:,v]=((c*n).sum(-1)/(c.norm(dim=-1)*n.norm(dim=-1)+1e-8)>0).long()
    return lb.reshape(-1), 2

def vtask_position_index(xf):
    B,V,L=xf.shape; q=(torch.arange(V,device=xf.device)*4//V).clamp(max=3)
    return q.unsqueeze(0).expand(B,-1).reshape(-1), 4

def vtask_cross_var_trend_consistency(xf):
    slopes=xf[:,:,-1]-xf[:,:,0]; signs=slopes>0
    return (signs==(signs.float().mean(-1,keepdim=True)>0.5)).long().reshape(-1), 2

def vtask_reg_variance(s): return s.var(dim=-1)
def vtask_reg_slope(s):
    L=s.shape[-1]; t=torch.arange(L,dtype=s.dtype,device=s.device).float(); t=t-t.mean()
    return (s*t).sum(-1)/(t*t).sum()
def vtask_reg_next_segment_mean(s):
    L=s.shape[-1]; return s[:,3*L//4:].mean(-1)
def vtask_control_random(s):
    return torch.randint(0,4,(s.shape[0],),device=s.device), 4

CLS_SERIES = {'trend_direction':vtask_trend_direction, 'volatility_q4':vtask_volatility_q4,
    'diff_energy_q4':vtask_diff_energy_q4, 'spectral_entropy_q4':vtask_spectral_entropy_q4,
    'slope_magnitude_q4':vtask_slope_magnitude_q4, 'dominant_period':vtask_dominant_period,
    'change_point':vtask_change_point, 'local_global_trend':vtask_local_global_trend}
CLS_CROSS = {'adjacent_similarity':vtask_adjacent_var_similarity,
    'relative_magnitude':vtask_relative_magnitude, 'position_quarter':vtask_position_index,
    'trend_consistency':vtask_cross_var_trend_consistency}
REG_TASKS = {'reg_variance':vtask_reg_variance, 'reg_slope':vtask_reg_slope,
    'reg_next_segment_mean':vtask_reg_next_segment_mean}
CTRL_TASKS = {'control_random':vtask_control_random}
CLS_NAMES = list(CLS_SERIES.keys()) + list(CLS_CROSS.keys())
REG_NAMES = list(REG_TASKS.keys())
CTRL_NAMES = list(CTRL_TASKS.keys())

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

def train_cls_probe(reps, labels, nc):
    N=reps.shape[0]; nt=int(N*0.8)
    perm=torch.randperm(N, device=reps.device)
    Xtr,ytr=reps[perm[:nt]].contiguous(),labels[perm[:nt]].contiguous()
    Xte,yte=reps[perm[nt:]].contiguous(),labels[perm[nt:]].contiguous()
    probe=nn.Linear(reps.shape[1],nc,device=reps.device)
    opt=torch.optim.Adam(probe.parameters(),lr=PROBE_LR)
    best_acc=0.0; bs=min(PROBE_BS, nt)
    for step in range(1, PROBE_STEPS+1):
        idx=torch.randint(0,nt,(bs,),device=reps.device)
        loss=F.cross_entropy(probe(Xtr[idx]),ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if step % EVAL_EVERY == 0:
            acc=_eval_cls(probe.weight.data, probe.bias.data, Xte, yte)
            best_acc=max(best_acc, acc)
    return round(best_acc,1)

def train_reg_probe(reps, targets):
    valid=~torch.isnan(targets); reps,targets=reps[valid].contiguous(),targets[valid].contiguous()
    N=reps.shape[0]
    if N<20: return float('nan')
    nt=int(N*0.8); perm=torch.randperm(N,device=reps.device)
    Xtr,ytr=reps[perm[:nt]].contiguous(),targets[perm[:nt]].contiguous()
    Xte,yte=reps[perm[nt:]].contiguous(),targets[perm[nt:]].contiguous()
    proj=nn.Linear(reps.shape[1],1,device=reps.device)
    opt=torch.optim.Adam(proj.parameters(),lr=PROBE_LR)
    best_r2=-1e9; bs=min(PROBE_BS, nt)
    for step in range(1, PROBE_STEPS+1):
        idx=torch.randint(0,nt,(bs,),device=reps.device)
        loss=F.mse_loss(proj(Xtr[idx]).squeeze(-1),ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if step % EVAL_EVERY == 0:
            r2=_eval_reg(proj.weight.data, proj.bias.data, Xte, yte)
            best_r2=max(best_r2, r2)
    return round(best_r2,4)

# =============================================================================
# Model & Data
# =============================================================================

def load_model(cfg, ckpt_path):
    import argparse
    args = argparse.Namespace(
        seq_len=96, pred_len=96, label_len=48,
        output_attention=False, use_norm=True,
        d_model=cfg['d_model'], embed='timeF', freq='h',
        dropout=0.1, e_layers=cfg['e_layers'],
        n_heads=cfg['n_heads'], d_ff=cfg['d_ff'],
        factor=1, activation='gelu',
        class_strategy='projection', enc_in=cfg['enc_in'])
    model = Model(args)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval().to(DEVICE)
    return model

def get_layers(e_layers):
    names = ['embed']
    for i in range(1, e_layers+1): names += [f'{i}a_attn', f'{i}b_ffn']
    names.append('norm')
    return names

def setup_hooks(model, e_layers):
    outs={}; hooks=[]
    def hook(name):
        def fn(m,inp,out): outs[name]=(out[0] if isinstance(out,tuple) else out).detach()
        return fn
    hooks.append(model.enc_embedding.register_forward_hook(hook('embed')))
    for i,layer in enumerate(model.encoder.attn_layers):
        hooks.append(layer.norm1.register_forward_hook(hook(f'{i+1}a_attn')))
        hooks.append(layer.norm2.register_forward_hook(hook(f'{i+1}b_ffn')))
    hooks.append(model.encoder.norm.register_forward_hook(hook('norm')))
    return outs, hooks

def collect(model, cfg, hook_outs, layers):
    V=cfg['enc_in']; dm=cfg['d_model']
    ds = cfg['data_class'](root_path=cfg['root_path'], data_path=cfg['data_path'],
        flag='test', size=[96,48,96], features='M', target='OT', timeenc=1, freq='h')
    bs=min(32, max(1, MAX_SAMPLES//V))
    max_b=max(10, MAX_SAMPLES//(bs*V)+1)
    dl=DataLoader(ds, batch_size=bs, shuffle=False, drop_last=True, num_workers=4)
    reps={l:[] for l in layers}; x_fulls=[]; total=0
    for bi,(bx,by,bxm,bym) in enumerate(dl):
        if bi>=max_b or total>=MAX_SAMPLES: break
        bx=bx.float().to(DEVICE)
        xm=None if cfg['is_solar'] else bxm.float().to(DEVICE)
        with torch.no_grad(): model(bx, xm, None, None)
        for l in layers: reps[l].append(hook_outs[l][:,:V,:].cpu())
        x_fulls.append(bx.cpu().permute(0,2,1))
        total+=bx.shape[0]*V
    for l in layers: reps[l]=torch.cat(reps[l],0).reshape(-1,dm)
    return reps, x_fulls, total

def compute_labels(x_fulls):
    series=torch.cat([xf.reshape(-1,SEQ_LEN) for xf in x_fulls],0).to(DEVICE)
    labels={}; ncs={}
    for name,fn in CLS_SERIES.items():
        lb,nc=fn(series); labels[name]=lb; ncs[name]=nc
    for name,fn in CLS_CROSS.items():
        all_lb=[]
        for xf in x_fulls:
            lb,nc=fn(xf.to(DEVICE)); all_lb.append(lb); ncs[name]=nc
        labels[name]=torch.cat(all_lb,0)
    for name,fn in REG_TASKS.items(): labels[name]=fn(series)
    for name,fn in CTRL_TASKS.items():
        lb,nc=fn(series); labels[name]=lb; ncs[name]=nc
    return labels, ncs

# =============================================================================
# Main
# =============================================================================

def main():
    os.makedirs('./results', exist_ok=True)
    datasets = ['ETTm1','ETTm2','ETTh1','ETTh2','Weather','Electricity','Solar','Traffic','Exchange']

    # all_results[ds][ckpt_seed][probe_seed] = {classification:{layer:{task:acc}}, ...}
    all_results = {}
    total_start = time.time()

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        layers = get_layers(cfg['e_layers'])
        all_results[ds] = {}

        for cs in CKPT_SEEDS:
            ckpt_path = os.path.join('./checkpoints_3seeds', ckpt_dir(ds, cs), 'checkpoint.pth')
            if not os.path.exists(ckpt_path):
                P(f"  WARNING: {ckpt_path} not found, skipping")
                continue

            P(f"\n{'='*60}")
            P(f"  {ds} | ckpt_seed={cs}")
            P(f"{'='*60}")

            # Load model & collect reps ONCE per (ds, ckpt_seed)
            model = load_model(cfg, ckpt_path)
            hook_outs, hooks = setup_hooks(model, cfg['e_layers'])
            reps, x_fulls, total = collect(model, cfg, hook_outs, layers)
            for h in hooks: h.remove()
            del model; torch.cuda.empty_cache()

            P(f"  Collected {total} samples")

            # Compute labels (deterministic, seed-independent)
            # Use a fixed seed for label computation (control_random)
            torch.manual_seed(9999)
            labels, ncs = compute_labels(x_fulls)
            del x_fulls

            # Move reps to GPU
            for l in layers: reps[l] = reps[l].to(DEVICE)

            all_results[ds][cs] = {}

            for ps in PROBE_SEEDS:
                torch.manual_seed(ps)
                np.random.seed(ps)

                t0 = time.time()
                res = {'classification':{}, 'regression':{}, 'controls':{}}

                for layer in layers:
                    r = reps[layer]
                    cr={}
                    for t_name in CLS_NAMES: cr[t_name]=train_cls_probe(r, labels[t_name], ncs[t_name])
                    res['classification'][layer]=cr
                    rr={}
                    for t_name in REG_NAMES: rr[t_name]=train_reg_probe(r, labels[t_name])
                    res['regression'][layer]=rr
                    ctr={}
                    for t_name in CTRL_NAMES: ctr[t_name]=train_cls_probe(r, labels[t_name], ncs[t_name])
                    res['controls'][layer]=ctr

                elapsed = time.time()-t0
                vol_norm = res['classification'][layers[-1]]['volatility_q4']
                ctrl = res['controls'][layers[-1]]['control_random']
                P(f"  probe_seed={ps}: vol(norm)={vol_norm:.1f}% ctrl={ctrl:.1f}% ({elapsed:.0f}s)")

                all_results[ds][cs][ps] = res

            # Save intermediate JSON per (ds, ckpt_seed)
            jp = f'./results/itransformer_{ds}_cs{cs}_probing.json'
            with open(jp, 'w') as f:
                json.dump(all_results[ds][cs], f, indent=2, default=str)

            del reps, labels; torch.cuda.empty_cache()

    # =========================================================================
    # Save aggregated CSVs
    # =========================================================================
    save_all_csvs(all_results, datasets)
    print_summary(all_results, datasets)
    P(f"\nTotal time: {time.time()-total_start:.0f}s")


def save_all_csvs(all_results, datasets):
    """Save per-run and aggregated CSV files."""
    os.makedirs('./results', exist_ok=True)

    # --- Per-run classification CSV ---
    with open('./results/itransformer_3x3_classification.csv', 'w') as f:
        f.write('dataset,ckpt_seed,probe_seed,layer,' + ','.join(CLS_NAMES) + '\n')
        for ds in datasets:
            for cs in CKPT_SEEDS:
                if cs not in all_results[ds]: continue
                for ps in PROBE_SEEDS:
                    res = all_results[ds][cs][ps]
                    for layer in res['classification']:
                        vals = [str(res['classification'][layer][t]) for t in CLS_NAMES]
                        f.write(f"{ds},{cs},{ps},{layer},{','.join(vals)}\n")

    # --- Per-run regression CSV ---
    with open('./results/itransformer_3x3_regression.csv', 'w') as f:
        f.write('dataset,ckpt_seed,probe_seed,layer,' + ','.join(REG_NAMES) + '\n')
        for ds in datasets:
            for cs in CKPT_SEEDS:
                if cs not in all_results[ds]: continue
                for ps in PROBE_SEEDS:
                    res = all_results[ds][cs][ps]
                    for layer in res['regression']:
                        vals = [str(res['regression'][layer][t]) for t in REG_NAMES]
                        f.write(f"{ds},{cs},{ps},{layer},{','.join(vals)}\n")

    # --- Per-run controls CSV ---
    with open('./results/itransformer_3x3_controls.csv', 'w') as f:
        f.write('dataset,ckpt_seed,probe_seed,layer,' + ','.join(CTRL_NAMES) + '\n')
        for ds in datasets:
            for cs in CKPT_SEEDS:
                if cs not in all_results[ds]: continue
                for ps in PROBE_SEEDS:
                    res = all_results[ds][cs][ps]
                    for layer in res['controls']:
                        vals = [str(res['controls'][layer][t]) for t in CTRL_NAMES]
                        f.write(f"{ds},{cs},{ps},{layer},{','.join(vals)}\n")

    # --- Aggregated: mean ± std across 9 runs ---
    with open('./results/itransformer_3x3_aggregated.csv', 'w') as f:
        header_parts = []
        for t in CLS_NAMES:
            header_parts += [f'{t}_mean', f'{t}_std']
        for t in CTRL_NAMES:
            header_parts += [f'{t}_mean', f'{t}_std']
        f.write('dataset,layer,' + ','.join(header_parts) + '\n')

        for ds in datasets:
            if not all_results[ds]: continue
            # Get layers from first available result
            first_cs = next(iter(all_results[ds]))
            first_ps = next(iter(all_results[ds][first_cs]))
            layers = list(all_results[ds][first_cs][first_ps]['classification'].keys())

            for layer in layers:
                vals = []
                for t in CLS_NAMES:
                    accs = []
                    for cs in CKPT_SEEDS:
                        if cs not in all_results[ds]: continue
                        for ps in PROBE_SEEDS:
                            accs.append(all_results[ds][cs][ps]['classification'][layer][t])
                    vals += [f'{np.mean(accs):.1f}', f'{np.std(accs):.1f}']
                for t in CTRL_NAMES:
                    accs = []
                    for cs in CKPT_SEEDS:
                        if cs not in all_results[ds]: continue
                        for ps in PROBE_SEEDS:
                            accs.append(all_results[ds][cs][ps]['controls'][layer][t])
                    vals += [f'{np.mean(accs):.1f}', f'{np.std(accs):.1f}']
                f.write(f"{ds},{layer},{','.join(vals)}\n")

    # --- FFN delta aggregated ---
    with open('./results/itransformer_3x3_ffn_delta.csv', 'w') as f:
        f.write('dataset,vol_attn_mean,vol_attn_std,vol_ffn_mean,vol_ffn_std,'
                'de_attn_mean,de_attn_std,de_ffn_mean,de_ffn_std,'
                'se_attn_mean,se_attn_std,se_ffn_mean,se_ffn_std\n')
        for ds in datasets:
            if not all_results[ds]: continue
            deltas = {'vol_attn':[], 'vol_ffn':[], 'de_attn':[], 'de_ffn':[], 'se_attn':[], 'se_ffn':[]}
            for cs in CKPT_SEEDS:
                if cs not in all_results[ds]: continue
                for ps in PROBE_SEEDS:
                    c = all_results[ds][cs][ps]['classification']
                    for task, key in [('volatility_q4','vol'),('diff_energy_q4','de'),('spectral_entropy_q4','se')]:
                        deltas[f'{key}_attn'].append(c['1a_attn'][task] - c['embed'][task])
                        deltas[f'{key}_ffn'].append(c['1b_ffn'][task] - c['1a_attn'][task])
            vals = []
            for k in ['vol_attn','vol_ffn','de_attn','de_ffn','se_attn','se_ffn']:
                vals += [f'{np.mean(deltas[k]):.1f}', f'{np.std(deltas[k]):.1f}']
            f.write(f"{ds},{','.join(vals)}\n")

    P("\nCSVs saved:")
    for fn in ['itransformer_3x3_classification.csv', 'itransformer_3x3_regression.csv',
               'itransformer_3x3_controls.csv', 'itransformer_3x3_aggregated.csv',
               'itransformer_3x3_ffn_delta.csv']:
        P(f"  results/{fn}")


def print_summary(all_results, datasets):
    P(f"\n{'='*80}")
    P("  iTransformer 3×3 Probing Summary (mean ± std over 9 runs)")
    P(f"{'='*80}")

    for ds in datasets:
        if not all_results[ds]: continue
        first_cs = next(iter(all_results[ds]))
        first_ps = next(iter(all_results[ds][first_cs]))
        layers = list(all_results[ds][first_cs][first_ps]['classification'].keys())

        P(f"\n[iTransformer] {ds}")
        P(f"{'Layer':<12} {'Trend':>12} {'Vol':>12} {'DE':>12} {'SE':>12} {'Ctrl':>12}")

        for layer in layers:
            row = [layer]
            for t in ['trend_direction','volatility_q4','diff_energy_q4','spectral_entropy_q4']:
                accs = [all_results[ds][cs][ps]['classification'][layer][t]
                        for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
                row.append(f"{np.mean(accs):.1f}±{np.std(accs):.1f}")
            ctrls = [all_results[ds][cs][ps]['controls'][layer]['control_random']
                     for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
            row.append(f"{np.mean(ctrls):.1f}±{np.std(ctrls):.1f}")
            P(f"{row[0]:<12} {row[1]:>12} {row[2]:>12} {row[3]:>12} {row[4]:>12} {row[5]:>12}")

        # FFN delta
        for task,key in [('volatility_q4','Vol'),('diff_energy_q4','DE'),('spectral_entropy_q4','SE')]:
            attn_d = [all_results[ds][cs][ps]['classification']['1a_attn'][task] -
                      all_results[ds][cs][ps]['classification']['embed'][task]
                      for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
            ffn_d =  [all_results[ds][cs][ps]['classification']['1b_ffn'][task] -
                      all_results[ds][cs][ps]['classification']['1a_attn'][task]
                      for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
            P(f"  L1 {key}: attn {np.mean(attn_d):+.1f}±{np.std(attn_d):.1f}  "
              f"ffn {np.mean(ffn_d):+.1f}±{np.std(ffn_d):.1f}")


if __name__ == '__main__':
    main()
