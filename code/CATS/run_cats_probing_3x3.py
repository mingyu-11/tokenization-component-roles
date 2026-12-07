#!/usr/bin/env python
"""
CATS Probing: 3 ckpt seeds × 3 probe seeds × 9 datasets
Patch-level tasks (K/V embed + Q-side layers).
Collect reps once per (ckpt_seed, dataset), then train probes with 3 seeds.
Usage:
  python run_cats_probing_3x3.py --gpu 0 --datasets ETTm1 ETTm2 ETTh1 ETTh2 Exchange
  python run_cats_probing_3x3.py --gpu 1 --datasets Weather Electricity Solar Traffic
"""

import sys, os, json, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.CATS import Model as CATSModel
from data.data_factory import data_provider

PROBE_STEPS = 30000
PROBE_LR = 1e-3
PROBE_BS = 32768
EVAL_EVERY = 500
MAX_BATCHES = {'ETTm1':200,'ETTm2':200,'ETTh1':200,'ETTh2':200,
               'Weather':200,'Electricity':50,'Solar':100,'Traffic':30,'Exchange':200}

CKPT_SEEDS = [42, 123, 456]
PROBE_SEEDS = [42, 123, 456]
ALL_DATASETS = ['ETTm1','ETTm2','ETTh1','ETTh2','Weather','Electricity','Solar','Traffic','Exchange']

P = lambda msg: print(msg, flush=True)

# =============================================================================
# Dataset configs (matching train_multi_seed.py)
# =============================================================================

CATS_CONFIGS = {
    'ETTm1': dict(data='ETTm1', root_path='./dataset/ETT-small/', data_path='ETTm1.csv',
        dec_in=7, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=128, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h', model_id='ETTm1_96_96'),
    'ETTm2': dict(data='ETTm2', root_path='./dataset/ETT-small/', data_path='ETTm2.csv',
        dec_in=7, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=True, batch_size=128, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h', model_id='ETTm2_96_96'),
    'ETTh1': dict(data='ETTh1', root_path='./dataset/ETT-small/', data_path='ETTh1.csv',
        dec_in=7, patch_len=48, stride=48, QAM_end=0.2,
        query_independence=False, batch_size=256, train_epochs=10,
        patience=10, lradj='type2', pct_start=0.3, freq='h', model_id='ETTh1_96_96'),
    'ETTh2': dict(data='ETTh2', root_path='./dataset/ETT-small/', data_path='ETTh2.csv',
        dec_in=7, patch_len=48, stride=48, QAM_end=0.2,
        query_independence=True, batch_size=256, train_epochs=10,
        patience=10, lradj='type1', pct_start=0.3, freq='h', model_id='ETTh2_96_96'),
    'Weather': dict(data='custom', root_path='./dataset/weather/', data_path='weather.csv',
        dec_in=21, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=64, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h', model_id='weather_96_96'),
    'Electricity': dict(data='custom', root_path='./dataset/electricity/', data_path='electricity.csv',
        dec_in=321, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=32, train_epochs=30,
        patience=10, lradj='TST', pct_start=0.4, freq='h', model_id='ECL_96_96'),
    'Solar': dict(data='custom', root_path='./dataset/solar/', data_path='solar.csv',
        dec_in=137, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=32, train_epochs=30,
        patience=10, lradj='TST', pct_start=0.4, freq='t', model_id='solar_96_96'),
    'Traffic': dict(data='custom', root_path='./dataset/traffic/', data_path='traffic.csv',
        dec_in=862, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=True, batch_size=32, train_epochs=100,
        patience=20, lradj='TST', pct_start=0.3, freq='h', model_id='traffic_96_96'),
    'Exchange': dict(data='custom', root_path='./dataset/exchange_rate/', data_path='exchange_rate.csv',
        dec_in=8, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=128, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h', model_id='exchange_96_96'),
}

def ckpt_dir(ds, seed):
    cfg = CATS_CONFIGS[ds]
    return (f"{cfg['model_id']}_CATS_{cfg['data']}_sl96_pl96_dm256_nh32_dl3_df512"
            f"_qi{cfg['query_independence']}_0_seed{seed}")

LAYERS = ['embed', '1a_cross', '1b_ffn', '2a_cross', '2b_ffn', '3a_cross', '3b_ffn']

# =============================================================================
# Patch-level tasks
# =============================================================================

def _q_labels(values, qs):
    lb = torch.zeros_like(values, dtype=torch.long)
    lb[values>qs[0]]=1; lb[values>qs[1]]=2; lb[values>qs[2]]=3
    return lb

def task_trend_direction(p):
    return (p[:,:,-1]-p[:,:,0] > 0).long(), 2

def task_volatility_q4(p):
    v=p.var(dim=-1); q=torch.quantile(v.float().reshape(-1), torch.tensor([.25,.5,.75]))
    return _q_labels(v, q), 4

def task_diff_energy_q4(p):
    e=(p[:,:,1:]-p[:,:,:-1]).pow(2).mean(-1)
    q=torch.quantile(e.float().reshape(-1), torch.tensor([.25,.5,.75]))
    return _q_labels(e, q), 4

def task_spectral_entropy_q4(p):
    sp=torch.fft.rfft(p, dim=-1).abs().pow(2)+1e-8
    sp=sp/sp.sum(-1,keepdim=True); ent=-(sp*sp.log()).sum(-1)
    q=torch.quantile(ent.float().reshape(-1), torch.tensor([.25,.5,.75]))
    return _q_labels(ent, q), 4

def task_slope_magnitude_q4(p):
    P_=p.shape[-1]; t=torch.arange(P_,dtype=p.dtype,device=p.device).float(); t=t-t.mean()
    sa=((p*t).sum(-1)/(t*t).sum()).abs()
    q=torch.quantile(sa.float().reshape(-1), torch.tensor([.25,.5,.75]))
    return _q_labels(sa, q), 4

def task_dominant_period(p):
    sp=torch.fft.rfft(p, dim=-1).abs(); nf=sp.shape[-1]; bs_=max(nf//4,1)
    bands=[sp[:,:,i*bs_:min((i+1)*bs_,nf)].sum(-1) for i in range(4)]
    return torch.stack(bands,-1).argmax(-1), 4

def task_change_point(p):
    P_=p.shape[-1]; d=(p[:,:,P_//2:].mean(-1)-p[:,:,:P_//2].mean(-1)).abs()
    thr=float(np.quantile(d.float().reshape(-1).numpy(), 0.7))
    return (d>thr).long(), 2

def task_local_global_trend(p):
    ls=p[:,:,-1]-p[:,:,0]; gs=p[:,-1:,-1]-p[:,:1,0]
    return ((ls>0)==(gs.expand_as(ls)>0)).long(), 2

def task_adjacent_similarity(p):
    if p.shape[1]<2: return torch.zeros(p.shape[0],p.shape[1],dtype=torch.long), 2
    c,n=p[:,:-1,:],p[:,1:,:]
    corr=(c*n).sum(-1)/(c.norm(dim=-1)*n.norm(dim=-1)+1e-8)
    med=float(np.median(corr.float().reshape(-1).numpy()))
    return F.pad((corr>med).long(),(0,1),value=0), 2

def task_relative_magnitude(p):
    m=p.mean(-1); return (m>m.mean(-1,keepdim=True)).long(), 2

def task_position_quarter(p):
    N=p.shape[1]; q=(torch.arange(N,device=p.device)*4//N).clamp(max=3)
    return q.unsqueeze(0).expand(p.shape[0],-1), 4

def task_trend_consistency(p):
    signs=(p[:,:,-1]-p[:,:,0]>0).long()
    c=torch.zeros_like(signs)
    if signs.shape[1]>=3:
        c[:,1:-1]=((signs[:,:-2]==signs[:,1:-1])&(signs[:,1:-1]==signs[:,2:])).long()
    return c, 2

def task_reg_variance(p): return p.var(dim=-1)
def task_reg_slope(p): return p[:,:,-1]-p[:,:,0]
def task_reg_next_patch_mean(p):
    t=torch.full_like(p[:,:,0],float('nan'))
    if p.shape[1]>=2: t[:,:-1]=p[:,1:,:].mean(-1)
    return t

def task_control_random(p):
    return torch.randint(0,4,(p.shape[0],p.shape[1]),device=p.device), 4

CLS_TASKS = {'trend_direction':task_trend_direction, 'volatility_q4':task_volatility_q4,
    'diff_energy_q4':task_diff_energy_q4, 'spectral_entropy_q4':task_spectral_entropy_q4,
    'slope_magnitude_q4':task_slope_magnitude_q4, 'dominant_period':task_dominant_period,
    'change_point':task_change_point, 'local_global_trend':task_local_global_trend,
    'adjacent_similarity':task_adjacent_similarity, 'relative_magnitude':task_relative_magnitude,
    'position_quarter':task_position_quarter, 'trend_consistency':task_trend_consistency}
REG_TASKS = {'reg_variance':task_reg_variance, 'reg_slope':task_reg_slope,
    'reg_next_patch_mean':task_reg_next_patch_mean}
CTRL_TASKS = {'control_random':task_control_random}
CLS_NAMES = list(CLS_TASKS.keys())
REG_NAMES = list(REG_TASKS.keys())
CTRL_NAMES = list(CTRL_TASKS.keys())

# =============================================================================
# Probes (best-accuracy tracking, matching iTransformer style)
# =============================================================================

@torch.no_grad()
def _eval_cls(W, b, Xte, yte):
    return (torch.addmm(b.unsqueeze(0), Xte, W.t()).argmax(-1)==yte).float().mean().item()*100

@torch.no_grad()
def _eval_reg(W, b, Xte, yte):
    pred=(Xte@W.t()).squeeze(-1)+b
    return 1-F.mse_loss(pred,yte).item()/(yte.var().item()+1e-8)

def train_cls_probe(reps, labels, nc):
    N=reps.shape[0]; nt=int(N*0.8)
    perm=torch.randperm(N, device=reps.device)
    Xtr,ytr=reps[perm[:nt]].contiguous(),labels[perm[:nt]].contiguous()
    Xte,yte=reps[perm[nt:]].contiguous(),labels[perm[nt:]].contiguous()
    probe=nn.Linear(reps.shape[1],nc,device=reps.device)
    opt=torch.optim.Adam(probe.parameters(),lr=PROBE_LR)
    best=0.0; bs=min(PROBE_BS, nt)
    for step in range(1, PROBE_STEPS+1):
        idx=torch.randint(0,nt,(bs,),device=reps.device)
        loss=F.cross_entropy(probe(Xtr[idx]),ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if step%EVAL_EVERY==0:
            acc=_eval_cls(probe.weight.data,probe.bias.data,Xte,yte)
            best=max(best,acc)
    return round(best,1)

def train_reg_probe(reps, targets):
    valid=~torch.isnan(targets); reps,targets=reps[valid].contiguous(),targets[valid].contiguous()
    N=reps.shape[0]
    if N<20: return float('nan')
    nt=int(N*0.8); perm=torch.randperm(N,device=reps.device)
    Xtr,ytr=reps[perm[:nt]].contiguous(),targets[perm[:nt]].contiguous()
    Xte,yte=reps[perm[nt:]].contiguous(),targets[perm[nt:]].contiguous()
    proj=nn.Linear(reps.shape[1],1,device=reps.device)
    opt=torch.optim.Adam(proj.parameters(),lr=PROBE_LR)
    best=-1e9; bs=min(PROBE_BS, nt)
    for step in range(1, PROBE_STEPS+1):
        idx=torch.randint(0,nt,(bs,),device=reps.device)
        loss=F.mse_loss(proj(Xtr[idx]).squeeze(-1),ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if step%EVAL_EVERY==0:
            r2=_eval_reg(proj.weight.data,proj.bias.data,Xte,yte)
            best=max(best,r2)
    return round(best,4)

# =============================================================================
# Model & Data
# =============================================================================

def make_args(ds, gpu=0):
    cfg = CATS_CONFIGS[ds]
    return argparse.Namespace(
        is_training=0, model_id=cfg['model_id'], model='CATS',
        data=cfg['data'], root_path=cfg['root_path'], data_path=cfg['data_path'],
        features='M', target='OT', freq=cfg['freq'],
        checkpoints='./checkpoints_3seeds/', inverse=False, ratios='0.7,0.1,0.2',
        seq_len=96, label_len=48, pred_len=96,
        dec_in=cfg['dec_in'], d_model=256, n_heads=32, e_layers=0, d_layers=3, d_ff=512,
        dropout=0.2, embed='timeF', use_norm=1,
        num_workers=4, itr=1, train_epochs=cfg['train_epochs'],
        batch_size=cfg['batch_size'], patience=cfg['patience'],
        learning_rate=0.001, des='Exp', loss='MSE', lradj=cfg['lradj'],
        use_amp=False, pct_start=cfg['pct_start'],
        use_gpu=True, gpu=gpu, use_multi_gpu=False, devices='0,1,2,3', test_flop=False,
        QAM_start=0.1, QAM_end=cfg['QAM_end'],
        patch_len=cfg['patch_len'], stride=cfg['stride'],
        padding_patch='end', query_independence=cfg['query_independence'], store_attn=False)

def load_model(ds, ckpt_path, device):
    gpu = int(str(device).split(':')[-1])
    args = make_args(ds, gpu)
    model = CATSModel(args).float()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval().to(device)
    return model, args

def setup_hooks(model):
    outs={}; hooks=[]
    def hook(name):
        def fn(m,inp,out): outs[name]=(out[0] if isinstance(out,tuple) else out).detach()
        return fn
    backbone = model.model.backbone
    hooks.append(backbone.dropout.register_forward_hook(hook('embed')))
    for i,layer in enumerate(backbone.decoder.layers):
        hooks.append(layer.norm_attn.register_forward_hook(hook(f'{i+1}a_cross')))
        hooks.append(layer.norm_ffn.register_forward_hook(hook(f'{i+1}b_ffn')))
    return outs, hooks

def collect(model, args, hook_outs, device, max_batches):
    """Collect K/V embed reps + Q-side reps, plus input/future patches for labels."""
    from data.data_factory import data_provider
    test_data, test_loader = data_provider(args, 'test')

    patch_len = args.patch_len
    stride = args.stride
    pred_len = args.pred_len

    layer_reps = {l:[] for l in LAYERS}
    all_input_patches = []
    all_future_patches = []

    with torch.no_grad():
        for bi, (bx, by, bxm, bym) in enumerate(test_loader):
            if bi >= max_batches: break
            bx = bx.float().to(device)
            model(bx)

            # Input patches (normalized, same as model)
            x_perm = bx.cpu().permute(0,2,1)
            mean = x_perm.mean(2, keepdim=True)
            std = torch.sqrt(x_perm.var(dim=2, keepdim=True, unbiased=False)+1e-5)
            x_norm = (x_perm - mean) / std
            x_padded = F.pad(x_norm, (0, stride))
            inp_p = x_padded.unfold(-1, patch_len, stride)
            all_input_patches.append(inp_p.reshape(-1, inp_p.shape[2], inp_p.shape[3]))

            # Future patches
            y_target = by[:, -pred_len:, :].float().permute(0,2,1)
            y_norm = (y_target - mean) / std
            fut_p = y_norm.unfold(-1, patch_len, patch_len)
            all_future_patches.append(fut_p.reshape(-1, fut_p.shape[2], fut_p.shape[3]))

            for l in LAYERS:
                layer_reps[l].append(hook_outs[l].cpu())

    inp_3d = torch.cat(all_input_patches, 0)
    fut_3d = torch.cat(all_future_patches, 0)

    reps = {}
    for l in LAYERS:
        reps[l] = torch.cat(layer_reps[l], 0)

    # Align sizes
    if 'embed' in reps:
        mn = min(inp_3d.shape[0], reps['embed'].shape[0])
        inp_3d = inp_3d[:mn]; reps['embed'] = reps['embed'][:mn]

    q_layers = [l for l in LAYERS if l != 'embed']
    if q_layers:
        mn = fut_3d.shape[0]
        for l in q_layers: mn = min(mn, reps[l].shape[0])
        fut_3d = fut_3d[:mn]
        for l in q_layers: reps[l] = reps[l][:mn]

    return reps, inp_3d, fut_3d

def compute_labels(patches, device):
    """Compute all task labels from patches [N, n_patches, patch_len]."""
    p = patches
    labels = {}; ncs = {}
    for name, fn in CLS_TASKS.items():
        lb, nc = fn(p); labels[name] = lb.reshape(-1); ncs[name] = nc
    for name, fn in REG_TASKS.items():
        labels[name] = fn(p).reshape(-1)
    torch.manual_seed(9999)  # fixed seed for control_random
    for name, fn in CTRL_TASKS.items():
        lb, nc = fn(p); labels[name] = lb.reshape(-1); ncs[name] = nc
    # Move to device
    for k in labels: labels[k] = labels[k].to(device)
    return labels, ncs

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS)
    cli = parser.parse_args()

    device = torch.device(f'cuda:{cli.gpu}')
    datasets = cli.datasets
    os.makedirs('./results', exist_ok=True)

    P(f"CATS 3×3 Probing | GPU={cli.gpu} | Datasets={datasets}")
    P(f"PROBE_STEPS={PROBE_STEPS}, PROBE_BS={PROBE_BS}, EVAL_EVERY={EVAL_EVERY}")

    all_results = {}
    total_start = time.time()

    for ds in datasets:
        all_results[ds] = {}

        for cs in CKPT_SEEDS:
            ckpt_path = os.path.join('./checkpoints_3seeds', ckpt_dir(ds, cs), 'checkpoint.pth')
            if not os.path.exists(ckpt_path):
                P(f"  WARNING: {ckpt_path} not found, skipping")
                continue

            P(f"\n{'='*60}")
            P(f"  {ds} | ckpt_seed={cs}")
            P(f"{'='*60}")

            model, args = load_model(ds, ckpt_path, device)
            hook_outs, hooks = setup_hooks(model)
            max_b = MAX_BATCHES.get(ds, 100)
            reps, inp_3d, fut_3d = collect(model, args, hook_outs, device, max_b)
            for h in hooks: h.remove()
            del model; torch.cuda.empty_cache()

            n_kv = inp_3d.shape[0]
            n_q = fut_3d.shape[0]
            P(f"  K/V samples={n_kv}, Q samples={n_q}, d_model=256")

            # Compute labels: embed uses input patches, Q-side uses future patches
            embed_labels, embed_ncs = compute_labels(inp_3d, device)
            q_labels, q_ncs = compute_labels(fut_3d, device)
            del inp_3d, fut_3d

            # Move reps to GPU
            for l in LAYERS: reps[l] = reps[l].reshape(-1, 256).to(device)

            all_results[ds][cs] = {}

            for ps in PROBE_SEEDS:
                torch.manual_seed(ps); np.random.seed(ps)
                t0 = time.time()
                res = {'classification':{}, 'regression':{}, 'controls':{}}

                for layer in LAYERS:
                    r = reps[layer]
                    is_embed = (layer == 'embed')
                    labels = embed_labels if is_embed else q_labels
                    ncs = embed_ncs if is_embed else q_ncs

                    mn = min(r.shape[0], labels[CLS_NAMES[0]].shape[0])
                    r_cut = r[:mn]

                    cr = {}
                    for t_name in CLS_NAMES:
                        cr[t_name] = train_cls_probe(r_cut, labels[t_name][:mn], ncs[t_name])
                    res['classification'][layer] = cr

                    rr = {}
                    for t_name in REG_NAMES:
                        rr[t_name] = train_reg_probe(r_cut, labels[t_name][:mn])
                    res['regression'][layer] = rr

                    ctr = {}
                    for t_name in CTRL_NAMES:
                        ctr[t_name] = train_cls_probe(r_cut, labels[t_name][:mn], ncs[t_name])
                    res['controls'][layer] = ctr

                elapsed = time.time()-t0
                vol = res['classification']['3b_ffn']['volatility_q4']
                ctrl = res['controls']['3b_ffn']['control_random']
                P(f"  probe_seed={ps}: vol(3b_ffn)={vol:.1f}% ctrl={ctrl:.1f}% ({elapsed:.0f}s)")

                all_results[ds][cs][ps] = res

            # Save intermediate JSON
            jp = f'./results/cats_{ds}_cs{cs}_probing_3x3.json'
            with open(jp, 'w') as f:
                json.dump(all_results[ds][cs], f, indent=2, default=str)

            del reps, embed_labels, q_labels; torch.cuda.empty_cache()

    save_all_csvs(all_results, datasets)
    print_summary(all_results, datasets)
    P(f"\nTotal time: {time.time()-total_start:.0f}s")


def save_all_csvs(all_results, datasets):
    os.makedirs('./results', exist_ok=True)

    # Per-run classification
    with open('./results/cats_3x3_classification.csv', 'a') as f:
        if f.tell() == 0:
            f.write('dataset,ckpt_seed,probe_seed,layer,side,' + ','.join(CLS_NAMES) + '\n')
        for ds in datasets:
            for cs in CKPT_SEEDS:
                if cs not in all_results.get(ds,{}): continue
                for ps in PROBE_SEEDS:
                    res = all_results[ds][cs][ps]
                    for layer in LAYERS:
                        side = 'kv' if layer=='embed' else 'q'
                        vals = [str(res['classification'][layer][t]) for t in CLS_NAMES]
                        f.write(f"{ds},{cs},{ps},{layer},{side},{','.join(vals)}\n")

    # Per-run regression
    with open('./results/cats_3x3_regression.csv', 'a') as f:
        if f.tell() == 0:
            f.write('dataset,ckpt_seed,probe_seed,layer,side,' + ','.join(REG_NAMES) + '\n')
        for ds in datasets:
            for cs in CKPT_SEEDS:
                if cs not in all_results.get(ds,{}): continue
                for ps in PROBE_SEEDS:
                    res = all_results[ds][cs][ps]
                    for layer in LAYERS:
                        side = 'kv' if layer=='embed' else 'q'
                        vals = [str(res['regression'][layer][t]) for t in REG_NAMES]
                        f.write(f"{ds},{cs},{ps},{layer},{side},{','.join(vals)}\n")

    # Per-run controls
    with open('./results/cats_3x3_controls.csv', 'a') as f:
        if f.tell() == 0:
            f.write('dataset,ckpt_seed,probe_seed,layer,' + ','.join(CTRL_NAMES) + '\n')
        for ds in datasets:
            for cs in CKPT_SEEDS:
                if cs not in all_results.get(ds,{}): continue
                for ps in PROBE_SEEDS:
                    res = all_results[ds][cs][ps]
                    for layer in LAYERS:
                        vals = [str(res['controls'][layer][t]) for t in CTRL_NAMES]
                        f.write(f"{ds},{cs},{ps},{layer},{','.join(vals)}\n")

    # Aggregated (mean ± std across 9 runs)
    with open('./results/cats_3x3_aggregated.csv', 'a') as f:
        if f.tell() == 0:
            parts = []
            for t in CLS_NAMES: parts += [f'{t}_mean', f'{t}_std']
            for t in CTRL_NAMES: parts += [f'{t}_mean', f'{t}_std']
            f.write('dataset,layer,side,' + ','.join(parts) + '\n')
        for ds in datasets:
            if not all_results.get(ds): continue
            for layer in LAYERS:
                side = 'kv' if layer=='embed' else 'q'
                vals = []
                for t in CLS_NAMES:
                    accs = [all_results[ds][cs][ps]['classification'][layer][t]
                            for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
                    vals += [f'{np.mean(accs):.1f}', f'{np.std(accs):.1f}']
                for t in CTRL_NAMES:
                    accs = [all_results[ds][cs][ps]['controls'][layer][t]
                            for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
                    vals += [f'{np.mean(accs):.1f}', f'{np.std(accs):.1f}']
                f.write(f"{ds},{layer},{side},{','.join(vals)}\n")

    # FFN delta
    with open('./results/cats_3x3_ffn_delta.csv', 'a') as f:
        if f.tell() == 0:
            f.write('dataset,vol_cross_mean,vol_cross_std,vol_ffn_mean,vol_ffn_std,'
                    'de_cross_mean,de_cross_std,de_ffn_mean,de_ffn_std,'
                    'se_cross_mean,se_cross_std,se_ffn_mean,se_ffn_std\n')
        for ds in datasets:
            if not all_results.get(ds): continue
            deltas = {'vol_cross':[],'vol_ffn':[],'de_cross':[],'de_ffn':[],'se_cross':[],'se_ffn':[]}
            for cs in CKPT_SEEDS:
                if cs not in all_results[ds]: continue
                for ps in PROBE_SEEDS:
                    c = all_results[ds][cs][ps]['classification']
                    for task, key in [('volatility_q4','vol'),('diff_energy_q4','de'),('spectral_entropy_q4','se')]:
                        # L1: 0 (dummy start) → 1a_cross → 1b_ffn
                        deltas[f'{key}_cross'].append(c['1a_cross'][task])
                        deltas[f'{key}_ffn'].append(c['1b_ffn'][task] - c['1a_cross'][task])
            vals = []
            for k in ['vol_cross','vol_ffn','de_cross','de_ffn','se_cross','se_ffn']:
                vals += [f'{np.mean(deltas[k]):.1f}', f'{np.std(deltas[k]):.1f}']
            f.write(f"{ds},{','.join(vals)}\n")

    P("\nCSVs saved to results/cats_3x3_*.csv")


def print_summary(all_results, datasets):
    P(f"\n{'='*80}")
    P("  CATS 3×3 Probing Summary (mean ± std over 9 runs)")
    P(f"{'='*80}")

    for ds in datasets:
        if not all_results.get(ds): continue
        P(f"\n[CATS] {ds}")
        P(f"{'Layer':<12} {'Side':>4} {'Trend':>12} {'Vol':>12} {'DE':>12} {'SE':>12} {'Ctrl':>12}")
        for layer in LAYERS:
            side = 'kv' if layer=='embed' else 'q'
            row = [layer, side]
            for t in ['trend_direction','volatility_q4','diff_energy_q4','spectral_entropy_q4']:
                accs = [all_results[ds][cs][ps]['classification'][layer][t]
                        for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
                row.append(f"{np.mean(accs):.1f}±{np.std(accs):.1f}")
            ctrls = [all_results[ds][cs][ps]['controls'][layer]['control_random']
                     for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
            row.append(f"{np.mean(ctrls):.1f}±{np.std(ctrls):.1f}")
            P(f"{row[0]:<12} {row[1]:>4} {row[2]:>12} {row[3]:>12} {row[4]:>12} {row[5]:>12} {row[6]:>12}")

        for task,key in [('volatility_q4','Vol'),('diff_energy_q4','DE'),('spectral_entropy_q4','SE')]:
            cross_d = [all_results[ds][cs][ps]['classification']['1a_cross'][task]
                       for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
            ffn_d = [all_results[ds][cs][ps]['classification']['1b_ffn'][task] -
                     all_results[ds][cs][ps]['classification']['1a_cross'][task]
                     for cs in CKPT_SEEDS if cs in all_results[ds] for ps in PROBE_SEEDS]
            P(f"  L1 {key}: cross {np.mean(cross_d):.1f}±{np.std(cross_d):.1f}  "
              f"ffn {np.mean(ffn_d):+.1f}±{np.std(ffn_d):.1f}")


if __name__ == '__main__':
    main()
