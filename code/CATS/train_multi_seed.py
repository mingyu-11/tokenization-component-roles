#!/usr/bin/env python3
"""
CATS Multi-Seed Training: 3 seeds × 9 datasets
Seeds: 42, 123, 456
Datasets: ETTm1, ETTm2, ETTh1, ETTh2, Weather, Electricity, Traffic, Exchange (the 8 main datasets)
and Solar

Checkpoints saved to: ./checkpoints/{setting}_seed{seed}/checkpoint.pth
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

CATS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CATS_ROOT))

from exp.exp_main import Exp_Main

# =========================================================================
# Configs (pred_len=96): the upstream *_96_input.sh settings; Exchange and Solar have no upstream script
# =========================================================================
CONFIGS = {
    'ETTm1': dict(
        data='ETTm1', root_path='./dataset/ETT-small/', data_path='ETTm1.csv',
        dec_in=7, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=128, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h',
        model_id='ETTm1_96_96',
    ),
    'ETTm2': dict(
        data='ETTm2', root_path='./dataset/ETT-small/', data_path='ETTm2.csv',
        dec_in=7, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=True, batch_size=128, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h',
        model_id='ETTm2_96_96',
    ),
    'ETTh1': dict(
        data='ETTh1', root_path='./dataset/ETT-small/', data_path='ETTh1.csv',
        dec_in=7, patch_len=48, stride=48, QAM_end=0.2,
        query_independence=False, batch_size=256, train_epochs=10,
        patience=10, lradj='type2', pct_start=0.3, freq='h',
        model_id='ETTh1_96_96',
    ),
    'ETTh2': dict(
        data='ETTh2', root_path='./dataset/ETT-small/', data_path='ETTh2.csv',
        dec_in=7, patch_len=48, stride=48, QAM_end=0.2,
        query_independence=True, batch_size=256, train_epochs=10,
        patience=10, lradj='type1', pct_start=0.3, freq='h',
        model_id='ETTh2_96_96',
    ),
    'Weather': dict(
        data='custom', root_path='./dataset/weather/', data_path='weather.csv',
        dec_in=21, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=64, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h',
        model_id='weather_96_96',
    ),
    'Electricity': dict(
        data='custom', root_path='./dataset/electricity/', data_path='electricity.csv',
        dec_in=321, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=32, train_epochs=30,
        patience=10, lradj='TST', pct_start=0.4, freq='h',
        model_id='ECL_96_96',
    ),
    'Traffic': dict(
        data='custom', root_path='./dataset/traffic/', data_path='traffic.csv',
        dec_in=862, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=True, batch_size=32, train_epochs=100,
        patience=20, lradj='TST', pct_start=0.3, freq='h',
        model_id='traffic_96_96',
    ),
    'Solar': dict(
        data='custom', root_path='./dataset/solar/', data_path='solar.csv',
        dec_in=137, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=32, train_epochs=30,
        patience=10, lradj='TST', pct_start=0.4, freq='t',
        model_id='solar_96_96',
    ),
    'Exchange': dict(
        data='custom', root_path='./dataset/exchange_rate/', data_path='exchange_rate.csv',
        dec_in=8, patch_len=24, stride=24, QAM_end=0.2,
        query_independence=False, batch_size=128, train_epochs=30,
        patience=10, lradj='type2', pct_start=0.3, freq='h',
        model_id='exchange_96_96',
    ),
}

DATASETS = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Weather', 'Electricity', 'Traffic', 'Solar', 'Exchange']
SEEDS = [42, 123, 456]


def make_args(dataset_name, seed, gpu=0):
    cfg = CONFIGS[dataset_name]
    args = argparse.Namespace(
        is_training=1,
        model_id=cfg['model_id'],
        model='CATS',
        data=cfg['data'],
        root_path=cfg['root_path'],
        data_path=cfg['data_path'],
        features='M',
        target='OT',
        freq=cfg['freq'],
        checkpoints='./checkpoints/',
        inverse=False,
        ratios='0.7,0.1,0.2',
        seq_len=96,
        label_len=48,
        pred_len=96,
        dec_in=cfg['dec_in'],
        d_model=256,
        n_heads=32,
        e_layers=0,
        d_layers=3,
        d_ff=512,
        dropout=0.2,
        embed='timeF',
        use_norm=1,
        num_workers=4,
        itr=1,
        train_epochs=cfg['train_epochs'],
        batch_size=cfg['batch_size'],
        patience=cfg['patience'],
        learning_rate=0.001,
        des='Exp',
        loss='MSE',
        lradj=cfg['lradj'],
        use_amp=False,
        pct_start=cfg['pct_start'],
        use_gpu=True,
        gpu=gpu,
        use_multi_gpu=False,
        devices='0,1,2,3',
        test_flop=False,
        QAM_start=0.1,
        QAM_end=cfg['QAM_end'],
        patch_len=cfg['patch_len'],
        stride=cfg['stride'],
        padding_patch='end',
        query_independence=cfg['query_independence'],
        store_attn=False,
    )
    args.use_gpu = torch.cuda.is_available()
    return args


def get_setting(args, seed):
    """Setting name with seed suffix."""
    base = '{}_{}_{}_sl{}_pl{}_dm{}_nh{}_dl{}_df{}_qi{}_{}'.format(
        args.model_id, args.model, args.data,
        args.seq_len, args.pred_len, args.d_model,
        args.n_heads, args.d_layers, args.d_ff,
        args.query_independence, 0)
    return f'{base}_seed{seed}'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(dataset_name, seed, device='cuda:0'):
    gpu_id = int(device.split(':')[-1]) if ':' in device else 0
    args = make_args(dataset_name, seed, gpu=gpu_id)
    setting = get_setting(args, seed)

    ckpt_path = os.path.join(args.checkpoints, setting, 'checkpoint.pth')
    if os.path.exists(ckpt_path):
        print(f'  [SKIP] Already exists: {ckpt_path}')
        return ckpt_path

    print(f'  Setting seed={seed}')
    set_seed(seed)

    exp = Exp_Main(args)

    print(f'  Training: {setting}')
    t0 = time.time()
    exp.train(setting)
    elapsed = time.time() - t0
    print(f'  Training done in {elapsed:.1f}s')

    print(f'  Testing...')
    mse = exp.test(setting)
    print(f'  Test MSE: {mse:.6f}')

    torch.cuda.empty_cache()
    del exp
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description='CATS Multi-Seed Training')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--datasets', nargs='+', default=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    cli_args = parser.parse_args()

    total = len(cli_args.seeds) * len(cli_args.datasets)
    print(f'CATS Multi-Seed Training')
    print(f'  Seeds: {cli_args.seeds}')
    print(f'  Datasets: {cli_args.datasets}')
    print(f'  Total: {total} runs')
    print(f'  Device: {cli_args.device}')
    print()

    started, failed = 0, []
    for seed in cli_args.seeds:
        for ds in cli_args.datasets:
            started += 1
            print(f'\n{"="*60}')
            print(f'  [{started}/{total}] {ds} seed={seed}')
            print(f'{"="*60}')
            try:
                train_one(ds, seed, cli_args.device)
            except Exception as e:
                failed.append(f'{ds} seed={seed}')
                print(f'  ERROR: {e}')
                import traceback
                traceback.print_exc()

    print(f'\n{"="*60}')
    print(f'  {total - len(failed)}/{total} runs completed.')
    if failed:
        print(f'  Failed: {failed}')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
