#!/usr/bin/env python
"""
Train PatchTST with 3 seeds (42, 123, 456) per dataset.

Writes the checkpoints that run_patchtst_probing_3x3.py reads,
./checkpoints/<dataset>_s<seed>_336_96_.../checkpoint.pth; an existing checkpoint is kept.

Usage:
  python train_multi_seed.py --datasets ETTm1 ETTh1 --gpu 0
"""

import argparse
import os
import random
import time

import numpy as np
import torch

from probing_common import ALL_DATASETS, DATASET_CONFIGS, Exp_Main, get_setting, make_args, prepare_all_datasets

SEEDS = [42, 123, 456]


def train_one(dataset, seed, data_root, gpu):
    """Train one model; its test MSE is printed and appended to result.txt."""
    args = make_args(dataset, data_root, seed, gpu)
    setting = get_setting(args)
    ckpt_path = os.path.join(args.checkpoints, setting, 'checkpoint.pth')
    print(f"\n--- {dataset}, seed {seed} ---")
    if os.path.exists(ckpt_path):
        print(f"  Already trained: {ckpt_path}")
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    exp = Exp_Main(args)
    t0 = time.time()
    exp.train(setting)
    print(f"  Training done in {(time.time() - t0) / 60:.1f} min")
    exp.test(setting)


def main():
    parser = argparse.ArgumentParser(description='PatchTST training, 3 seeds per dataset')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS, choices=ALL_DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--data_src', default=os.environ.get('TS_DATA_SRC', './dataset/forecasting'),
                        help='Folder with the long-format CSVs')
    parser.add_argument('--data_root', default='./dataset/', help='Folder for the wide-format CSVs')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    prepare_all_datasets(args.data_src, args.data_root, args.datasets)
    for dataset in args.datasets:
        data_path = os.path.join(args.data_root, DATASET_CONFIGS[dataset]['data_path'])
        if not os.path.exists(data_path):
            print(f"\nSkipping {dataset}: {data_path} not found")
            continue
        for seed in args.seeds:
            train_one(dataset, seed, args.data_root, args.gpu)


if __name__ == '__main__':
    main()
