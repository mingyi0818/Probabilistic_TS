"""
Sensitivity analysis experiment runner with resume capability.
Runs independently and can execute in parallel with main comparison and ablation.
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore')

import config
from models import build_model, count_parameters
from data_loader import create_dataloaders
from train import train_model
from evaluate import evaluate_model

# Use same optimized training settings
config.NUM_EPOCHS = 25
config.PATIENCE = 7
config.BATCH_SIZE = 64
config.NUM_LAYERS = 3

os.makedirs(config.TABLES_DIR, exist_ok=True)
DEVICE = config.DEVICE
print(f"[SENSITIVITY] Device: {DEVICE}")
print(f"[SENSITIVITY] PyTorch: {torch.__version__}")

SENS_CSV = os.path.join(config.TABLES_DIR, 'sensitivity_results.csv')


def build_sensitivity_list():
    experiments = []
    for dataset in config.DATASETS:
        for seed in config.SEEDS:
            for ks in config.SENSITIVITY_RANGES['kernel_size']:
                key = f"{dataset}_96_kernel_{ks}_{seed}"
                experiments.append({
                    '_key': key,
                    'dataset': dataset, 'horizon': 96,
                    'model': 'DE-TSF', 'model_type': 'detsf',
                    'seed': seed, 'param': 'kernel_size', 'value': ks,
                    'model_kwargs': {
                        'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                        'd_ff': 256, 'dropout': 0.1, 'kernel_size': ks,
                        'lambda_reg': 0.01,
                    }
                })
            for lr in config.SENSITIVITY_RANGES['lambda_reg']:
                key = f"{dataset}_96_lambda_{lr}_{seed}"
                experiments.append({
                    '_key': key,
                    'dataset': dataset, 'horizon': 96,
                    'model': 'DE-TSF', 'model_type': 'detsf',
                    'seed': seed, 'param': 'lambda_reg', 'value': lr,
                    'model_kwargs': {
                        'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                        'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                        'lambda_reg': lr,
                    }
                })
            for dm in config.SENSITIVITY_RANGES['d_model']:
                key = f"{dataset}_96_dmodel_{dm}_{seed}"
                experiments.append({
                    '_key': key,
                    'dataset': dataset, 'horizon': 96,
                    'model': 'DE-TSF', 'model_type': 'detsf',
                    'seed': seed, 'param': 'd_model', 'value': dm,
                    'model_kwargs': {
                        'd_model': dm, 'n_heads': 4, 'num_layers': 3,
                        'd_ff': dm * 2, 'dropout': 0.1, 'kernel_size': 7,
                        'lambda_reg': 0.01,
                    }
                })
            for nh in config.SENSITIVITY_RANGES['n_heads']:
                key = f"{dataset}_96_nheads_{nh}_{seed}"
                experiments.append({
                    '_key': key,
                    'dataset': dataset, 'horizon': 96,
                    'model': 'DE-TSF', 'model_type': 'detsf',
                    'seed': seed, 'param': 'n_heads', 'value': nh,
                    'model_kwargs': {
                        'd_model': 128, 'n_heads': nh, 'num_layers': 3,
                        'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                        'lambda_reg': 0.01,
                    }
                })
    return experiments


def run_experiments_with_resume(exp_name, experiment_list, csv_path):
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        completed = set()
        for _, row in existing.iterrows():
            key = f"{row.get('dataset','')}_{row.get('horizon','')}_{row.get('param','')}_{row.get('value','')}_{row.get('seed','')}"
            completed.add(key)
        print(f"  Resuming {exp_name}: {len(completed)} already done")
    else:
        existing = pd.DataFrame()
        completed = set()

    results = []
    for i, exp in enumerate(experiment_list):
        key = exp['_key']
        if key in completed:
            continue

        print(f"  [{i+1}/{len(experiment_list)}] {key} ...", end='', flush=True)
        start = time.time()
        try:
            config.set_seed(exp['seed'])
            train_loader, val_loader, test_loader, scaler, feature_cols = \
                create_dataloaders(exp['dataset'], exp['horizon'])
            c_in = len(feature_cols)
            model = build_model('detsf', config.INPUT_LEN, exp['horizon'], c_in,
                                **exp['model_kwargs']).to(DEVICE)
            is_prob = hasattr(model, 'use_der') and model.use_der
            model_name = f"sens_{key}"
            model, history = train_model(
                model, train_loader, val_loader, model_name=model_name,
                device=DEVICE, is_probabilistic=is_prob
            )
            res = evaluate_model(model, test_loader, scaler, feature_cols,
                                 DEVICE, is_probabilistic=is_prob)
            res.update({k: v for k, v in exp.items() if not k.startswith('_')})
            results.append(res)
            elapsed = time.time() - start
            print(f" MAE={res['MAE']:.3f} ({elapsed:.1f}s)")

            if len(results) % 5 == 0:
                df = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
                df.to_csv(csv_path, index=False)
        except Exception as e:
            print(f" FAILED: {e}")

    if results:
        df = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
        df.to_csv(csv_path, index=False)
    else:
        df = existing
    return df


if __name__ == '__main__':
    experiments = build_sensitivity_list()
    print(f"\n[SENSITIVITY] Total experiments: {len(experiments)}")
    df = run_experiments_with_resume('sensitivity', experiments, SENS_CSV)
    print(f"\n[SENSITIVITY] Done. Saved {len(df)} rows to {SENS_CSV}")
