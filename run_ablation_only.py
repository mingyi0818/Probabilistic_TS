"""
Ablation experiment runner with resume capability.
Runs independently and can execute in parallel with main comparison.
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
print(f"[ABLATION] Device: {DEVICE}")
print(f"[ABLATION] PyTorch: {torch.__version__}")

ABLATION_CSV = os.path.join(config.TABLES_DIR, 'ablation_results.csv')

ABLATION_CONFIGS = {
    'DE-TSF (full)': {},
    'w/o Decomposition': {'use_decomp': False, 'use_trend': True, 'use_season': True, 'use_der': True},
    'w/o Trend Branch': {'use_decomp': True, 'use_trend': False, 'use_season': True, 'use_der': True},
    'w/o Season Branch': {'use_decomp': True, 'use_trend': True, 'use_season': False, 'use_der': True},
    'w/o DER Head': {'use_decomp': True, 'use_trend': True, 'use_season': True, 'use_der': False},
    'w/o Reg Loss': {'use_decomp': True, 'use_trend': True, 'use_season': True, 'use_der': True, 'lambda_reg': 0.0},
}


def build_ablation_list():
    experiments = []
    for dataset in config.DATASETS:
        for horizon in config.PREDICTION_HORIZONS:
            for abl_name, abl_kwargs in ABLATION_CONFIGS.items():
                for seed in config.SEEDS:
                    kwargs = {
                        'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                        'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                        'lambda_reg': 0.01,
                    }
                    kwargs.update(abl_kwargs)
                    key = f"{dataset}_{horizon}_{abl_name.replace(' ', '_').replace('/', '_')}_{seed}"
                    experiments.append({
                        '_key': key,
                        'dataset': dataset, 'horizon': horizon,
                        'model': abl_name, 'model_type': 'detsf',
                        'seed': seed, 'model_kwargs': kwargs
                    })
    return experiments


def run_experiments_with_resume(exp_name, experiment_list, csv_path):
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        completed = set()
        for _, row in existing.iterrows():
            key = f"{row.get('dataset','')}_{row.get('horizon','')}_{row.get('model','').replace(' ', '_').replace('/', '_')}_{row.get('seed','')}"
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
            model_name = f"abl_{key}"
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
    experiments = build_ablation_list()
    print(f"\n[ABLATION] Total experiments: {len(experiments)}")
    df = run_experiments_with_resume('ablation', experiments, ABLATION_CSV)
    print(f"\n[ABLATION] Done. Saved {len(df)} rows to {ABLATION_CSV}")
