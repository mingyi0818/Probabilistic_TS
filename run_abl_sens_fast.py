"""
Fast ablation + sensitivity runner for ETTh1 only.
Runs sequentially to avoid CUDA contention with main comparison process.
Uses standard model config for valid ablation results.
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

# Same optimized training settings as main
config.NUM_EPOCHS = 25
config.PATIENCE = 7
config.BATCH_SIZE = 64
config.NUM_LAYERS = 3

os.makedirs(config.TABLES_DIR, exist_ok=True)
DEVICE = config.DEVICE
print(f"[ABL+SENS] Device: {DEVICE}")
print(f"[ABL+SENS] PyTorch: {torch.__version__}")

ABL_CSV = os.path.join(config.TABLES_DIR, 'ablation_results.csv')
SENS_CSV = os.path.join(config.TABLES_DIR, 'sensitivity_results.csv')

ABLATION_CONFIGS = {
    'DE-TSF (full)': {},
    'w/o Decomposition': {'use_decomp': False, 'use_trend': True, 'use_season': True, 'use_der': True},
    'w/o Trend Branch': {'use_decomp': True, 'use_trend': False, 'use_season': True, 'use_der': True},
    'w/o Season Branch': {'use_decomp': True, 'use_trend': True, 'use_season': False, 'use_der': True},
    'w/o DER Head': {'use_decomp': True, 'use_trend': True, 'use_season': True, 'use_der': False},
    'w/o Reg Loss': {'use_decomp': True, 'use_trend': True, 'use_season': True, 'use_der': True, 'lambda_reg': 0.0},
}


def run_single(exp, csv_path, completed):
    key = exp['_key']
    if key in completed:
        return None, key

    config.set_seed(exp['seed'])
    train_loader, val_loader, test_loader, scaler, feature_cols = \
        create_dataloaders(exp['dataset'], exp['horizon'])
    c_in = len(feature_cols)
    model = build_model(exp['model_type'], config.INPUT_LEN, exp['horizon'], c_in,
                        **exp['model_kwargs']).to(DEVICE)
    is_prob = hasattr(model, 'use_der') and model.use_der
    model_name = f"fast_{key}"
    model, history = train_model(
        model, train_loader, val_loader, model_name=model_name,
        device=DEVICE, is_probabilistic=is_prob
    )
    res = evaluate_model(model, test_loader, scaler, feature_cols,
                         DEVICE, is_probabilistic=is_prob)
    res.update({k: v for k, v in exp.items() if not k.startswith('_')})
    return res, key


def load_completed(csv_path, key_fn):
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        completed = set()
        for _, row in existing.iterrows():
            completed.add(key_fn(row))
        return existing, completed
    return pd.DataFrame(), set()


# =============================================================================
# Ablation
# =============================================================================
print("\n=== ABLATION STUDY (ETTh1 only) ===")
abl_experiments = []
for horizon in config.PREDICTION_HORIZONS:
    for abl_name, abl_kwargs in ABLATION_CONFIGS.items():
        for seed in config.SEEDS:
            kwargs = {
                'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                'lambda_reg': 0.01,
            }
            kwargs.update(abl_kwargs)
            key = f"ETTh1_{horizon}_{abl_name.replace(' ', '_').replace('/', '_')}_{seed}"
            abl_experiments.append({
                '_key': key,
                'dataset': 'ETTh1', 'horizon': horizon,
                'model': abl_name, 'model_type': 'detsf',
                'seed': seed, 'model_kwargs': kwargs
            })

existing_abl, completed_abl = load_completed(ABL_CSV, lambda r: f"{r.get('dataset','')}_{r.get('horizon','')}_{r.get('model','').replace(' ', '_').replace('/', '_')}_{r.get('seed','')}")
print(f"  Total: {len(abl_experiments)}, Already done: {len(completed_abl)}")

abl_results = []
for i, exp in enumerate(abl_experiments):
    print(f"  [{i+1}/{len(abl_experiments)}] {exp['_key']} ...", end='', flush=True)
    start = time.time()
    try:
        res, key = run_single(exp, ABL_CSV, completed_abl)
        if res is not None:
            abl_results.append(res)
            elapsed = time.time() - start
            print(f" MAE={res['MAE']:.3f} ({elapsed:.1f}s)")
            if len(abl_results) % 5 == 0:
                df = pd.concat([existing_abl, pd.DataFrame(abl_results)], ignore_index=True)
                df.to_csv(ABL_CSV, index=False)
        else:
            print(" SKIPPED")
    except Exception as e:
        print(f" FAILED: {e}")

if abl_results:
    df = pd.concat([existing_abl, pd.DataFrame(abl_results)], ignore_index=True)
    df.to_csv(ABL_CSV, index=False)
print(f"  Ablation saved to {ABL_CSV}")


# =============================================================================
# Sensitivity
# =============================================================================
print("\n=== SENSITIVITY ANALYSIS (ETTh1 only) ===")
sens_experiments = []
for seed in config.SEEDS:
    for ks in config.SENSITIVITY_RANGES['kernel_size']:
        key = f"ETTh1_96_kernel_{ks}_{seed}"
        sens_experiments.append({
            '_key': key, 'dataset': 'ETTh1', 'horizon': 96,
            'model': 'DE-TSF', 'model_type': 'detsf',
            'seed': seed, 'param': 'kernel_size', 'value': ks,
            'model_kwargs': {
                'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                'd_ff': 256, 'dropout': 0.1, 'kernel_size': ks, 'lambda_reg': 0.01,
            }
        })
    for lr in config.SENSITIVITY_RANGES['lambda_reg']:
        key = f"ETTh1_96_lambda_{lr}_{seed}"
        sens_experiments.append({
            '_key': key, 'dataset': 'ETTh1', 'horizon': 96,
            'model': 'DE-TSF', 'model_type': 'detsf',
            'seed': seed, 'param': 'lambda_reg', 'value': lr,
            'model_kwargs': {
                'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7, 'lambda_reg': lr,
            }
        })
    for dm in config.SENSITIVITY_RANGES['d_model']:
        key = f"ETTh1_96_dmodel_{dm}_{seed}"
        sens_experiments.append({
            '_key': key, 'dataset': 'ETTh1', 'horizon': 96,
            'model': 'DE-TSF', 'model_type': 'detsf',
            'seed': seed, 'param': 'd_model', 'value': dm,
            'model_kwargs': {
                'd_model': dm, 'n_heads': 4, 'num_layers': 3,
                'd_ff': dm * 2, 'dropout': 0.1, 'kernel_size': 7, 'lambda_reg': 0.01,
            }
        })
    for nh in config.SENSITIVITY_RANGES['n_heads']:
        key = f"ETTh1_96_nheads_{nh}_{seed}"
        sens_experiments.append({
            '_key': key, 'dataset': 'ETTh1', 'horizon': 96,
            'model': 'DE-TSF', 'model_type': 'detsf',
            'seed': seed, 'param': 'n_heads', 'value': nh,
            'model_kwargs': {
                'd_model': 128, 'n_heads': nh, 'num_layers': 3,
                'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7, 'lambda_reg': 0.01,
            }
        })

existing_sens, completed_sens = load_completed(SENS_CSV, lambda r: f"{r.get('dataset','')}_{r.get('horizon','')}_{r.get('param','')}_{r.get('value','')}_{r.get('seed','')}")
print(f"  Total: {len(sens_experiments)}, Already done: {len(completed_sens)}")

sens_results = []
for i, exp in enumerate(sens_experiments):
    print(f"  [{i+1}/{len(sens_experiments)}] {exp['_key']} ...", end='', flush=True)
    start = time.time()
    try:
        res, key = run_single(exp, SENS_CSV, completed_sens)
        if res is not None:
            sens_results.append(res)
            elapsed = time.time() - start
            print(f" MAE={res['MAE']:.3f} ({elapsed:.1f}s)")
            if len(sens_results) % 5 == 0:
                df = pd.concat([existing_sens, pd.DataFrame(sens_results)], ignore_index=True)
                df.to_csv(SENS_CSV, index=False)
        else:
            print(" SKIPPED")
    except Exception as e:
        print(f" FAILED: {e}")

if sens_results:
    df = pd.concat([existing_sens, pd.DataFrame(sens_results)], ignore_index=True)
    df.to_csv(SENS_CSV, index=False)
print(f"  Sensitivity saved to {SENS_CSV}")

print("\n[ABL+SENS] All done!")
