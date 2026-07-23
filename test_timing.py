"""Timing test for a single experiment."""
import sys
sys.path.insert(0, r'D:\ResearchPaperPrepare\42_Probabilistic_TS\code')

import time
import config

# Use realistic but slightly reduced settings for speed
config.NUM_EPOCHS = 30
config.PATIENCE = 8
config.BATCH_SIZE = 64

from train import train_single_experiment

start = time.time()
res, _, hist = train_single_experiment('ETTh1', 96, model_type='detsf',
    model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2,
                  'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                  'lambda_reg': 0.01},
    seed=42, verbose=True)
elapsed = time.time() - start
print(f"\nElapsed: {elapsed:.1f}s")
print(f"Epochs trained: {len(hist['train_loss'])}")
print(f"MAE: {res['MAE']:.4f}, RMSE: {res['RMSE']:.4f}, R2: {res['R2']:.4f}")

# Estimate total time
total_runs = 4 * 4 * 8 * 5  # datasets * horizons * models * seeds
print(f"Estimated total time for main comparison: {total_runs * elapsed / 3600:.1f} hours")
