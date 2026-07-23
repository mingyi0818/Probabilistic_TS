"""Test DER with different regularization strengths."""
import sys
sys.path.insert(0, r'D:\ResearchPaperPrepare\42_Probabilistic_TS\code')

import config
config.NUM_EPOCHS = 30
config.PATIENCE = 8
config.BATCH_SIZE = 64

from train import train_single_experiment

print("=== ETTh1 H=24 ===")
for lam in [0.0, 0.001, 0.01, 0.1, 1.0]:
    res, _, _ = train_single_experiment('ETTh1', 24, model_type='detsf',
        model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2,
                      'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                      'lambda_reg': lam},
        seed=42, verbose=True)
    print(f"  lambda={lam:.3f}: MAE={res['MAE']:.4f} R2={res['R2']:.4f} NLL={res.get('NLL', 'N/A')}")

print("\n=== ETTh1 H=96 ===")
for lam in [0.0, 0.001, 0.01, 0.1]:
    res, _, _ = train_single_experiment('ETTh1', 96, model_type='detsf',
        model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2,
                      'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                      'lambda_reg': lam},
        seed=42, verbose=True)
    print(f"  lambda={lam:.3f}: MAE={res['MAE']:.4f} R2={res['R2']:.4f}")

print("\n=== LSTM on H=24 and H=96 ===")
for h in [24, 96]:
    res, _, _ = train_single_experiment('ETTh1', h, model_type='lstm',
        model_kwargs={'hidden_size': 128, 'num_layers': 2},
        seed=42, verbose=True)
    print(f"  H={h}: MAE={res['MAE']:.4f} R2={res['R2']:.4f}")
