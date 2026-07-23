"""Test different architecture choices."""
import sys
sys.path.insert(0, r'D:\ResearchPaperPrepare\42_Probabilistic_TS\code')

import config
config.NUM_EPOCHS = 30
config.PATIENCE = 8
config.BATCH_SIZE = 64

from train import train_single_experiment

print("=== Kernel size comparison on H=96 ===")
for ks in [3, 7, 15, 25]:
    res, _, _ = train_single_experiment('ETTh1', 96, model_type='detsf',
        model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2,
                      'd_ff': 256, 'dropout': 0.1, 'kernel_size': ks,
                      'lambda_reg': 0.1},
        seed=42, verbose=True)
    print(f"  ks={ks}: MAE={res['MAE']:.4f} R2={res['R2']:.4f}")

print("\n=== d_model comparison on H=96 ===")
for dm in [64, 128, 256]:
    res, _, _ = train_single_experiment('ETTh1', 96, model_type='detsf',
        model_kwargs={'d_model': dm, 'n_heads': 4, 'num_layers': 2,
                      'd_ff': dm*2, 'dropout': 0.1, 'kernel_size': 25,
                      'lambda_reg': 0.1},
        seed=42, verbose=True)
    print(f"  d_model={dm}: MAE={res['MAE']:.4f} R2={res['R2']:.4f}")

print("\n=== num_layers comparison on H=96 ===")
for nl in [1, 2, 3]:
    res, _, _ = train_single_experiment('ETTh1', 96, model_type='detsf',
        model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': nl,
                      'd_ff': 256, 'dropout': 0.1, 'kernel_size': 25,
                      'lambda_reg': 0.1},
        seed=42, verbose=True)
    print(f"  num_layers={nl}: MAE={res['MAE']:.4f} R2={res['R2']:.4f}")
