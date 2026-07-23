"""Compare DE-TSF with baselines on a single setting."""
import sys
sys.path.insert(0, r'D:\ResearchPaperPrepare\42_Probabilistic_TS\code')

import config
config.NUM_EPOCHS = 30
config.PATIENCE = 8
config.BATCH_SIZE = 64

from train import train_single_experiment

print("=== DE-TSF (with DER) ===")
res_detsf, _, _ = train_single_experiment('ETTh1', 96, model_type='detsf',
    model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2,
                  'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                  'lambda_reg': 0.01},
    seed=42, verbose=True)

print("\n=== DE-TSF (w/o DER, MSE head) ===")
res_noder, _, _ = train_single_experiment('ETTh1', 96, model_type='detsf',
    model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2,
                  'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                  'lambda_reg': 0.01, 'use_der': False},
    seed=42, verbose=True)

print("\n=== LSTM ===")
res_lstm, _, _ = train_single_experiment('ETTh1', 96, model_type='lstm',
    model_kwargs={'hidden_size': 128, 'num_layers': 2},
    seed=42, verbose=True)

print("\n=== Transformer ===")
res_trans, _, _ = train_single_experiment('ETTh1', 96, model_type='transformer',
    model_kwargs={'d_model': 128, 'n_heads': 4, 'num_layers': 2, 'd_ff': 256},
    seed=42, verbose=True)

print("\n=== Naive ===")
res_naive, _, _ = train_single_experiment('ETTh1', 96, model_type='naive',
    model_kwargs={}, seed=42, verbose=True)

print("\n=== Summary ===")
for name, res in [('DE-TSF', res_detsf), ('DE-TSF-noDER', res_noder),
                   ('LSTM', res_lstm), ('Transformer', res_trans),
                   ('Naive', res_naive)]:
    print(f"{name:15s}: MAE={res['MAE']:.4f} RMSE={res['RMSE']:.4f} R2={res['R2']:.4f}")
