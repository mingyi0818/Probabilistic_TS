"""Quick sanity check."""
import sys
sys.path.insert(0, r'D:\ResearchPaperPrepare\42_Probabilistic_TS\code')

import torch
import config
from models import build_model
from data_loader import create_dataloaders
from train import train_single_experiment

print("Device:", config.DEVICE)
print("Testing data loader...")
train_loader, val_loader, test_loader, scaler, feature_cols = create_dataloaders('ETTh1', 24, batch_size=16)
print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Test batches: {len(test_loader)}")

print("Testing model build...")
model = build_model('detsf', 96, 24, len(feature_cols), d_model=64, n_heads=2, num_layers=1, d_ff=128, dropout=0.1, kernel_size=7, lambda_reg=0.01)
print(f"  Params: {sum(p.numel() for p in model.parameters())}")

print("Testing one training run (2 epochs)...")
# Temporarily reduce epochs
old_epochs = config.NUM_EPOCHS
old_patience = config.PATIENCE
config.NUM_EPOCHS = 2
config.PATIENCE = 2

try:
    res, _, _ = train_single_experiment('ETTh1', 24, model_type='detsf', model_kwargs={'d_model': 64, 'n_heads': 2, 'num_layers': 1, 'd_ff': 128, 'dropout': 0.1, 'kernel_size': 7, 'lambda_reg': 0.01}, seed=42, verbose=True)
    print("  Test passed! MAE:", res['MAE'])
except Exception as e:
    print("  Test FAILED:", e)
    import traceback
    traceback.print_exc()
finally:
    config.NUM_EPOCHS = old_epochs
    config.PATIENCE = old_patience
