"""Test Naive baseline."""
import sys
sys.path.insert(0, r'D:\ResearchPaperPrepare\42_Probabilistic_TS\code')

import config
from train import train_single_experiment

for h in [24, 48, 96, 192]:
    res, _, _ = train_single_experiment('ETTh1', h, model_type='naive',
        model_kwargs={}, seed=42, verbose=True)
    print(f"H={h}: MAE={res['MAE']:.4f} RMSE={res['RMSE']:.4f} R2={res['R2']:.4f}")
