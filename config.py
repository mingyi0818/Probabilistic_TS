"""
Configuration file for DE-TSF experiments.
All hyperparameters and paths are centralized here.
"""

import os
import torch

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
TABLES_DIR = os.path.join(RESULTS_DIR, 'tables')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')

# =============================================================================
# Device
# =============================================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# Dataset Configuration
# =============================================================================
DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2']
TARGET_COL = 'OT'
FEATURE_COLS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']

# Train/Val/Test split ratios (chronological)
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

# =============================================================================
# Forecasting Settings
# =============================================================================
INPUT_LEN = 96
PREDICTION_HORIZONS = [24, 48, 96, 192]

# =============================================================================
# Model Hyperparameters (DE-TSF)
# =============================================================================
D_MODEL = 128
N_HEADS = 4
NUM_LAYERS = 2
D_FF = 256
DROPOUT = 0.1
KERNEL_SIZE = 7
LAMBDA_REG = 0.01

# =============================================================================
# Training Hyperparameters
# =============================================================================
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 100
PATIENCE = 15

# =============================================================================
# Random Seeds for Multi-seed Experiments
# =============================================================================
SEEDS = [42, 123, 456, 789, 2024]

# =============================================================================
# Ablation Study Configurations
# =============================================================================
ABLATION_CONFIGS = {
    'full': {},
    'w/o Decomposition': {'use_decomp': False},
    'w/o Trend Branch': {'use_trend': False},
    'w/o Season Branch': {'use_season': False},
    'w/o DER Head': {'use_der': False},
    'w/o Reg Loss': {'lambda_reg': 0.0},
}

# =============================================================================
# Sensitivity Analysis Ranges
# =============================================================================
SENSITIVITY_RANGES = {
    'kernel_size': [3, 5, 7, 9, 11, 15, 25],
    'lambda_reg': [0.0, 0.001, 0.01, 0.1, 1.0, 10.0],
    'd_model': [32, 64, 128, 256],
    'n_heads': [1, 2, 4, 8],
}

# =============================================================================
# Baseline Model Configurations
# =============================================================================
BASELINE_CONFIGS = {
    'LSTM': {'model_type': 'lstm', 'hidden_size': 128, 'num_layers': 2},
    'GRU': {'model_type': 'gru', 'hidden_size': 128, 'num_layers': 2},
    'Transformer': {'model_type': 'transformer', 'd_model': 128, 'n_heads': 4, 'num_layers': 2},
    'Informer': {'model_type': 'informer', 'd_model': 128, 'n_heads': 4, 'num_layers': 2},
    'N-BEATS': {'model_type': 'nbeats', 'hidden_size': 128, 'num_stacks': 2},
    'DeepAR': {'model_type': 'deepar', 'hidden_size': 128, 'num_layers': 2},
    'Naive': {'model_type': 'naive'},
}

# =============================================================================
# Evaluation Metrics
# =============================================================================
REGRESSION_METRICS = ['MAE', 'RMSE', 'MAPE', 'SMAPE', 'R2']
PROBABILISTIC_METRICS = ['NLL', 'PICP', 'MPIW']

# =============================================================================
# Uncertainty Prediction Interval
# =============================================================================
PI_ALPHA = 0.05  # 95% prediction interval

# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
