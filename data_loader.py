"""
Data loader for ETT datasets.
Handles loading, normalization, and sliding window generation.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import config


class ETTDataset(Dataset):
    """PyTorch Dataset for ETT time series data."""

    def __init__(self, data, input_len, pred_len):
        """
        Args:
            data: numpy array of shape (T, C)
            input_len: length of input sequence
            pred_len: length of prediction horizon
        """
        self.data = data
        self.input_len = input_len
        self.pred_len = pred_len
        self.len = len(data) - input_len - pred_len + 1

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.input_len]
        y = self.data[idx + self.input_len:idx + self.input_len + self.pred_len]
        # y is multi-variate; target is the last column (OT)
        return torch.FloatTensor(x), torch.FloatTensor(y)


def load_ett_dataset(dataset_name, data_dir=None):
    """
    Load and preprocess an ETT dataset.

    Returns:
        df: raw DataFrame
        data_scaled: scaled numpy array
        scaler: fitted StandardScaler
    """
    if data_dir is None:
        data_dir = config.DATA_RAW_DIR

    file_path = os.path.join(data_dir, f'{dataset_name}.csv')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(file_path)

    # Parse date column
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

    # Select feature columns
    feature_cols = [c for c in config.FEATURE_COLS if c in df.columns]
    data = df[feature_cols].values.astype(np.float32)

    # Check for NaN or Inf
    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    return df, data_scaled, scaler, feature_cols


def split_data(data, train_ratio=0.6, val_ratio=0.2):
    """Chronological split of time series data."""
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    return train_data, val_data, test_data


def create_dataloaders(dataset_name, pred_len, batch_size=None,
                       input_len=None, data_dir=None):
    """
    Create train/val/test DataLoaders for a given dataset and prediction horizon.

    Returns:
        train_loader, val_loader, test_loader, scaler, feature_cols
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    if input_len is None:
        input_len = config.INPUT_LEN
    if data_dir is None:
        data_dir = config.DATA_RAW_DIR

    df, data_scaled, scaler, feature_cols = load_ett_dataset(dataset_name, data_dir)
    train_data, val_data, test_data = split_data(
        data_scaled,
        config.TRAIN_RATIO,
        config.VAL_RATIO
    )

    train_dataset = ETTDataset(train_data, input_len, pred_len)
    val_dataset = ETTDataset(val_data, input_len, pred_len)
    test_dataset = ETTDataset(test_data, input_len, pred_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader, test_loader, scaler, feature_cols


def inverse_transform_target(scaled_target, scaler, feature_cols):
    """
    Inverse transform the target variable (last column).
    scaled_target can be shape (B, H) or (H,).
    """
    target_idx = len(feature_cols) - 1
    mean = scaler.mean_[target_idx]
    scale = scaler.scale_[target_idx]

    if isinstance(scaled_target, torch.Tensor):
        scaled_target = scaled_target.cpu().numpy()

    return scaled_target * scale + mean
