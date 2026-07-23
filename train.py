"""
Training script for DE-TSF and baseline models.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import config
from models import build_model, count_parameters
from data_loader import create_dataloaders, inverse_transform_target
from evaluate import evaluate_model


def train_epoch(model, train_loader, optimizer, device, is_probabilistic=False):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        # y shape: (B, pred_len, C); target is last column
        targets = y[:, :, -1]

        optimizer.zero_grad()

        if is_probabilistic:
            if hasattr(model, 'compute_loss'):
                loss = model.compute_loss(x, targets)
            else:
                # For DeepAR-style models
                loss = model.compute_loss(x, targets)
        else:
            preds = model(x)
            loss = nn.functional.mse_loss(preds, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def validate(model, val_loader, device, is_probabilistic=False):
    """Validate and return loss."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            targets = y[:, :, -1]

            if is_probabilistic:
                if hasattr(model, 'compute_loss'):
                    loss = model.compute_loss(x, targets)
                else:
                    loss = model.compute_loss(x, targets)
            else:
                preds = model(x)
                loss = nn.functional.mse_loss(preds, targets)

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def train_model(model, train_loader, val_loader, model_name='model',
                num_epochs=None, patience=None, lr=None, weight_decay=None,
                device=None, is_probabilistic=False, checkpoint_dir=None):
    """
    Full training loop with early stopping.

    Returns:
        model: best model (loaded from checkpoint)
        history: dict with train_loss and val_loss lists
    """
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    if patience is None:
        patience = config.PATIENCE
    if lr is None:
        lr = config.LEARNING_RATE
    if weight_decay is None:
        weight_decay = config.WEIGHT_DECAY
    if device is None:
        device = config.DEVICE
    if checkpoint_dir is None:
        checkpoint_dir = config.CHECKPOINT_DIR

    os.makedirs(checkpoint_dir, exist_ok=True)

    # Delete stale checkpoint to avoid loading wrong architecture
    ckpt_path = os.path.join(checkpoint_dir, f'{model_name}_best.pth')
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    params = list(model.parameters())
    if len(params) == 0:
        # No parameters (e.g., Naive baseline)
        return model, {'train_loss': [0.0], 'val_loss': [0.0]}
    optimizer = optim.Adam(params, lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                       factor=0.5, patience=5)

    best_val_loss = float('inf')
    best_epoch = 0
    no_improve = 0

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device,
                                  is_probabilistic)
        val_loss = validate(model, val_loader, device, is_probabilistic)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            ckpt_path = os.path.join(checkpoint_dir, f'{model_name}_best.pth')
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    # Load best model
    ckpt_path = os.path.join(checkpoint_dir, f'{model_name}_best.pth')
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    return model, history


def train_single_experiment(dataset_name, pred_len, model_type='detsf',
                            model_kwargs=None, seed=42, device=None,
                            verbose=True):
    """
    Train a single model on a dataset/horizon and evaluate on test set.

    Returns:
        results: dict of metrics
        model: trained model
        history: training history
    """
    if device is None:
        device = config.DEVICE
    if model_kwargs is None:
        model_kwargs = {}

    config.set_seed(seed)

    # Load data
    train_loader, val_loader, test_loader, scaler, feature_cols = \
        create_dataloaders(dataset_name, pred_len)

    c_in = len(feature_cols)

    # Build model
    model = build_model(model_type, config.INPUT_LEN, pred_len, c_in,
                        **model_kwargs).to(device)
    # Determine if model is probabilistic
    is_prob = False
    if model_type == 'deepar':
        is_prob = True
    elif model_type == 'detsf' and hasattr(model, 'use_der') and model.use_der:
        is_prob = True

    model_name = f"{model_type}_{dataset_name}_h{pred_len}_s{seed}"

    # Train
    start_time = time.time()
    model, history = train_model(
        model, train_loader, val_loader, model_name=model_name,
        device=device, is_probabilistic=is_prob
    )
    train_time = time.time() - start_time

    # Evaluate
    results = evaluate_model(model, test_loader, scaler, feature_cols,
                             device, is_probabilistic=is_prob)
    results['train_time'] = train_time
    results['params'] = count_parameters(model)

    if verbose:
        print(f"  [{model_type}] {dataset_name} H={pred_len} "
              f"MAE={results['MAE']:.4f} RMSE={results['RMSE']:.4f} "
              f"R2={results['R2']:.4f}")

    return results, model, history
