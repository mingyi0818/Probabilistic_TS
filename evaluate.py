"""
Evaluation script with all metrics for regression and probabilistic forecasting.
"""

import numpy as np
import torch
from scipy import stats

import config
from data_loader import inverse_transform_target
from models import der_prediction_interval


def compute_regression_metrics(preds, targets):
    """
    Compute regression metrics.
    preds, targets: numpy arrays of shape (N,) or (N, H)
    """
    preds = preds.flatten()
    targets = targets.flatten()

    mae = np.mean(np.abs(preds - targets))
    rmse = np.sqrt(np.mean((preds - targets) ** 2))

    # MAPE with safe division (using scale-aware epsilon)
    scale = np.mean(np.abs(targets))
    eps = max(1e-8, scale * 1e-4)
    mape = np.mean(np.abs((targets - preds) / (np.abs(targets) + eps))) * 100.0

    # SMAPE
    smape = np.mean(2.0 * np.abs(targets - preds) /
                    (np.abs(targets) + np.abs(preds) + 1e-8)) * 100.0

    # R2
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-8)

    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'SMAPE': smape,
        'R2': r2,
    }


def compute_nll_gaussian(preds, targets, sigma):
    """Compute NLL for Gaussian predictions."""
    nll = 0.5 * np.log(2 * np.pi * sigma ** 2) + \
          (targets - preds) ** 2 / (2 * sigma ** 2)
    return np.mean(nll)


def compute_probabilistic_metrics(mu, v, alpha, beta, targets):
    """
    Compute probabilistic metrics for DER output.
    mu, v, alpha, beta: numpy arrays of shape (N, H)
    targets: numpy arrays of shape (N, H)
    """
    # NLL for NIG predictive (Student-t)
    df = 2.0 * alpha
    scale_sq = beta * (v + 1.0) / (v * alpha + 1e-6)
    scale = np.sqrt(scale_sq)

    # Student-t log pdf
    from scipy.stats import t as t_dist
    nll = -t_dist.logpdf(targets, df=df, loc=mu, scale=scale)
    nll_mean = np.mean(nll)

    # Prediction Interval Coverage Probability (PICP)
    confidence = 1.0 - config.PI_ALPHA
    t_crit = stats.t.ppf((1.0 + confidence) / 2.0, df)
    margin = t_crit * scale

    lower = mu - margin
    upper = mu + margin

    covered = (targets >= lower) & (targets <= upper)
    picp = np.mean(covered)

    # Mean Prediction Interval Width (MPIW)
    mpiw = np.mean(upper - lower)

    return {
        'NLL': nll_mean,
        'PICP': picp,
        'MPIW': mpiw,
    }


def evaluate_model(model, test_loader, scaler, feature_cols, device=None,
                   is_probabilistic=False):
    """
    Evaluate a trained model on the test set.

    Returns:
        dict of metrics
    """
    if device is None:
        device = config.DEVICE

    model.eval()

    all_preds = []
    all_targets = []
    all_mu = []
    all_v = []
    all_alpha = []
    all_beta = []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            targets = y[:, :, -1]

            if is_probabilistic:
                if hasattr(model, 'use_der') and model.use_der:
                    mu, v, alpha, beta = model(x)
                    preds = mu
                    all_mu.append(mu.cpu().numpy())
                    all_v.append(v.cpu().numpy())
                    all_alpha.append(alpha.cpu().numpy())
                    all_beta.append(beta.cpu().numpy())
                else:
                    # DeepAR-style
                    mu, sigma = model(x)
                    preds = mu
                    # Store as v, alpha, beta for uniform handling
                    all_mu.append(mu.cpu().numpy())
                    all_v.append(torch.ones_like(mu).cpu().numpy())
                    all_alpha.append(torch.ones_like(mu).cpu().numpy() * 2.0)
                    all_beta.append(sigma.pow(2).cpu().numpy())
            else:
                preds = model(x)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # Inverse transform to original scale
    all_preds_inv = inverse_transform_target(all_preds, scaler, feature_cols)
    all_targets_inv = inverse_transform_target(all_targets, scaler, feature_cols)

    results = compute_regression_metrics(all_preds_inv, all_targets_inv)

    if is_probabilistic and len(all_mu) > 0:
        all_mu_arr = np.concatenate(all_mu, axis=0)
        all_v_arr = np.concatenate(all_v, axis=0)
        all_alpha_arr = np.concatenate(all_alpha, axis=0)
        all_beta_arr = np.concatenate(all_beta, axis=0)

        # Inverse transform mu
        all_mu_inv = inverse_transform_target(all_mu_arr, scaler, feature_cols)
        all_targets_inv_2 = inverse_transform_target(all_targets, scaler, feature_cols)

        prob_metrics = compute_probabilistic_metrics(
            all_mu_inv, all_v_arr, all_alpha_arr, all_beta_arr, all_targets_inv_2
        )
        results.update(prob_metrics)
    else:
        results['NLL'] = np.nan
        results['PICP'] = np.nan
        results['MPIW'] = np.nan

    return results


def compute_statistics(results_dict, metric='MAE'):
    """
    Compute mean and std of a metric across seeds.
    results_dict: {seed: {metric: value}}
    """
    values = [r[metric] for r in results_dict.values() if metric in r]
    if not values:
        return np.nan, np.nan
    return np.mean(values), np.std(values)


def paired_t_test(values_a, values_b):
    """
    Paired t-test between two methods across seeds.
    values_a, values_b: lists of metric values (same length)

    Returns:
        t_stat, p_value, df, ci_lower, ci_upper, cohens_d
    """
    a = np.array(values_a)
    b = np.array(values_b)
    diff = a - b
    n = len(diff)
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    se = std_diff / np.sqrt(n)

    t_stat = mean_diff / (se + 1e-12)
    df = n - 1
    p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), df))

    # 95% CI
    t_crit = stats.t.ppf(0.975, df)
    ci_lower = mean_diff - t_crit * se
    ci_upper = mean_diff + t_crit * se

    # Cohen's d
    pooled_std = np.sqrt((np.std(a, ddof=1) ** 2 + np.std(b, ddof=1) ** 2) / 2)
    cohens_d = mean_diff / (pooled_std + 1e-12)

    return t_stat, p_value, df, ci_lower, ci_upper, cohens_d
