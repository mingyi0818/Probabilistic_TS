"""
Main experiment runner for DE-TSF.
Runs all experiments: main comparison, ablation, sensitivity, statistics, plots.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

import torch

import config
from models import build_model, count_parameters
from data_loader import create_dataloaders
from train import train_single_experiment, train_model
from evaluate import evaluate_model, paired_t_test, compute_statistics

warnings.filterwarnings('ignore')
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['font.size'] = 10


# =============================================================================
# Main Comparison Experiment
# =============================================================================

def run_main_comparison(device=None):
    """Run DE-TSF vs all baselines across datasets, horizons, and seeds."""
    if device is None:
        device = config.DEVICE

    print("=" * 70)
    print("Running Main Comparison Experiments")
    print("=" * 70)

    results = []

    for dataset in config.DATASETS:
        print(f"\nDataset: {dataset}")
        for horizon in config.PREDICTION_HORIZONS:
            print(f"  Horizon: {horizon}")

            # Run DE-TSF
            for seed in config.SEEDS:
                print(f"    DE-TSF seed={seed} ...", end='')
                res, _, _ = train_single_experiment(
                    dataset, horizon, model_type='detsf',
                    model_kwargs={
                        'd_model': config.D_MODEL,
                        'n_heads': config.N_HEADS,
                        'num_layers': config.NUM_LAYERS,
                        'd_ff': config.D_FF,
                        'dropout': config.DROPOUT,
                        'kernel_size': config.KERNEL_SIZE,
                        'lambda_reg': config.LAMBDA_REG,
                    },
                    seed=seed, device=device, verbose=False
                )
                res.update({
                    'dataset': dataset, 'horizon': horizon,
                    'model': 'DE-TSF', 'seed': seed
                })
                results.append(res)
                print(f" MAE={res['MAE']:.3f}")

            # Run baselines
            for baseline_name, baseline_cfg in config.BASELINE_CONFIGS.items():
                for seed in config.SEEDS:
                    print(f"    {baseline_name} seed={seed} ...", end='')
                    try:
                        res, _, _ = train_single_experiment(
                            dataset, horizon,
                            model_type=baseline_cfg['model_type'],
                            model_kwargs={k: v for k, v in baseline_cfg.items()
                                          if k != 'model_type'},
                            seed=seed, device=device, verbose=False
                        )
                        res.update({
                            'dataset': dataset, 'horizon': horizon,
                            'model': baseline_name, 'seed': seed
                        })
                        results.append(res)
                        print(f" MAE={res['MAE']:.3f}")
                    except Exception as e:
                        print(f" FAILED: {e}")

    df = pd.DataFrame(results)
    out_path = os.path.join(config.TABLES_DIR, 'main_comparison.csv')
    df.to_csv(out_path, index=False)
    print(f"\nSaved main comparison to {out_path}")
    return df


# =============================================================================
# Ablation Study
# =============================================================================

def run_ablation_study(device=None):
    """Run ablation experiments."""
    if device is None:
        device = config.DEVICE

    print("\n" + "=" * 70)
    print("Running Ablation Study")
    print("=" * 70)

    results = []
    ablation_configs = {
        'DE-TSF (full)': {},
        'w/o Decomposition': {'use_decomp': False, 'use_trend': True,
                               'use_season': True, 'use_der': True},
        'w/o Trend Branch': {'use_decomp': True, 'use_trend': False,
                              'use_season': True, 'use_der': True},
        'w/o Season Branch': {'use_decomp': True, 'use_trend': True,
                               'use_season': False, 'use_der': True},
        'w/o DER Head': {'use_decomp': True, 'use_trend': True,
                          'use_season': True, 'use_der': False},
        'w/o Reg Loss': {'use_decomp': True, 'use_trend': True,
                          'use_season': True, 'use_der': True,
                          'lambda_reg': 0.0},
    }

    for dataset in config.DATASETS:
        print(f"\nDataset: {dataset}")
        for horizon in config.PREDICTION_HORIZONS:
            print(f"  Horizon: {horizon}")
            for abl_name, abl_kwargs in ablation_configs.items():
                for seed in config.SEEDS:
                    print(f"    {abl_name} seed={seed} ...", end='')
                    kwargs = {
                        'd_model': config.D_MODEL,
                        'n_heads': config.N_HEADS,
                        'num_layers': config.NUM_LAYERS,
                        'd_ff': config.D_FF,
                        'dropout': config.DROPOUT,
                        'kernel_size': config.KERNEL_SIZE,
                        'lambda_reg': config.LAMBDA_REG,
                    }
                    kwargs.update(abl_kwargs)
                    try:
                        res, _, _ = train_single_experiment(
                            dataset, horizon, model_type='detsf',
                            model_kwargs=kwargs, seed=seed,
                            device=device, verbose=False
                        )
                        res.update({
                            'dataset': dataset, 'horizon': horizon,
                            'model': abl_name, 'seed': seed
                        })
                        results.append(res)
                        print(f" MAE={res['MAE']:.3f}")
                    except Exception as e:
                        print(f" FAILED: {e}")

    df = pd.DataFrame(results)
    out_path = os.path.join(config.TABLES_DIR, 'ablation_results.csv')
    df.to_csv(out_path, index=False)
    print(f"\nSaved ablation results to {out_path}")
    return df


# =============================================================================
# Sensitivity Analysis
# =============================================================================

def run_sensitivity_analysis(device=None):
    """Run parameter sensitivity experiments."""
    if device is None:
        device = config.DEVICE

    print("\n" + "=" * 70)
    print("Running Sensitivity Analysis")
    print("=" * 70)

    all_results = {}

    # Kernel size sensitivity
    print("\n  Kernel Size Sensitivity")
    results = []
    for dataset in config.DATASETS:
        for ks in config.SENSITIVITY_RANGES['kernel_size']:
            for seed in config.SEEDS:
                res, _, _ = train_single_experiment(
                    dataset, 96, model_type='detsf',
                    model_kwargs={
                        'd_model': config.D_MODEL, 'n_heads': config.N_HEADS,
                        'num_layers': config.NUM_LAYERS, 'd_ff': config.D_FF,
                        'dropout': config.DROPOUT, 'kernel_size': ks,
                        'lambda_reg': config.LAMBDA_REG,
                    },
                    seed=seed, device=device, verbose=False
                )
                res.update({'dataset': dataset, 'param': 'kernel_size',
                            'value': ks, 'seed': seed})
                results.append(res)
    df_ks = pd.DataFrame(results)
    all_results['kernel_size'] = df_ks
    df_ks.to_csv(os.path.join(config.TABLES_DIR, 'sensitivity_kernel.csv'),
                 index=False)

    # Lambda reg sensitivity
    print("  Lambda Reg Sensitivity")
    results = []
    for dataset in config.DATASETS:
        for lr_val in config.SENSITIVITY_RANGES['lambda_reg']:
            for seed in config.SEEDS:
                res, _, _ = train_single_experiment(
                    dataset, 96, model_type='detsf',
                    model_kwargs={
                        'd_model': config.D_MODEL, 'n_heads': config.N_HEADS,
                        'num_layers': config.NUM_LAYERS, 'd_ff': config.D_FF,
                        'dropout': config.DROPOUT,
                        'kernel_size': config.KERNEL_SIZE,
                        'lambda_reg': lr_val,
                    },
                    seed=seed, device=device, verbose=False
                )
                res.update({'dataset': dataset, 'param': 'lambda_reg',
                            'value': lr_val, 'seed': seed})
                results.append(res)
    df_lr = pd.DataFrame(results)
    all_results['lambda_reg'] = df_lr
    df_lr.to_csv(os.path.join(config.TABLES_DIR, 'sensitivity_lambda.csv'),
                 index=False)

    # d_model sensitivity
    print("  d_model Sensitivity")
    results = []
    for dataset in config.DATASETS:
        for dm in config.SENSITIVITY_RANGES['d_model']:
            for seed in config.SEEDS:
                res, _, _ = train_single_experiment(
                    dataset, 96, model_type='detsf',
                    model_kwargs={
                        'd_model': dm, 'n_heads': config.N_HEADS,
                        'num_layers': config.NUM_LAYERS, 'd_ff': dm * 2,
                        'dropout': config.DROPOUT,
                        'kernel_size': config.KERNEL_SIZE,
                        'lambda_reg': config.LAMBDA_REG,
                    },
                    seed=seed, device=device, verbose=False
                )
                res.update({'dataset': dataset, 'param': 'd_model',
                            'value': dm, 'seed': seed})
                results.append(res)
    df_dm = pd.DataFrame(results)
    all_results['d_model'] = df_dm
    df_dm.to_csv(os.path.join(config.TABLES_DIR, 'sensitivity_dmodel.csv'),
                 index=False)

    # n_heads sensitivity
    print("  n_heads Sensitivity")
    results = []
    for dataset in config.DATASETS:
        for nh in config.SENSITIVITY_RANGES['n_heads']:
            for seed in config.SEEDS:
                res, _, _ = train_single_experiment(
                    dataset, 96, model_type='detsf',
                    model_kwargs={
                        'd_model': config.D_MODEL, 'n_heads': nh,
                        'num_layers': config.NUM_LAYERS, 'd_ff': config.D_FF,
                        'dropout': config.DROPOUT,
                        'kernel_size': config.KERNEL_SIZE,
                        'lambda_reg': config.LAMBDA_REG,
                    },
                    seed=seed, device=device, verbose=False
                )
                res.update({'dataset': dataset, 'param': 'n_heads',
                            'value': nh, 'seed': seed})
                results.append(res)
    df_nh = pd.DataFrame(results)
    all_results['n_heads'] = df_nh
    df_nh.to_csv(os.path.join(config.TABLES_DIR, 'sensitivity_heads.csv'),
                 index=False)

    print("\nSaved all sensitivity results")
    return all_results


# =============================================================================
# Statistical Tests
# =============================================================================

def run_statistical_tests(main_df, device=None):
    """Run paired t-tests: DE-TSF vs each baseline."""
    print("\n" + "=" * 70)
    print("Running Statistical Tests")
    print("=" * 70)

    results = []
    baselines = [b for b in main_df['model'].unique() if b != 'DE-TSF']

    for dataset in config.DATASETS:
        for horizon in config.PREDICTION_HORIZONS:
            for metric in ['MAE', 'RMSE', 'R2']:
                for baseline in baselines:
                    detsf_vals = main_df[
                        (main_df['model'] == 'DE-TSF') &
                        (main_df['dataset'] == dataset) &
                        (main_df['horizon'] == horizon)
                    ][metric].values

                    base_vals = main_df[
                        (main_df['model'] == baseline) &
                        (main_df['dataset'] == dataset) &
                        (main_df['horizon'] == horizon)
                    ][metric].values

                    if len(detsf_vals) == len(base_vals) and len(detsf_vals) > 1:
                        t_stat, p_val, df_val, ci_l, ci_u, cohens_d = \
                            paired_t_test(detsf_vals.tolist(), base_vals.tolist())

                        results.append({
                            'dataset': dataset,
                            'horizon': horizon,
                            'metric': metric,
                            'baseline': baseline,
                            'DE-TSF_mean': np.mean(detsf_vals),
                            'baseline_mean': np.mean(base_vals),
                            't_statistic': t_stat,
                            'p_value': p_val,
                            'df': df_val,
                            'ci_lower': ci_l,
                            'ci_upper': ci_u,
                            'cohens_d': cohens_d,
                        })

    df = pd.DataFrame(results)
    out_path = os.path.join(config.TABLES_DIR, 'statistical_tests.csv')
    df.to_csv(out_path, index=False)
    print(f"Saved statistical tests to {out_path}")
    return df


# =============================================================================
# Complexity Analysis
# =============================================================================

def run_complexity_analysis(device=None):
    """Analyze theoretical and actual complexity."""
    print("\n" + "=" * 70)
    print("Running Complexity Analysis")
    print("=" * 70)

    import time
    results = []

    for model_name, cfg in {**{'DE-TSF': {'model_type': 'detsf'}},
                            **config.BASELINE_CONFIGS}.items():
        print(f"  {model_name}")
        model_type = cfg.pop('model_type', 'detsf')

        # Build model
        if model_type == 'detsf':
            model = build_model('detsf', 96, 96, 7,
                                d_model=128, n_heads=4, num_layers=2,
                                d_ff=256, dropout=0.1, kernel_size=7,
                                lambda_reg=0.01)
        elif model_type == 'lstm':
            model = build_model('lstm', 96, 96, 7, hidden_size=128,
                                num_layers=2)
        elif model_type == 'gru':
            model = build_model('gru', 96, 96, 7, hidden_size=128,
                                num_layers=2)
        elif model_type == 'transformer':
            model = build_model('transformer', 96, 96, 7, d_model=128,
                                n_heads=4, num_layers=2, d_ff=256)
        elif model_type == 'informer':
            model = build_model('informer', 96, 96, 7, d_model=128,
                                n_heads=4, num_layers=2, d_ff=256)
        elif model_type == 'nbeats':
            model = build_model('nbeats', 96, 96, 7, hidden_size=128,
                                num_stacks=2)
        elif model_type == 'deepar':
            model = build_model('deepar', 96, 96, 7, hidden_size=128,
                                num_layers=2)
        else:
            continue

        params = count_parameters(model)

        # Measure inference time
        model.eval()
        dummy = torch.randn(32, 96, 7)
        with torch.no_grad():
            # Warmup
            for _ in range(5):
                _ = model(dummy)
            # Measure
            start = time.time()
            for _ in range(20):
                _ = model(dummy)
            infer_time = (time.time() - start) / 20.0

        results.append({
            'model': model_name,
            'params': params,
            'inference_time_ms': infer_time * 1000,
            'theoretical_time_complexity': 'O(L * d^2)',
            'theoretical_space_complexity': 'O(L * d)',
        })

    df = pd.DataFrame(results)
    out_path = os.path.join(config.TABLES_DIR, 'complexity_analysis.csv')
    df.to_csv(out_path, index=False)
    print(f"Saved complexity analysis to {out_path}")
    return df


# =============================================================================
# Plot Generation
# =============================================================================

def generate_plots(main_df, abl_df, sens_dict, device=None):
    """Generate all required figures."""
    print("\n" + "=" * 70)
    print("Generating Plots")
    print("=" * 70)

    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    # Figure 1: Architecture diagram (conceptual, using text/boxes)
    print("  Figure 1: Architecture")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Draw boxes for architecture components
    boxes = [
        (1, 8, 2, 0.8, 'Input X\n(L x C)'),
        (1, 6.5, 2, 0.8, 'Moving Avg\nDecomposition'),
        (0.2, 4.5, 1.8, 0.8, 'Trend\nX_trend'),
        (3, 4.5, 1.8, 0.8, 'Seasonal\nX_season'),
        (0.2, 2.5, 1.8, 0.8, 'Transformer\nEncoder'),
        (3, 2.5, 1.8, 0.8, 'Transformer\nEncoder'),
        (1.5, 1, 2, 0.8, 'Fusion +\nDER Head'),
        (1.5, -0.5, 2, 0.8, 'Output:\n(mu, v, alpha, beta)'),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=True, facecolor='lightblue',
                              edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=9)

    # Arrows
    arrows = [
        (2, 7.2, 2, 7.3),
        (2, 5.7, 1.1, 5.3),
        (2, 5.7, 2.9, 5.3),
        (1.1, 4.5, 1.1, 3.3),
        (2.9, 4.5, 2.9, 3.3),
        (1.1, 2.5, 1.8, 1.8),
        (2.9, 2.5, 2.2, 1.8),
        (2, 1, 2, 0.3),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

    ax.set_title('DE-TSF Architecture', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig1_architecture.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 2: Main comparison bar chart
    print("  Figure 2: Performance Comparison")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics_plot = ['MAE', 'RMSE', 'R2', 'NLL']

    for idx, metric in enumerate(metrics_plot):
        ax = axes[idx // 2, idx % 2]
        pivot = main_df.groupby(['dataset', 'horizon', 'model'])[metric] \
            .mean().unstack('model')

        pivot.plot(kind='bar', ax=ax, width=0.75)
        ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        ax.set_xlabel('(Dataset, Horizon)', fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.legend(loc='best', fontsize=8)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig2_comparison.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 3: Ablation study
    print("  Figure 3: Ablation Study")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics_plot = ['MAE', 'RMSE', 'R2', 'NLL']

    for idx, metric in enumerate(metrics_plot):
        ax = axes[idx // 2, idx % 2]
        pivot = abl_df.groupby(['dataset', 'horizon', 'model'])[metric] \
            .mean().unstack('model')
        if not pivot.empty:
            pivot.plot(kind='bar', ax=ax, width=0.75)
        ax.set_title(f'{metric} - Ablation Study', fontsize=12,
                      fontweight='bold')
        ax.set_xlabel('(Dataset, Horizon)', fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.legend(loc='best', fontsize=7)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig3_ablation.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 4: Sensitivity heatmaps
    print("  Figure 4: Sensitivity Analysis")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sens_params = ['kernel_size', 'lambda_reg', 'd_model', 'n_heads']

    for idx, param in enumerate(sens_params):
        ax = axes[idx // 2, idx % 2]
        df = sens_dict.get(param)
        if df is not None and not df.empty:
            pivot = df.groupby(['dataset', 'value'])['MAE'].mean().unstack('dataset')
            if not pivot.empty:
                im = ax.imshow(pivot.values, cmap='YlOrRd', aspect='auto')
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels(pivot.columns, fontsize=9)
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels(pivot.index, fontsize=9)
                ax.set_title(f'{param} Sensitivity (MAE)', fontsize=12,
                              fontweight='bold')
                ax.set_xlabel('Dataset', fontsize=10)
                ax.set_ylabel(param, fontsize=10)
                plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig4_sensitivity.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 5: Uncertainty visualization
    print("  Figure 5: Uncertainty Visualization")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, dataset in enumerate(config.DATASETS):
        ax = axes[idx // 2, idx % 2]

        # Train a single DE-TSF model for visualization
        config.set_seed(42)
        train_loader, val_loader, test_loader, scaler, feature_cols = \
            create_dataloaders(dataset, 96)

        model = build_model('detsf', 96, 96, len(feature_cols),
                            d_model=128, n_heads=4, num_layers=2,
                            d_ff=256, dropout=0.1, kernel_size=7,
                            lambda_reg=0.01)
        model, _ = train_model(model, train_loader, val_loader,
                                is_probabilistic=True)

        # Get predictions on a subset of test set
        model.eval()
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(config.DEVICE)
                mu, v, alpha, beta = model(x)
                targets = y[:, :, -1].to(config.DEVICE)

                mu_np = mu[:50, :].cpu().numpy().flatten()
                v_np = v[:50, :].cpu().numpy().flatten()
                alpha_np = alpha[:50, :].cpu().numpy().flatten()
                beta_np = beta[:50, :].cpu().numpy().flatten()
                target_np = targets[:50, :].cpu().numpy().flatten()

                from models import der_prediction_interval
                lower, upper = der_prediction_interval(
                    mu[:50, :], v[:50, :], alpha[:50, :], beta[:50, :]
                )
                lower = lower.flatten()
                upper = upper.flatten()

                t = np.arange(len(mu_np))
                ax.plot(t, target_np, 'k-', label='Actual', linewidth=1.5)
                ax.plot(t, mu_np, 'b-', label='Predicted', linewidth=1.5)
                ax.fill_between(t, lower, upper, alpha=0.3, color='blue',
                                 label='95% PI')
                ax.set_title(f'{dataset}', fontsize=12, fontweight='bold')
                ax.set_xlabel('Time Step', fontsize=10)
                ax.set_ylabel('OT Value', fontsize=10)
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
                break

    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig5_uncertainty.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 6: Prediction vs Actual
    print("  Figure 6: Prediction vs Actual")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, dataset in enumerate(config.DATASETS):
        ax = axes[idx // 2, idx % 2]

        config.set_seed(42)
        train_loader, val_loader, test_loader, scaler, feature_cols = \
            create_dataloaders(dataset, 96)

        model = build_model('detsf', 96, 96, len(feature_cols),
                            d_model=128, n_heads=4, num_layers=2,
                            d_ff=256, dropout=0.1, kernel_size=7,
                            lambda_reg=0.01)
        model, _ = train_model(model, train_loader, val_loader,
                                is_probabilistic=True)

        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(config.DEVICE)
                mu, _, _, _ = model(x)
                targets = y[:, :, -1].to(config.DEVICE)
                all_preds.append(mu.cpu().numpy().flatten())
                all_targets.append(targets.cpu().numpy().flatten())

        preds = np.concatenate(all_preds)[:500]
        targets = np.concatenate(all_targets)[:500]

        # Inverse transform
        from data_loader import inverse_transform_target
        preds_inv = inverse_transform_target(preds, scaler, feature_cols)
        targets_inv = inverse_transform_target(targets, scaler, feature_cols)

        ax.scatter(targets_inv, preds_inv, alpha=0.3, s=10)
        lim_min = min(targets_inv.min(), preds_inv.min())
        lim_max = max(targets_inv.max(), preds_inv.max())
        ax.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', lw=2,
                label='Ideal')
        ax.set_xlabel('Actual', fontsize=10)
        ax.set_ylabel('Predicted', fontsize=10)
        ax.set_title(f'{dataset}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig6_prediction.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    print("  All plots saved.")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    print("DE-TSF Experiment Runner")
    print(f"Device: {config.DEVICE}")
    print(f"PyTorch version: {torch.__version__}")

    # Create output directories
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # 1. Main comparison
    main_df = run_main_comparison()

    # 2. Ablation
    abl_df = run_ablation_study()

    # 3. Sensitivity
    sens_dict = run_sensitivity_analysis()

    # 4. Statistical tests
    stat_df = run_statistical_tests(main_df)

    # 5. Complexity
    comp_df = run_complexity_analysis()

    # 6. Plots
    generate_plots(main_df, abl_df, sens_dict)

    print("\n" + "=" * 70)
    print("All experiments completed successfully!")
    print("=" * 70)

    # Print summary
    print("\nSummary of DE-TSF Performance:")
    summary = main_df[main_df['model'] == 'DE-TSF'].groupby('dataset')[
        ['MAE', 'RMSE', 'R2']].agg(['mean', 'std'])
    print(summary)


if __name__ == '__main__':
    main()
