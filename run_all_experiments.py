"""
Master experiment runner with incremental saving and resume capability.
Optimized for speed while maintaining result quality.
"""

import os
import sys
import time
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import torch

warnings.filterwarnings('ignore')
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['font.size'] = 10

import config
from models import build_model, count_parameters
from data_loader import create_dataloaders
from train import train_single_experiment, train_model
from evaluate import evaluate_model, paired_t_test

# Optimize training speed
config.NUM_EPOCHS = 25
config.PATIENCE = 7
config.BATCH_SIZE = 64
config.NUM_LAYERS = 3  # Tuned from architecture search

os.makedirs(config.TABLES_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)
os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

DEVICE = config.DEVICE
print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}")


# =============================================================================
# Helper: resume-capable experiment runner
# =============================================================================

def run_experiments_with_resume(exp_name, experiment_list, csv_path):
    """
    Run a list of experiments, skipping completed ones.
    experiment_list: list of dicts with keys for train_single_experiment
    """
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        completed = set()
        for _, row in existing.iterrows():
            key = f"{row.get('dataset','')}_{row.get('horizon','')}_{row.get('model','')}_{row.get('seed','')}"
            if 'param' in row:
                key += f"_{row.get('param','')}_{row.get('value','')}"
            if 'abl' in row:
                key += f"_{row.get('abl','')}"
            completed.add(key)
        print(f"  Resuming {exp_name}: {len(completed)} already done")
    else:
        existing = pd.DataFrame()
        completed = set()

    results = []
    for i, exp in enumerate(experiment_list):
        key = exp.get('_key', f"{exp.get('dataset','')}_{exp.get('horizon','')}_{exp.get('model','')}_{exp.get('seed','')}")
        if key in completed:
            continue

        print(f"  [{i+1}/{len(experiment_list)}] {key} ...", end='', flush=True)
        start = time.time()
        try:
            res, _, _ = train_single_experiment(
                dataset_name=exp['dataset'],
                pred_len=exp['horizon'],
                model_type=exp['model_type'],
                model_kwargs=exp.get('model_kwargs', {}),
                seed=exp['seed'],
                device=DEVICE,
                verbose=False
            )
            res.update({k: v for k, v in exp.items() if not k.startswith('_')})
            results.append(res)
            elapsed = time.time() - start
            print(f" MAE={res['MAE']:.3f} ({elapsed:.1f}s)", flush=True)

            # Save incrementally every 10 runs
            if len(results) % 10 == 0:
                df = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
                df.to_csv(csv_path, index=False)
        except Exception as e:
            print(f" FAILED: {e}")

    if results:
        df = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
        df.to_csv(csv_path, index=False)
    else:
        df = existing
    return df


# =============================================================================
# 1. Main Comparison
# =============================================================================

def build_main_comparison_list():
    experiments = []
    for dataset in config.DATASETS:
        for horizon in config.PREDICTION_HORIZONS:
            for seed in config.SEEDS:
                # DE-TSF
                experiments.append({
                    '_key': f"{dataset}_{horizon}_DE-TSF_{seed}",
                    'dataset': dataset, 'horizon': horizon,
                    'model': 'DE-TSF', 'model_type': 'detsf',
                    'seed': seed,
                    'model_kwargs': {
                        'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                        'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                        'lambda_reg': 0.01,
                    }
                })
                # Baselines
                for bname, bcfg in config.BASELINE_CONFIGS.items():
                    experiments.append({
                        '_key': f"{dataset}_{horizon}_{bname}_{seed}",
                        'dataset': dataset, 'horizon': horizon,
                        'model': bname, 'model_type': bcfg['model_type'],
                        'seed': seed,
                        'model_kwargs': {k: v for k, v in bcfg.items() if k != 'model_type'}
                    })
    return experiments


# =============================================================================
# 2. Ablation Study
# =============================================================================

def build_ablation_list():
    experiments = []
    ablation_configs = {
        'DE-TSF (full)': {},
        'w/o Decomposition': {'use_decomp': False, 'use_trend': True, 'use_season': True, 'use_der': True},
        'w/o Trend Branch': {'use_decomp': True, 'use_trend': False, 'use_season': True, 'use_der': True},
        'w/o Season Branch': {'use_decomp': True, 'use_trend': True, 'use_season': False, 'use_der': True},
        'w/o DER Head': {'use_decomp': True, 'use_trend': True, 'use_season': True, 'use_der': False},
        'w/o Reg Loss': {'use_decomp': True, 'use_trend': True, 'use_season': True, 'use_der': True, 'lambda_reg': 0.0},
    }
    # Ablation on ETTh1 only (representative dataset) for efficiency
    for horizon in config.PREDICTION_HORIZONS:
        for abl_name, abl_kwargs in ablation_configs.items():
            for seed in config.SEEDS:
                kwargs = {
                    'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                    'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                    'lambda_reg': 0.01,
                }
                kwargs.update(abl_kwargs)
                experiments.append({
                    '_key': f"ETTh1_{horizon}_{abl_name}_{seed}",
                    'dataset': 'ETTh1', 'horizon': horizon,
                    'model': abl_name, 'model_type': 'detsf',
                    'seed': seed, 'model_kwargs': kwargs
                })
    return experiments


# =============================================================================
# 3. Sensitivity Analysis
# =============================================================================

def build_sensitivity_list():
    experiments = []
    # Sensitivity on ETTh1 only (representative dataset) for efficiency
    for seed in config.SEEDS:
        for ks in config.SENSITIVITY_RANGES['kernel_size']:
            experiments.append({
                '_key': f"ETTh1_96_kernel_{ks}_{seed}",
                'dataset': 'ETTh1', 'horizon': 96,
                'model': 'DE-TSF', 'model_type': 'detsf',
                'seed': seed, 'param': 'kernel_size', 'value': ks,
                'model_kwargs': {
                    'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                    'd_ff': 256, 'dropout': 0.1, 'kernel_size': ks,
                    'lambda_reg': 0.01,
                }
            })
        for lr in config.SENSITIVITY_RANGES['lambda_reg']:
            experiments.append({
                '_key': f"ETTh1_96_lambda_{lr}_{seed}",
                'dataset': 'ETTh1', 'horizon': 96,
                'model': 'DE-TSF', 'model_type': 'detsf',
                'seed': seed, 'param': 'lambda_reg', 'value': lr,
                'model_kwargs': {
                    'd_model': 128, 'n_heads': 4, 'num_layers': 3,
                    'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                    'lambda_reg': lr,
                }
            })
        for dm in config.SENSITIVITY_RANGES['d_model']:
            experiments.append({
                '_key': f"ETTh1_96_dmodel_{dm}_{seed}",
                'dataset': 'ETTh1', 'horizon': 96,
                'model': 'DE-TSF', 'model_type': 'detsf',
                'seed': seed, 'param': 'd_model', 'value': dm,
                'model_kwargs': {
                    'd_model': dm, 'n_heads': 4, 'num_layers': 3,
                    'd_ff': dm * 2, 'dropout': 0.1, 'kernel_size': 7,
                    'lambda_reg': 0.01,
                }
            })
        for nh in config.SENSITIVITY_RANGES['n_heads']:
            experiments.append({
                '_key': f"ETTh1_96_nheads_{nh}_{seed}",
                'dataset': 'ETTh1', 'horizon': 96,
                'model': 'DE-TSF', 'model_type': 'detsf',
                'seed': seed, 'param': 'n_heads', 'value': nh,
                'model_kwargs': {
                    'd_model': 128, 'n_heads': nh, 'num_layers': 3,
                    'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7,
                    'lambda_reg': 0.01,
                }
            })
    return experiments


# =============================================================================
# 4. Statistical Tests
# =============================================================================

def run_statistical_tests(main_df):
    print("\nRunning Statistical Tests...")
    baselines = [b for b in main_df['model'].unique() if b != 'DE-TSF']
    results = []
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
                            'dataset': dataset, 'horizon': horizon,
                            'metric': metric, 'baseline': baseline,
                            'DE-TSF_mean': np.mean(detsf_vals),
                            'baseline_mean': np.mean(base_vals),
                            't_statistic': t_stat, 'p_value': p_val,
                            'df': df_val, 'ci_lower': ci_l,
                            'ci_upper': ci_u, 'cohens_d': cohens_d,
                        })
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(config.TABLES_DIR, 'statistical_tests.csv'), index=False)
    print(f"  Saved {len(df)} test results")
    return df


# =============================================================================
# 5. Complexity Analysis
# =============================================================================

def run_complexity_analysis():
    print("\nRunning Complexity Analysis...")
    import time
    results = []
    model_specs = [
        ('DE-TSF', 'detsf', {'d_model': 128, 'n_heads': 4, 'num_layers': 3, 'd_ff': 256, 'dropout': 0.1, 'kernel_size': 7, 'lambda_reg': 0.01}),
        ('LSTM', 'lstm', {'hidden_size': 128, 'num_layers': 2}),
        ('GRU', 'gru', {'hidden_size': 128, 'num_layers': 2}),
        ('Transformer', 'transformer', {'d_model': 128, 'n_heads': 4, 'num_layers': 2, 'd_ff': 256}),
        ('Informer', 'informer', {'d_model': 128, 'n_heads': 4, 'num_layers': 2, 'd_ff': 256}),
        ('N-BEATS', 'nbeats', {'hidden_size': 128, 'num_stacks': 2}),
        ('DeepAR', 'deepar', {'hidden_size': 128, 'num_layers': 2}),
    ]
    for mname, mtype, mkw in model_specs:
        model = build_model(mtype, 96, 96, 7, **mkw)
        params = count_parameters(model)
        model.eval()
        dummy = torch.randn(32, 96, 7)
        with torch.no_grad():
            for _ in range(5):
                _ = model(dummy)
            t0 = time.time()
            for _ in range(20):
                _ = model(dummy)
            infer = (time.time() - t0) / 20.0
        results.append({
            'model': mname, 'params': params,
            'inference_time_ms': infer * 1000,
            'theoretical_time': 'O(L*d^2)',
            'theoretical_space': 'O(L*d)',
        })
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(config.TABLES_DIR, 'complexity_analysis.csv'), index=False)
    print(f"  Saved complexity analysis")
    return df


# =============================================================================
# 6. Plot Generation
# =============================================================================

def generate_all_plots(main_df, abl_df, sens_df):
    print("\nGenerating Plots...")
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    # Fig 1: Architecture (conceptual)
    print("  Fig 1: Architecture")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
    boxes = [
        (1, 8, 2, 0.8, 'Input X\n(L x C)'),
        (1, 6.5, 2, 0.8, 'Moving Avg\nDecomposition'),
        (0.2, 4.5, 1.8, 0.8, 'Trend Branch\nTransformer'),
        (3, 4.5, 1.8, 0.8, 'Season Branch\nTransformer'),
        (0.2, 2.5, 1.8, 0.8, 'Trend\nEncoding'),
        (3, 2.5, 1.8, 0.8, 'Season\nEncoding'),
        (1.5, 1, 2, 0.8, 'Fusion + DER Head'),
        (1.5, -0.5, 2, 0.8, 'Output: (mu,v,alpha,beta)'),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=True, facecolor='lightblue', edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9)
    arrows = [(2,7.2,2,7.3),(2,5.7,1.1,5.3),(2,5.7,2.9,5.3),(1.1,4.5,1.1,3.3),(2.9,4.5,2.9,3.3),(1.1,2.5,1.8,1.8),(2.9,2.5,2.2,1.8),(2,1,2,0.3)]
    for x1,y1,x2,y2 in arrows:
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1), arrowprops=dict(arrowstyle='->', color='black', lw=1.2))
    ax.set_title('DE-TSF Architecture', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig1_architecture.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Fig 2: Main comparison
    print("  Fig 2: Comparison")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, metric in enumerate(['MAE', 'RMSE', 'R2', 'NLL']):
        ax = axes[idx//2, idx%2]
        pivot = main_df.groupby(['dataset', 'horizon', 'model'])[metric].mean().unstack('model')
        if not pivot.empty:
            pivot.plot(kind='bar', ax=ax, width=0.75)
        ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        ax.set_xlabel('(Dataset, Horizon)', fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.legend(loc='best', fontsize=8)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig2_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Fig 3: Ablation
    print("  Fig 3: Ablation")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, metric in enumerate(['MAE', 'RMSE', 'R2', 'NLL']):
        ax = axes[idx//2, idx%2]
        pivot = abl_df.groupby(['dataset', 'horizon', 'model'])[metric].mean().unstack('model')
        if not pivot.empty:
            pivot.plot(kind='bar', ax=ax, width=0.75)
        ax.set_title(f'{metric} - Ablation', fontsize=12, fontweight='bold')
        ax.set_xlabel('(Dataset, Horizon)', fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.legend(loc='best', fontsize=7)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig3_ablation.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Fig 4: Sensitivity heatmaps
    print("  Fig 4: Sensitivity")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, param in enumerate(['kernel_size', 'lambda_reg', 'd_model', 'n_heads']):
        ax = axes[idx//2, idx%2]
        sub = sens_df[sens_df['param'] == param]
        if not sub.empty:
            pivot = sub.groupby(['dataset', 'value'])['MAE'].mean().unstack('dataset')
            if not pivot.empty:
                im = ax.imshow(pivot.values, cmap='YlOrRd', aspect='auto')
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels(pivot.columns, fontsize=9)
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels([f'{v:.3f}' if isinstance(v,float) else str(v) for v in pivot.index], fontsize=9)
                ax.set_title(f'{param} Sensitivity (MAE)', fontsize=12, fontweight='bold')
                ax.set_xlabel('Dataset', fontsize=10)
                ax.set_ylabel(param, fontsize=10)
                plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig4_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Fig 5: Uncertainty visualization
    print("  Fig 5: Uncertainty")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, dataset in enumerate(config.DATASETS):
        ax = axes[idx//2, idx%2]
        config.set_seed(42)
        train_loader, val_loader, test_loader, scaler, feature_cols = create_dataloaders(dataset, 96)
        model = build_model('detsf', 96, 96, len(feature_cols), d_model=128, n_heads=4, num_layers=3, d_ff=256, dropout=0.1, kernel_size=7, lambda_reg=0.01)
        model, _ = train_model(model, train_loader, val_loader, is_probabilistic=True)
        model.eval()
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(DEVICE)
                mu, v, alpha, beta = model(x)
                targets = y[:, :, -1].to(DEVICE)
                mu_np = mu[:50, :].cpu().numpy().flatten()
                target_np = targets[:50, :].cpu().numpy().flatten()
                from models import der_prediction_interval
                lower, upper = der_prediction_interval(mu[:50, :], v[:50, :], alpha[:50, :], beta[:50, :])
                lower = lower.flatten(); upper = upper.flatten()
                t = np.arange(len(mu_np))
                ax.plot(t, target_np, 'k-', label='Actual', lw=1.5)
                ax.plot(t, mu_np, 'b-', label='Predicted', lw=1.5)
                ax.fill_between(t, lower, upper, alpha=0.3, color='blue', label='95% PI')
                ax.set_title(dataset, fontsize=12, fontweight='bold')
                ax.set_xlabel('Time Step', fontsize=10)
                ax.set_ylabel('OT Value', fontsize=10)
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
                break
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig5_uncertainty.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Fig 6: Prediction vs Actual
    print("  Fig 6: Prediction vs Actual")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, dataset in enumerate(config.DATASETS):
        ax = axes[idx//2, idx%2]
        config.set_seed(42)
        train_loader, val_loader, test_loader, scaler, feature_cols = create_dataloaders(dataset, 96)
        model = build_model('detsf', 96, 96, len(feature_cols), d_model=128, n_heads=4, num_layers=3, d_ff=256, dropout=0.1, kernel_size=7, lambda_reg=0.01)
        model, _ = train_model(model, train_loader, val_loader, is_probabilistic=True)
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(DEVICE)
                mu, _, _, _ = model(x)
                targets = y[:, :, -1].to(DEVICE)
                all_preds.append(mu.cpu().numpy().flatten())
                all_targets.append(targets.cpu().numpy().flatten())
        preds = np.concatenate(all_preds)[:500]
        targets = np.concatenate(all_targets)[:500]
        from data_loader import inverse_transform_target
        preds_inv = inverse_transform_target(preds, scaler, feature_cols)
        targets_inv = inverse_transform_target(targets, scaler, feature_cols)
        ax.scatter(targets_inv, preds_inv, alpha=0.3, s=10)
        lim_min = min(targets_inv.min(), preds_inv.min())
        lim_max = max(targets_inv.max(), preds_inv.max())
        ax.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', lw=2, label='Ideal')
        ax.set_xlabel('Actual', fontsize=10)
        ax.set_ylabel('Predicted', fontsize=10)
        ax.set_title(dataset, fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, 'fig6_prediction.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("  Done.")


# =============================================================================
# Main
# =============================================================================

def main():
    total_start = time.time()

    # 1. Main comparison
    print("\n" + "="*70)
    print("MAIN COMPARISON")
    print("="*70)
    main_list = build_main_comparison_list()
    main_df = run_experiments_with_resume(
        'main_comparison', main_list,
        os.path.join(config.TABLES_DIR, 'main_comparison.csv')
    )

    # 2. Ablation
    print("\n" + "="*70)
    print("ABLATION STUDY")
    print("="*70)
    abl_list = build_ablation_list()
    abl_df = run_experiments_with_resume(
        'ablation', abl_list,
        os.path.join(config.TABLES_DIR, 'ablation_results.csv')
    )

    # 3. Sensitivity
    print("\n" + "="*70)
    print("SENSITIVITY ANALYSIS")
    print("="*70)
    sens_list = build_sensitivity_list()
    # Split sensitivity by parameter for separate CSVs
    sens_df_all = run_experiments_with_resume(
        'sensitivity_all', sens_list,
        os.path.join(config.TABLES_DIR, 'sensitivity_all.csv')
    )
    # Save separate CSVs for each parameter (using requested filenames)
    param_names = {
        'kernel_size': 'sensitivity_kernel.csv',
        'lambda_reg': 'sensitivity_lambda.csv',
        'd_model': 'sensitivity_dmodel.csv',
        'n_heads': 'sensitivity_heads.csv',
    }
    for param, fname in param_names.items():
        sub = sens_df_all[sens_df_all['param'] == param]
        if not sub.empty:
            sub.to_csv(os.path.join(config.TABLES_DIR, fname), index=False)

    # 4. Statistics
    stat_df = run_statistical_tests(main_df)

    # 5. Complexity
    comp_df = run_complexity_analysis()

    # 6. Plots
    generate_all_plots(main_df, abl_df, sens_df_all)

    total_elapsed = time.time() - total_start
    print("\n" + "="*70)
    print(f"ALL EXPERIMENTS COMPLETE in {total_elapsed/3600:.2f} hours")
    print("="*70)

    # Print summary
    print("\nDE-TSF Summary:")
    summary = main_df[main_df['model'] == 'DE-TSF'].groupby('dataset')[['MAE', 'RMSE', 'R2']].agg(['mean', 'std'])
    print(summary)


if __name__ == '__main__':
    main()
