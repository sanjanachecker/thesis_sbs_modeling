"""
10-Fold CV: Cross-Architecture Comparison
==========================================
Produces two horizontal bar charts:
  1. Mean accuracy across 10 folds
  2. Mean Cohen's kappa across 10 folds

XGBoost results from fold_kappas.csv; CNN/MLP/Hybrid from cv_results.json.

Visualizations, docs, and formatting by Claude.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────────
XGB_CSV      = 'real_results_xgb_lr01_10fold/fold_kappas.csv'
DL_JSON      = 'results_cv10/cv_results.json'
OUT_ACCURACY = 'real_results_xgb_lr01_top30/10fold_accuracy_comparison.png'
OUT_KAPPA    = 'real_results_xgb_lr01_top30/10fold_kappa_comparison.png'

# ── Load data ─────────────────────────────────────────────────────────────────
xgb_df = pd.read_csv(XGB_CSV).dropna()

with open(DL_JSON) as f:
    dl = json.load(f)

# ── Model fold arrays (order: worst → best so best is on top) ─────────────────
acc_models = {
    'MLP':            np.array(dl['MLP']['accuracy_per_fold']),
    'CNN':            np.array(dl['CNN']['accuracy_per_fold']),
    'Hybrid CNN+MLP': np.array(dl['Hybrid']['accuracy_per_fold']),
    'XGBoost':        xgb_df['accuracy'].values,
}

kappa_models = {
    'MLP':            np.array(dl['MLP']['kappa_per_fold']),
    'CNN':            np.array(dl['CNN']['kappa_per_fold']),
    'Hybrid CNN+MLP': np.array(dl['Hybrid']['kappa_per_fold']),
    'XGBoost':        xgb_df['kappa'].values,
}

# ── Colours ───────────────────────────────────────────────────────────────────
GREY   = '#7F9196'
ORANGE = '#C0502A'

# ── Shared plot function ──────────────────────────────────────────────────────
def plot_chart(models_dict, xlabel, title, out_path):
    names  = list(models_dict.keys())
    vals   = list(models_dict.values())
    means  = np.array([v.mean() for v in vals])
    stds   = np.array([v.std()  for v in vals])
    colors = [GREY] * (len(names) - 1) + [ORANGE]  # last entry = XGBoost

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    y          = np.arange(len(names))
    bar_height = 0.55

    ax.barh(y, means, height=bar_height,
            color=colors, zorder=3,
            xerr=stds,
            error_kw=dict(ecolor='#444444', capsize=4,
                          capthick=1.4, elinewidth=1.4, zorder=5))

    # Mean value labels at the end of each bar
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.004, i,
                f'{m:.3f}',
                va='center', ha='left',
                fontsize=10, fontweight='bold',
                color=ORANGE if i == len(names) - 1 else '#2C2C2C')

    # Axes styling
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=13)
    ax.xaxis.grid(True, color='#E0E0E0', linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#CCCCCC')
    ax.tick_params(axis='both', which='both', length=0)
    ax.xaxis.set_tick_params(labelsize=11)

    x_min = min(m - s for m, s in zip(means, stds)) - 0.05
    x_max = max(m + s for m, s in zip(means, stds)) + 0.10
    ax.set_xlim(x_min, x_max)

    ax.set_xlabel(xlabel, fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=14, color='#1A2533')

    legend_patches = [
        mpatches.Patch(color=GREY,   label='Deep Learning'),
        mpatches.Patch(color=ORANGE, label='XGBoost'),
    ]
    ax.legend(handles=legend_patches, loc='lower right',
              frameon=False, fontsize=11)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')
    plt.show()

# ── Generate both plots ───────────────────────────────────────────────────────
plot_chart(
    acc_models,
    xlabel   = 'Accuracy (10-Fold CV)',
    title    = '10-Fold CV: Cross-Architecture Comparison',
    out_path = OUT_ACCURACY,
)

plot_chart(
    kappa_models,
    xlabel   = "Cohen's Kappa (10-Fold CV)",
    title    = "10-Fold CV: Cross-Architecture Comparison",
    out_path = OUT_KAPPA,
)
