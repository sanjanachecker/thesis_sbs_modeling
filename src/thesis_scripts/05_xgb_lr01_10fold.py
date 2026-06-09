"""
XGB_lr01 | Top30 — 10-Fold Stratified CV
==========================================
Runs the winning model configuration from the 44-model sweep under
stratified 10-fold CV and reports:
  - Per-fold and mean Cohen's Kappa
  - Per-class precision, recall, F1 (pooled across all folds)
  - Pooled confusion matrix (counts + row-normalized %)
  - Saved confusion matrix plot

Visualizations, docs, and formatting by Claude.
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    cohen_kappa_score, classification_report,
    confusion_matrix, accuracy_score
)
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

MAIN_CSV        = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_complete_covariates_fixed_1229.csv'
UPSAMPLED_CSV   = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_upsampled_points_with_covariates_fixed.csv'
OUTPUT_DIR      = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/results_xgb_lr01_10fold'

RANDOM_STATE = 42
N_FOLDS      = 10
CLASS_NAMES  = ['unburned', 'low', 'moderate', 'high']
LABEL_MAP    = {'unburned': 0, 'low': 1, 'moderate': 2, 'high': 3}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

TOP_30_FEATURES = [
    'dnbr', 'dndvi', 'dndbi', 'dbsi', 'nbr', 'bsi', 'ndvi', 'ndbi',
    'meanelev_32', 'wc_bio19', 'nirBand', 'wc_bio05', 'rdgh_6', 'blueBand',
    'minelev_4', 'greenBand', 'wc_bio06', 'swir2Band', 'pisrdif_2021-11-22',
    'pisrdif_2021-12-22', 'stddevelev_32', 'maxc_2', 'wc_bio12', 'wc_bio07',
    'dmndwi', 'wc_bio18', 'wc_bio17', 'wc_bio02', 'vd_5', 'planc_32'
]

XGB_PARAMS = {
    'n_estimators'    : 1000,
    'max_depth'       : 6,
    'learning_rate'   : 0.01,
    'subsample'       : 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'objective'       : 'multi:softprob',
    'num_class'       : 4,
    'random_state'    : RANDOM_STATE,
    'n_jobs'          : -1,
    'eval_metric'     : 'mlogloss',
}

def load_data():
    df_main = pd.read_csv(MAIN_CSV)
    df_main['SBS'] = df_main['SBS'].replace({'mod': 'moderate'})
    df_main = df_main[df_main['SBS'].isin(CLASS_NAMES)]

    df_up = pd.read_csv(UPSAMPLED_CSV)
    df_up['SBS'] = df_up['SBS'].replace({'mod': 'moderate'})
    df_up = df_up[df_up['SBS'].isin(CLASS_NAMES)]

    common = list(set(df_main.columns) & set(df_up.columns))
    df = pd.concat([df_main[common], df_up[common]], ignore_index=True)
    df['SBS'] = df['SBS'].replace({'mod': 'moderate'})
    df = df[df['SBS'].isin(CLASS_NAMES)].copy()

    print(f"Loaded {len(df)} samples")
    for cls in CLASS_NAMES:
        n = (df['SBS'] == cls).sum()
        print(f"  {cls:12s}: {n:5d} ({n/len(df)*100:.1f}%)")
    return df


def plot_confusion_matrix(cm, title, save_path):
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annots = np.empty_like(cm, dtype=object)
    for i in range(4):
        for j in range(4):
            annots[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    sns.heatmap(
        cm_pct, annot=annots, fmt='', cmap='Blues',
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        linewidths=1.0, linecolor='#cccccc', ax=ax,
        cbar_kws={'label': 'Percentage (%)', 'shrink': 0.8},
        vmin=0, vmax=100,
        annot_kws={'size': 12, 'weight': 'bold'}
    )
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Predicted Class', fontsize=11, fontweight='bold', labelpad=8)
    ax.set_ylabel('True Class', fontsize=11, fontweight='bold', labelpad=8)
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data()
    available = [f for f in TOP_30_FEATURES if f in df.columns]
    print(f"\nUsing {len(available)} of 30 features")

    X = df[available].fillna(df[available].median()).values.astype('float32')
    X = np.where(np.isnan(X) | np.isinf(X), 0.0, X)
    y_str = df['SBS'].values
    y     = np.array([LABEL_MAP[s] for s in y_str])

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_kappas       = []
    fold_accuracies   = []
    all_y_true        = []
    all_y_pred        = []

    print(f"\n{'='*60}")
    print(f"XGB_lr01 | Top30 — {N_FOLDS}-Fold Stratified CV")
    print(f"{'='*60}")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        sw = compute_sample_weight('balanced', y_tr)
        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(X_tr, y_tr, sample_weight=sw)

        y_pred = model.predict(X_val)

        kappa = cohen_kappa_score(y_val, y_pred)
        acc   = accuracy_score(y_val, y_pred)
        fold_kappas.append(kappa)
        fold_accuracies.append(acc)
        all_y_true.extend(y_val.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(f"  Fold {fold:2d}: κ = {kappa:.4f}  acc = {acc:.4f}")

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Mean κ : {np.mean(fold_kappas):.4f} ± {np.std(fold_kappas):.4f}")
    print(f"Min κ  : {np.min(fold_kappas):.4f}   Max κ: {np.max(fold_kappas):.4f}")
    print(f"Mean accuracy: {np.mean(fold_accuracies):.4f}")

    print(f"\n{'='*60}")
    print("POOLED CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(classification_report(
        all_y_true, all_y_pred,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        digits=4
    ))
    print(f"Pooled κ        : {cohen_kappa_score(all_y_true, all_y_pred):.4f}")
    print(f"Pooled accuracy : {accuracy_score(all_y_true, all_y_pred):.4f}")

    cm     = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1, 2, 3])
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    print(f"\n{'='*60}")
    print("ROW-NORMALIZED CONFUSION MATRIX")
    print(f"{'='*60}")
    print(f"{'':12s} {'unburned':>11} {'low':>8} {'moderate':>11} {'high':>8}")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"{cls:12s} {cm_pct[i,0]:>10.1f}% {cm_pct[i,1]:>6.1f}% {cm_pct[i,2]:>10.1f}% {cm_pct[i,3]:>6.1f}%")

    plot_confusion_matrix(
        cm,
        title='XGB_lr01 | Top30 — Pooled 10-Fold Stratified CV Confusion Matrix',
        save_path=f'{OUTPUT_DIR}/confusion_matrix_10fold.png'
    )

    fold_df = pd.DataFrame({
        'fold': range(1, N_FOLDS + 1),
        'kappa': fold_kappas,
        'accuracy': fold_accuracies
    })
    fold_df.to_csv(f'{OUTPUT_DIR}/fold_kappas.csv', index=False)
    print(f"Saved: {OUTPUT_DIR}/fold_kappas.csv")


if __name__ == '__main__':
    main()
