# Wildfire Burn Severity Classification

Predicts post-fire burn severity class — **Unburned / Low / Moderate / High** — from satellite imagery and environmental covariates for California wildfires.

---

## Overview

This repository contains the modeling pipeline for a master's thesis comparing tree-based and deep learning approaches to burn severity classification. Two complementary evaluation frameworks are used:

- **10-Fold Stratified Cross-Validation** — tests generalization on held-out sample splits
- **Leave-One-Fire-Out (LOFO) CV** — tests generalization to entirely unseen fires

---

## Data

| File | Description |
|------|-------------|
| `data/real_all_fires_complete_covariates_fixed_1229.csv` | Main dataset: ~50 fires, full covariate set |
| `data/real_all_fires_upsampled_points_with_covariates_fixed.csv` | Minority-class upsampled points (concatenated during training) |

Classes: `unburned`, `low`, `moderate`, `high`  
Combined training set: ~3,200 samples across ~50 California fires  
Features: 193 total (spectral, spectral indices, burn indices, terrain, climate); top-30 subset used for best models

**Top-30 features** (selected via feature importance from `01_feature_importance.py`):
`dnbr, dndvi, dndbi, dbsi, nbr, bsi, ndvi, ndbi, meanelev_32, wc_bio19, nirBand, wc_bio05, rdgh_6, blueBand, minelev_4, greenBand, wc_bio06, swir2Band, pisrdif_*, stddevelev_32, maxc_2, wc_bio12, wc_bio07, dmndwi, wc_bio18, wc_bio17, wc_bio02, vd_5, planc_32`

---

## Project Structure

```
sbs_modeling/
├── data/                          # Training CSVs
├── src/
│   ├── thesis_scripts/
│   │   ├── 01_feature_importance.py     # RF-based feature importance
│   │   ├── 02_rf_tuning.py              # Random forest hyperparameter tuning
│   │   ├── 04_xgb_cvlofo.py             # XGBoost LOFO CV + final model export
│   │   ├── 05_xgb_lr01_10fold.py        # XGBoost 10-fold CV
│   │   ├── hybrid_10fold.py             # Deep learning 10-fold CV (CNN, MLP, Hybrid)
│   │   ├── plot_10fold_comparison.py    # Cross-model comparison plots
│   │   └── analyze_fire_class_counts.py # Per-fire class distribution analysis
│   ├── features/
│   │   ├── tsne_overlap.py              # t-SNE class separability analysis
│   │   ├── mod_vs_high_features.py      # Moderate vs. high class feature analysis
│   │   ├── compute_overlap.py           # Class overlap metrics
│   │   └── plot_class_imbalance.py      # Class distribution visualization
│   └── old_scripts/                     # Earlier experiments
├── real_results_cv10/             # Deep learning 10-fold results (CNN, MLP, Hybrid)
├── real_results_xgb_lr01_10fold/  # XGBoost 10-fold results
├── real_results_xgb_lr01_top30/   # XGBoost LOFO results
├── real_results_44model_search/   # 44-model grid search results
├── real_gee_models_xgb_lr01_top30/ # Exported TF SavedModel for GEE
└── src/models/                    # Saved RF .joblib models
```

---

## Models

### XGBoost (Best Configuration)
**Script:** `src/thesis_scripts/05_xgb_lr01_10fold.py` and `04_xgb_cvlofo.py`

Best config identified via a 44-model grid search (`real_results_44model_search/`):
- `n_estimators=1000, max_depth=6, learning_rate=0.01`
- `subsample=0.8, colsample_bytree=0.8, min_child_weight=3`
- Balanced sample weights
- Top-30 features

### Deep Learning (CNN, MLP, Hybrid)
**Script:** `src/thesis_scripts/hybrid_10fold.py`

Three architectures trained with TensorFlow/Keras on TFRecord patch data:
- **CNN** — 33×33 pixel spatial patches, 16 bands (pre/post Landsat + spectral indices)
- **MLP** — 30 tabular covariates (same top-30 feature set)
- **Hybrid CNN+MLP** — fused CNN and MLP branches concatenated before final classifier

All models use: early stopping (patience=15), ReduceLROnPlateau, class-weighted cross-entropy, batch normalization, dropout.

---

## Results

### XGBoost — 10-Fold Stratified CV

| Metric | Value |
|--------|-------|
| Mean Cohen's Kappa | **0.610 ± 0.025** |
| Mean Accuracy | **71.9%** |
| Kappa range | 0.568 – 0.647 |

Per-fold kappas: `0.568, 0.579, 0.647, 0.620, 0.633, 0.624, 0.608, 0.585, 0.623, 0.614`

---

### Deep Learning — 10-Fold Stratified CV

| Model | Mean κ ± Std | Mean Accuracy | Macro F1 |
|-------|-------------|---------------|----------|
| CNN | 0.512 ± 0.068 | 63.8% | 0.610 |
| MLP | 0.517 ± 0.040 | 64.3% | 0.618 |
| **Hybrid CNN+MLP** | **0.548 ± 0.047** | **66.4%** | **0.633** |

**Per-class performance (aggregated, Hybrid model):**

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Unburned | 0.894 | 0.864 | 0.879 |
| Low | 0.501 | 0.743 | 0.598 |
| Moderate | 0.749 | 0.383 | 0.506 |
| High | 0.452 | 0.697 | 0.548 |

---

### XGBoost — Leave-One-Fire-Out (LOFO) CV

Evaluates generalization to **unseen fires** (train on all-but-one, test on held-out fire). 50 fires evaluated.

| Metric | Value |
|--------|-------|
| Mean per-fire κ | **0.471 ± 0.245** |
| Median per-fire κ | **0.463** |
| κ range | −0.053 – 1.000 |
| Mean accuracy (per fire) | 64.8% |

**Mean per-class recall across fires:**

| Class | Mean Recall |
|-------|-------------|
| Unburned | 0.823 |
| Moderate | 0.576 |
| Low | 0.364 |
| **High** | **0.123** |

High inter-fire variance reflects heterogeneity in fire size and class distribution. High-severity recall is low on average, driven by fires where high-severity pixels are rare or absent. Best-performing fires (κ > 0.65): `hennessey_2020, river_2020, eiler_2014, franklin_2024, palisades_2025`.

---

### 44-Model Grid Search (10-Fold, XGBoost)

Compared XGBoost, ExtraTrees, Random Forest, and GBM variants across feature subsets (Top30, Top50, Top75, All) and hyperparameter configs. Sorted by composite score (kappa + high recall):

| Rank | Model | Features | Mean κ | Mean High Recall |
|------|-------|----------|--------|-----------------|
| 1 | XGB_lr01 | Top30 | 0.610 | 0.637 |
| 2 | ExtraTrees_tuned | Top30 | 0.612 | 0.612 |
| 3 | XGB_default | Top30 | 0.617 | 0.602 |
| 4 | XGB_shallow | Top30 | 0.582 | 0.656 |

**XGB_lr01 + Top30** selected as best overall due to highest composite score (kappa + high-severity recall).

---

## Outputs

| Directory | Contents |
|-----------|----------|
| `real_results_cv10/` | DL 10-fold: kappa boxplots, confusion matrices, per-class metrics, `cv_results.json` |
| `real_results_xgb_lr01_10fold/` | XGBoost 10-fold: confusion matrix, `fold_kappas.csv` |
| `real_results_xgb_lr01_top30/` | LOFO: per-fire kappa bar chart, kappa distribution, scatter plots, `lofo_per_fire_results.csv` |
| `real_results_44model_search/` | Full model comparison CSV and plot |
| `real_gee_models_xgb_lr01_top30/` | TF SavedModel + metadata for Google Earth Engine inference |

---

## Environment

```bash
# Install dependencies
pip install xgboost scikit-learn pandas numpy matplotlib seaborn tensorflow joblib

# Run XGBoost LOFO CV + export
python src/thesis_scripts/04_xgb_cvlofo.py

# Run XGBoost 10-fold CV
python src/thesis_scripts/05_xgb_lr01_10fold.py

# Run deep learning 10-fold CV (requires TFRecord patches in fire_patches5/)
python src/thesis_scripts/hybrid_10fold.py
```