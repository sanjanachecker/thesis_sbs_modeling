import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_complete_covariates_fixed_1229.csv')
df['SBS'] = df['SBS'].replace({'mod': 'moderate'})

# Filter to moderate and high only
df_binary = df[df['SBS'].isin(['moderate', 'high'])].copy()
print(f"Moderate: {(df_binary['SBS']=='moderate').sum()}, High: {(df_binary['SBS']=='high').sum()}")

TOP_30_PLUS_COORDS = [
    'dnbr', 'dndvi', 'dndbi', 'dbsi', 'nbr', 'bsi', 'ndvi', 'ndbi',
    'meanelev_32', 'wc_bio19'  # added
]

FEATURE_NAME_MAP = {
    'dnbr': 'differenced Normalized Burn Ratio (dNBR)',
    'dndvi': 'differenced Normalized Difference Vegetation Index (dNDVI)',
    'dndbi': 'differenced Normalized Difference Built-up Index (dNDBI)',
    'dbsi': 'differenced Bare Soil Index (dBSI)',
    'nbr': 'Normalized Burn Ratio (post-fire) (NBR)',
    'bsi': 'Bare Soil Index (post-fire) (BSI)',
    'ndvi': 'Normalized Difference Vegetation Index (post-fire) (NDVI)',
    'ndbi': 'Normalized Difference Built-up Index (post-fire) (NDBI)',
    'meanelev_32': 'mean elevation within a 32-pixel neighborhood (meanelev_32)',
    'wc_bio19': 'WorldClim Bioclimatic Variable 19 (wc_bio19)'
}

available = [f for f in TOP_30_PLUS_COORDS if f in df_binary.columns]
X = df_binary[available].fillna(df_binary[available].median()).values.astype(np.float32)
X = np.where(np.isnan(X) | np.isinf(X), 0.0, X)
y = (df_binary['SBS'] == 'high').astype(int).values

rf = RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X, y)

# Plot importance
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(15, 9))
plt.bar(range(len(available)), importances[indices], color='#3498db', edgecolor='black', alpha=0.85)
display_labels = [FEATURE_NAME_MAP.get(available[i], available[i]) for i in indices]
plt.xticks(range(len(available)), display_labels, rotation=45, ha='right', fontsize=12, fontweight='bold')
plt.yticks(fontsize=11)
plt.ylabel('Random Forest Importance Score', fontsize=14, fontweight='bold', labelpad=12)
plt.title('Binary Moderate vs High — Feature Importance', fontsize=18, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/results_mod_vs_high/binary_mod_high_importance.png', dpi=200, bbox_inches='tight')
plt.close()

# Save individual overlapping KDE distribution plots (moderate vs high)
from scipy import stats as sp_stats

output_dir = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/results_mod_vs_high/feature_distributions'
os.makedirs(output_dir, exist_ok=True)

COLOR_MOD  = '#F4A460'   # sandy orange  — moderate
COLOR_HIGH = '#CD5C5C'   # indian red    — high

for rank, idx in enumerate(indices):
    feat = available[idx]
    imp  = importances[idx]
    display_name = FEATURE_NAME_MAP.get(feat, feat)

    mod_vals  = df_binary.loc[df_binary['SBS'] == 'moderate', feat].dropna()
    high_vals = df_binary.loc[df_binary['SBS'] == 'high',     feat].dropna()

    # KS statistic
    ks_stat, _ = sp_stats.ks_2samp(mod_vals, high_vals)

    # Cohen's d
    pooled_std = np.sqrt((mod_vals.std()**2 + high_vals.std()**2) / 2)
    cohens_d   = abs(mod_vals.mean() - high_vals.mean()) / pooled_std if pooled_std > 0 else 0.0

    fig, ax = plt.subplots(figsize=(9.5, 6))

    sns.kdeplot(mod_vals,  ax=ax, fill=True,  color=COLOR_MOD,  alpha=0.45, linewidth=2.0, label='moderate')
    sns.kdeplot(high_vals, ax=ax, fill=True,  color=COLOR_HIGH, alpha=0.45, linewidth=2.0, label='high')
    # Overlap is naturally rendered by the alpha blending of the two fills

    ax.set_xlabel(display_name, fontsize=13, fontweight='bold', labelpad=12)
    ax.set_ylabel('Density', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title(
        f'{display_name}\nKS={ks_stat:.3f}   Cohen\'s d={cohens_d:.3f}   RF importance={imp:.4f}',
        fontsize=14, fontweight='bold', pad=15
    )
    ax.tick_params(axis='both', which='major', labelsize=11)
    ax.legend(title='SBS Class', title_fontsize=12, fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()

    save_path = os.path.join(output_dir, f'{rank+1:02d}_{feat}_dist.png')
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")

print(f"\nAll per-feature plots saved to: {output_dir}")

print("\nTop 10 features for moderate/high separation:")
for i in range(10):
    feat_name = available[indices[i]]
    display_name = FEATURE_NAME_MAP.get(feat_name, feat_name)
    print(f"  {i+1:2d}. {display_name:80s} {importances[indices[i]]:.4f}")