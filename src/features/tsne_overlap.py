"""
t-SNE Overlap Visualization Script
===================================
Applies t-SNE (t-Distributed Stochastic Neighbor Embedding) to project the high-dimensional
feature space into 2D, visualizing the overlap between different Burn Severity (SBS) classes.

It generates two main comparison figures:
1. All 4 classes ('unburned', 'low', 'moderate', 'high')
2. Moderate vs. High classes only

For each figure, it compares using:
- All numerical features (excluding metadata/coordinates)
- Top 30 features (defined in compute_overlap.py)

Saves the output plots and prints quantitative separation metrics (Silhouette Score).

Visualizations, docs, and formatting by Claude.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

MAIN_CSV = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_complete_covariates_fixed_1229.csv'
OLD_UPSAMPLED_CSV = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_upsampled_points_with_covariates_fixed.csv'
OUTPUT_DIR = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/results_mod_vs_high'

CLASS_NAMES = ['unburned', 'low', 'moderate', 'high']

TOP_30_FEATURES = [
    'dnbr', 'dndvi', 'dndbi', 'dbsi', 'nbr', 'bsi', 'ndvi', 'ndbi',
    'meanelev_32', 'wc_bio19', 'nirBand', 'wc_bio05', 'rdgh_6', 'blueBand',
    'minelev_4', 'greenBand', 'wc_bio06', 'swir2Band', 'pisrdif_2021-11-22',
    'pisrdif_2021-12-22', 'stddevelev_32', 'maxc_2', 'wc_bio12', 'wc_bio07',
    'dmndwi', 'wc_bio18', 'wc_bio17', 'wc_bio02', 'vd_5', 'planc_32'
]

# Color Palette
COLORS_4_CLASSES = {
    'unburned': '#2ecc71',  # emerald green
    'low': '#3498db',       # peter river blue
    'moderate': '#f39c12',  # orange
    'high': '#e74c3c'       # alizarin red
}

# Moderate vs High Palette
COLORS_2_CLASSES = {
    'moderate': '#f39c12',  # orange
    'high': '#e74c3c'       # red
}

def load_data():
    """Load and combine the main and upsampled datasets, matching compute_overlap.py."""
    print("Loading datasets...")
    df_main = pd.read_csv(MAIN_CSV)
    df_main['SBS'] = df_main['SBS'].replace({'mod': 'moderate'})
    df_main = df_main[df_main['SBS'].isin(CLASS_NAMES)].copy()

    df_up = pd.read_csv(OLD_UPSAMPLED_CSV)
    df_up['SBS'] = df_up['SBS'].replace({'mod': 'moderate'})
    df_up = df_up[df_up['SBS'].isin(CLASS_NAMES)].copy()

    common_cols = list(set(df_main.columns) & set(df_up.columns))
    df = pd.concat([df_main[common_cols], df_up[common_cols]], ignore_index=True)
    df['SBS'] = df['SBS'].replace({'mod': 'moderate'})
    df = df[df['SBS'].isin(CLASS_NAMES)].copy()

    print(f"Combined Dataset Size: {len(df)} rows")
    for cls in CLASS_NAMES:
        count = (df['SBS'] == cls).sum()
        print(f"  {cls:12s}: {count:5d} ({count/len(df)*100:.1f}%)")

    return df

def get_feature_lists(df):
    """Identify all numerical features and filter out metadata/coordinates."""
    metadata_cols = {
        'sbs', 'fire_year', 'fire', 'source', 'data_source', 'pointx', 'pointy',
        '.geo', 'system:index', 'label', 'latitude', 'longitude', 'lat', 'lon', 'x', 'y'
    }
    all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    all_features = [c for c in all_numeric if c.lower() not in metadata_cols]
    
    # Filter TOP_30 to only those present in df
    top_30_available = [f for f in TOP_30_FEATURES if f in df.columns]
    
    print(f"Features found in dataset:")
    print(f"  Total numerical features:  {len(all_features)}")
    print(f"  Top 30 features available: {len(top_30_available)}")
    
    return all_features, top_30_available

def preprocess_features(df, features):
    """Fill NaNs, handle infs, and scale features for t-SNE."""
    X = df[features].copy()
    
    # Impute missing values with median
    medians = X.median()
    X = X.fillna(medians)
    
    # Replace infs and fill any remaining NaNs (if median was NaN)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0.0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled

def run_tsne(X, perplexity=40, random_state=42):
    """Run t-SNE on high-dimensional data."""
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state, n_jobs=-1)
    X_embedded = tsne.fit_transform(X)
    return X_embedded

def plot_comparison(df, X_all_tsne, X_top30_tsne, classes_to_plot, title, colors, save_name):
    """Generate a high-quality side-by-side plot comparing t-SNE of All Features vs Top 30 Features."""
    # Filter indices for classes_to_plot
    indices = df['SBS'].isin(classes_to_plot)
    df_filtered = df[indices].copy()
    
    X_all_filtered = X_all_tsne[indices]
    X_top30_filtered = X_top30_tsne[indices]
    
    # Create the figures
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=False, sharey=False)
    
    configs = [
        ("All Features", X_all_filtered, axes[0]),
        ("Top 30 Features", X_top30_filtered, axes[1])
    ]
    
    for label, coords, ax in configs:
        # Calculate silhouette score (using t-SNE coordinate space)
        # It tells us how clustered/separated the classes are in the projection
        labels = df_filtered['SBS'].values
        try:
            sil_score = silhouette_score(coords, labels)
            score_text = f"Silhouette Score: {sil_score:.3f}"
        except Exception:
            score_text = "Silhouette Score: N/A"
            
        # Draw scatter points
        for cls in classes_to_plot:
            cls_mask = (labels == cls)
            ax.scatter(
                coords[cls_mask, 0],
                coords[cls_mask, 1],
                color=colors[cls],
                label=cls,
                alpha=0.6,
                edgecolors='none',
                s=20
            )
            
            # Add subtle density/contour lines to show center of concentration
            # only if there are enough points
            if cls_mask.sum() > 10:
                try:
                    sns.kdeplot(
                        x=coords[cls_mask, 0],
                        y=coords[cls_mask, 1],
                        ax=ax,
                        color=colors[cls],
                        levels=3,
                        alpha=0.4,
                        linewidths=1.5
                    )
                except Exception:
                    pass

        # Formatting
        ax.set_title(f"{label}\n{score_text}", fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel("t-SNE Dimension 1", fontsize=11)
        ax.set_ylabel("t-SNE Dimension 2", fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.legend(title="SBS Class", title_fontsize=11, fontsize=10, loc='best')
        
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(OUTPUT_DIR, save_name)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")
    
    # Print numerical silhouette scores
    for label, coords, _ in configs:
        labels = df_filtered['SBS'].values
        try:
            sil_score = silhouette_score(coords, labels)
            print(f"  {label} ({len(classes_to_plot)} classes) - Silhouette Score: {sil_score:.4f}")
        except Exception:
            pass

def main():
    print("=" * 80)
    print("t-SNE OVERLAP VISUALIZATION FOR BURN SEVERITY (SBS)")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    df = load_data()
    
    all_features, top_30_features = get_feature_lists(df)
    
    print("\n[Step 1/4] Preprocessing features for All Classes...")
    X_all_scaled = preprocess_features(df, all_features)
    X_top30_scaled = preprocess_features(df, top_30_features)
    
    print("[Step 2/4] Running t-SNE projection (All Classes)...")
    X_all_tsne = run_tsne(X_all_scaled, perplexity=40)
    X_top30_tsne = run_tsne(X_top30_scaled, perplexity=40)
    
    print("\n[Step 3/4] Generating plots for All Classes...")
    print("Separation metrics for All Classes:")
    plot_comparison(
        df=df,
        X_all_tsne=X_all_tsne,
        X_top30_tsne=X_top30_tsne,
        classes_to_plot=CLASS_NAMES,
        title="t-SNE Feature Projection - All Classes Comparison",
        colors=COLORS_4_CLASSES,
        save_name="tsne_all_classes.png"
    )
    
    print("\n[Step 4/4] Preprocessing and running t-SNE for Moderate vs. High specifically...")
    df_binary = df[df['SBS'].isin(['moderate', 'high'])].copy()
    
    X_all_bin_scaled = preprocess_features(df_binary, all_features)
    X_top30_bin_scaled = preprocess_features(df_binary, top_30_features)
    
    X_all_bin_tsne = run_tsne(X_all_bin_scaled, perplexity=40)
    X_top30_bin_tsne = run_tsne(X_top30_bin_scaled, perplexity=40)
    
    print("Separation metrics for Moderate vs. High (tailored t-SNE):")
    plot_comparison(
        df=df_binary,
        X_all_tsne=X_all_bin_tsne,
        X_top30_tsne=X_top30_bin_tsne,
        classes_to_plot=['moderate', 'high'],
        title="t-SNE Feature Projection - Moderate vs. High Comparison",
        colors=COLORS_2_CLASSES,
        save_name="tsne_moderate_vs_high.png"
    )
    
    print("\n" + "=" * 80)
    print(f"Done! Plots successfully saved in output directory:\n  {OUTPUT_DIR}")
    print("=" * 80)

if __name__ == '__main__':
    main()
