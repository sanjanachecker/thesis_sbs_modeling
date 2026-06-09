import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 16
})

MAIN_CSV = 'data/real_all_fires_complete_covariates_fixed_1229.csv'
UPSAMPLED_CSV = 'data/real_all_fires_upsampled_points_with_covariates_fixed.csv'
OUTPUT_DIR = 'results/class_imbalance'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Standard SBS classes order and premium color palette
CLASS_ORDER = ['unburned', 'low', 'moderate', 'high']
CLASS_COLORS = {
    'unburned': '#2ecc71',  # emerald green
    'low': '#3498db',       # blue
    'moderate': '#f39c12',  # orange
    'high': '#e74c3c'       # red
}

def load_and_preprocess():
    print("Loading original dataset...")
    df_main = pd.read_csv(MAIN_CSV)
    
    print("Loading upsampled points...")
    df_up = pd.read_csv(UPSAMPLED_CSV)
    
    df_main['SBS'] = df_main['SBS'].replace({'mod': 'moderate'})
    df_up['SBS'] = df_up['SBS'].replace({'mod': 'moderate'})
    
    df_main = df_main[df_main['SBS'].isin(CLASS_ORDER)].copy()
    df_up = df_up[df_up['SBS'].isin(CLASS_ORDER)].copy()
    
    df_combined = pd.concat([df_main, df_up], ignore_index=True)
    
    return df_main, df_combined

def plot_single_distribution(df, title, filename, total_label="Total"):
    counts = df['SBS'].value_counts().reindex(CLASS_ORDER, fill_value=0)
    total = counts.sum()
    percentages = (counts / total) * 100
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    palette = [CLASS_COLORS[cls] for cls in CLASS_ORDER]
    bars = sns.barplot(
        x=counts.index, 
        y=counts.values, 
        hue=counts.index,
        palette=palette, 
        legend=False,
        ax=ax,
        edgecolor='black',
        linewidth=0.8,
        alpha=0.9
    )
    
    for i, bar in enumerate(bars.patches):
        val = int(counts.values[i])
        pct = percentages.values[i]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (total * 0.015),
            f"{val:,}\n({pct:.1f}%)",
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold',
            color='#2c3e50'
        )
        
    ax.set_title(f"{title}\n({total_label} Points = {total:,})", pad=20, fontweight='bold', color='#2c3e50')
    ax.set_xlabel("Soil Burn Severity (SBS) Class", labelpad=12, fontweight='bold')
    ax.set_ylabel("Number of Samples", labelpad=12, fontweight='bold')
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def plot_comparison(df_orig, df_comb):
    counts_orig = df_orig['SBS'].value_counts().reindex(CLASS_ORDER, fill_value=0)
    total_orig = counts_orig.sum()
    pct_orig = (counts_orig / total_orig) * 100
    
    counts_comb = df_comb['SBS'].value_counts().reindex(CLASS_ORDER, fill_value=0)
    total_comb = counts_comb.sum()
    pct_comb = (counts_comb / total_comb) * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    
    palette = [CLASS_COLORS[cls] for cls in CLASS_ORDER]
    bars_orig = sns.barplot(
        x=counts_orig.index, 
        y=counts_orig.values, 
        hue=counts_orig.index,
        palette=palette, 
        legend=False,
        ax=axes[0],
        edgecolor='black',
        linewidth=0.8,
        alpha=0.9
    )
    for i, bar in enumerate(bars_orig.patches):
        val = int(counts_orig.values[i])
        pct = pct_orig.values[i]
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(counts_comb.values) * 0.015),
            f"{val:,}\n({pct:.1f}%)",
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold',
            color='#2c3e50'
        )
    axes[0].set_title(f"Original Class Distribution\n(Total Points = {total_orig:,})", pad=15, fontweight='bold', color='#2c3e50')
    axes[0].set_xlabel("Soil Burn Severity (SBS) Class", labelpad=10, fontweight='bold')
    axes[0].set_ylabel("Number of Samples", labelpad=10, fontweight='bold')
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    
    bars_comb = sns.barplot(
        x=counts_comb.index, 
        y=counts_comb.values, 
        hue=counts_comb.index,
        palette=palette, 
        legend=False,
        ax=axes[1],
        edgecolor='black',
        linewidth=0.8,
        alpha=0.9
    )
    for i, bar in enumerate(bars_comb.patches):
        val = int(counts_comb.values[i])
        pct = pct_comb.values[i]
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(counts_comb.values) * 0.015),
            f"{val:,}\n({pct:.1f}%)",
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold',
            color='#2c3e50'
        )
    axes[1].set_title(f"Upsampled Class Distribution\n(Total Points = {total_comb:,})", pad=15, fontweight='bold', color='#2c3e50')
    axes[1].set_xlabel("Soil Burn Severity (SBS) Class", labelpad=10, fontweight='bold')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    
    plt.ylim(0, max(counts_comb.values) * 1.15)
    
    fig.suptitle("Comparison of Soil Burn Severity (SBS) Class Distributions", y=0.98, fontsize=16, fontweight='bold', color='#2c3e50')
    
    save_path = os.path.join(OUTPUT_DIR, "class_distribution_comparison.png")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def main():
    print("=" * 80)
    print("SBS CLASS DISTRIBUTION ANALYZER")
    print("=" * 80)
    
    df_orig, df_comb = load_and_preprocess()
    
    print("\nGenerating original distribution plot...")
    plot_single_distribution(
        df_orig, 
        title="Original Class Distribution", 
        filename="original_distribution.png",
        total_label="Original"
    )
    
    print("Generating upsampled distribution plot...")
    plot_single_distribution(
        df_comb, 
        title="Class Distribution after Upsampling (Unburned Class)", 
        filename="upsampled_distribution.png",
        total_label="Upsampled"
    )
    
    print("Generating distribution comparison plot...")
    plot_comparison(df_orig, df_comb)
    
    print("\n" + "=" * 80)
    print(f"Done! All visualization plots successfully saved in:\n  {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 80)

if __name__ == '__main__':
    main()
