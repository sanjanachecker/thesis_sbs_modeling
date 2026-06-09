"""
Per-Fire Class Count Analysis
==============================
Reads the main covariates CSV and outputs a table showing how many
samples of each burn severity class exist per fire.
Also generates a grouped bar chart comparing original vs upsampled
class distributions.

Visualizations, docs, and formatting by Claude.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_complete_covariates_fixed_1229.csv'
CLASS_NAMES = ['unburned', 'low', 'moderate', 'high']
LABEL_MAP   = {'unburned': 0, 'low': 1, 'moderate': 2, 'mod': 2, 'high': 3}

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df['SBS'] = df['SBS'].str.lower().replace({'mod': 'moderate'})
df = df[df['SBS'].isin(CLASS_NAMES)].copy()

fire_col = 'Fire_year' if 'Fire_year' in df.columns else 'fire'
print(f"Loaded {len(df)} samples across {df[fire_col].nunique()} fires\n")

# ── Per-fire class counts ─────────────────────────────────────────────────────
pivot = (
    df.groupby([fire_col, 'SBS'])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=CLASS_NAMES, fill_value=0)  # enforce column order
)

pivot['total'] = pivot.sum(axis=1)
pivot = pivot.sort_values('total', ascending=False)

# ── Pct columns ───────────────────────────────────────────────────────────────
for cls in CLASS_NAMES:
    pivot[f'{cls}_pct'] = (pivot[cls] / pivot['total'] * 100).round(1)

# ── Print table ───────────────────────────────────────────────────────────────
header = (
    f"{'Fire':<30} {'total':>6}  "
    + "  ".join(f"{c:>10}" for c in CLASS_NAMES)
    + "  "
    + "  ".join(f"{'%'+c[:3]:>6}" for c in CLASS_NAMES)
)
print(header)
print("─" * len(header))

for fire, row in pivot.iterrows():
    counts = "  ".join(f"{int(row[c]):>10}" for c in CLASS_NAMES)
    pcts   = "  ".join(f"{row[c+'_pct']:>6.1f}" for c in CLASS_NAMES)
    print(f"{str(fire):<30} {int(row['total']):>6}  {counts}  {pcts}")

print("─" * len(header))
totals = pivot[CLASS_NAMES].sum()
grand  = totals.sum()
count_str = "  ".join(f"{int(totals[c]):>10}" for c in CLASS_NAMES)
pct_str   = "  ".join(f"{totals[c]/grand*100:>6.1f}" for c in CLASS_NAMES)
print(f"{'TOTAL':<30} {int(grand):>6}  {count_str}  {pct_str}")

# ── Fires with NO high-severity samples ──────────────────────────────────────
no_high = pivot[pivot['high'] == 0].index.tolist()
print(f"\nFires with 0 high-severity samples ({len(no_high)}):")
print(", ".join(no_high))

# ── Fires with < 5 high-severity samples ─────────────────────────────────────
sparse_high = pivot[(pivot['high'] > 0) & (pivot['high'] < 5)].index.tolist()
print(f"\nFires with 1–4 high-severity samples ({len(sparse_high)}):")
for f in sparse_high:
    print(f"  {f}: {int(pivot.loc[f,'high'])} high samples")

# ── Optional: save to CSV ─────────────────────────────────────────────────────
out_path = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/real_results_xgb_lr01_top30/per_fire_class_counts.csv'
pivot.reset_index().to_csv(out_path, index=False)
print(f"\nSaved to: {out_path}")

# ── Grouped bar chart: Original vs Upsampled ──────────────────────────────────
UPSAMPLED_CSV = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/data/real_all_fires_upsampled_points_with_covariates_fixed.csv'

# Load only the synthetic (new) unburned points from the upsampled CSV
df_up = pd.read_csv(UPSAMPLED_CSV, usecols=['SBS'])
df_up['SBS'] = df_up['SBS'].str.lower().replace({'mod': 'moderate'})
df_up = df_up[df_up['SBS'].isin(CLASS_NAMES)]

# After upsampling = original points + synthetic points (concat, same as plot_class_imbalance.py)
df_combined_sbs = pd.concat([df['SBS'], df_up['SBS']], ignore_index=True)
combined_counts = df_combined_sbs.value_counts().reindex(CLASS_NAMES, fill_value=0)

orig_counts      = {cls: int(totals[cls])          for cls in CLASS_NAMES}
upsampled_counts = {cls: int(combined_counts[cls]) for cls in CLASS_NAMES}

# Display labels (capitalised for the chart)
display_labels = ['Unburned', 'Low', 'Moderate', 'High']

orig_vals      = [orig_counts[c]      for c in CLASS_NAMES]
upsampled_vals = [upsampled_counts[c] for c in CLASS_NAMES]

orig_total      = sum(orig_vals)
upsampled_total = sum(upsampled_vals)

x     = np.arange(len(CLASS_NAMES))
width = 0.35

# Colours matching the reference image
GREY   = '#7F9196'   # steel-blue-grey  → Original
ORANGE = '#C0502A'   # burnt orange      → After Upsampling

fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

bars_orig = ax.bar(x - width / 2, orig_vals,     width, color=GREY,   label='Original',         zorder=3)
bars_up   = ax.bar(x + width / 2, upsampled_vals, width, color=ORANGE, label='After Upsampling', zorder=3)

# Gridlines (horizontal only, light grey, behind bars)
ax.yaxis.grid(True, color='#E0E0E0', linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# Axes styling
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.spines['bottom'].set_color('#CCCCCC')
ax.tick_params(axis='both', which='both', length=0)
ax.set_xticks(x)
ax.set_xticklabels(display_labels, fontsize=13)
ax.yaxis.set_tick_params(labelsize=11)

# Y-axis upper limit — extra headroom for count + % labels
ax.set_ylim(0, max(upsampled_vals) * 1.30)

# ── Bar annotations: count on top, % on the line below ───────────────────────
def annotate_bars(bars, values, total):
    for bar, val in zip(bars, values):
        pct = val / total * 100
        cx  = bar.get_x() + bar.get_width() / 2
        cy  = bar.get_height()
        # count (bold)
        ax.text(cx, cy + max(upsampled_vals) * 0.015,
                f'{val:,}',
                ha='center', va='bottom',
                fontsize=9, fontweight='bold', color='#2C2C2C')
        # percentage (smaller, italic)
        ax.text(cx, cy + max(upsampled_vals) * 0.060,
                f'({pct:.1f}%)',
                ha='center', va='bottom',
                fontsize=8, fontstyle='italic', color='#555555')

annotate_bars(bars_orig, orig_vals,      orig_total)
annotate_bars(bars_up,   upsampled_vals, upsampled_total)

# Title & legend
ax.set_title('Class Distribution Before & After Upsampling',
             fontsize=16, fontweight='bold', pad=16, color='#1A2533')

legend_patches = [
    mpatches.Patch(color=GREY,   label='Original'),
    mpatches.Patch(color=ORANGE, label='After Upsampling'),
]
ax.legend(handles=legend_patches, loc='lower center',
          bbox_to_anchor=(0.5, -0.13), ncol=2,
          frameon=False, fontsize=12)

plt.tight_layout()

plot_path = '/Users/sanjanachecker/csc/masters/sbs/sbs_modeling/real_results_xgb_lr01_top30/class_distribution_before_after_upsampling.png'
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"Plot saved to: {plot_path}")
plt.show()
