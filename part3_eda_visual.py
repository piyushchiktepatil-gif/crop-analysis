#!/usr/bin/env python
"""
Part 3 - Exploratory Data Analysis: Visualizations
====================================================
Crop Recommendation System

Generates 11+ publication-quality plots saved to plots/.
All plots use matplotlib Agg backend (no GUI required).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from tabulate import tabulate
from colorama import init, Fore, Style

init(autoreset=True)

# ----------------------------------------------------------------
# Load state & config
# ----------------------------------------------------------------
from utils.state_manager import load_state, save_state
from utils.config import CONFIG

state = load_state()
df = state["df"]
crop_list = state["crop_list"]
crop_profile = state["crop_profile"]
crop_similarity = state["crop_similarity"]
FEATURES = CONFIG["FEATURE_COLUMNS"]

os.makedirs("plots", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")

print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PART 3: EDA - Visualizations{Style.RESET_ALL}")
print("=" * 65)
print()

# Track all saved plots for the final summary
saved_plots = []


def save_fig(fig, path, name):
    """Save a figure and log it."""
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    saved_plots.append((name, path))
    print(f"  {Fore.GREEN}[SAVED]{Style.RESET_ALL} {path}")


# ================================================================
# 1. Feature Distribution Histograms with KDE
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[1] Feature Distribution Histograms{Style.RESET_ALL}")
print("-" * 65)

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("Feature Distributions with KDE", fontsize=16, fontweight="bold")

colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63",
          "#9C27B0", "#00BCD4", "#FF5722"]

for idx, feat in enumerate(FEATURES):
    row, col = divmod(idx, 4)
    ax = axes[row][col]
    data = df[feat]

    ax.hist(data, bins=30, color=colors[idx], alpha=0.6,
            edgecolor="white", density=True, label="Histogram")
    data.plot.kde(ax=ax, color="black", linewidth=1.5, label="KDE")

    mean_val = data.mean()
    median_val = data.median()
    ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.2,
               label=f"Mean: {mean_val:.1f}")
    ax.axvline(median_val, color="green", linestyle="-.", linewidth=1.2,
               label=f"Median: {median_val:.1f}")

    ax.set_title(feat, fontsize=12, fontweight="bold")
    ax.legend(fontsize=7)
    ax.set_ylabel("")

# Hide the last (empty) subplot
axes[1][3].set_visible(False)
fig.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, "plots/feature_distributions.png", "Feature Distributions")


# ================================================================
# 2. Boxplots per Feature Grouped by Crop
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[2] Boxplots (per feature, grouped by crop){Style.RESET_ALL}")
print("-" * 65)

for feat in FEATURES:
    fig, ax = plt.subplots(figsize=(14, 6))
    order = df.groupby("label")[feat].median().sort_values().index
    sns.boxplot(data=df, x="label", y=feat, order=order, ax=ax,
                palette="Set3", linewidth=0.8)
    ax.set_title(f"Distribution of {feat} by Crop", fontsize=13, fontweight="bold")
    ax.set_xlabel("Crop", fontsize=11)
    ax.set_ylabel(feat, fontsize=11)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.4)
    fig.tight_layout()
    path = f"plots/boxplot_{feat}.png"
    save_fig(fig, path, f"Boxplot: {feat}")


# ================================================================
# 3. Correlation Heatmap
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[3] Correlation Heatmap{Style.RESET_ALL}")
print("-" * 65)

corr_matrix = df[FEATURES].corr().round(2)

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.5,
            square=True, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix (Lower Triangle)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
save_fig(fig, "plots/correlation_heatmap.png", "Correlation Heatmap")

# Save corr_matrix to state for future use
save_state({"corr_matrix": corr_matrix})


# ================================================================
# 4. Radar Chart for 5 Selected Crops
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[4] Radar Chart (5 crops){Style.RESET_ALL}")
print("-" * 65)

radar_crops = ["rice", "maize", "chickpea", "mango", "coffee"]
radar_colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]

# Normalize features 0-1 across all crops
scaler = MinMaxScaler()
profile_norm = pd.DataFrame(
    scaler.fit_transform(crop_profile),
    index=crop_profile.index,
    columns=crop_profile.columns,
)

angles = np.linspace(0, 2 * np.pi, len(FEATURES), endpoint=False).tolist()
angles += angles[:1]  # close the polygon

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

for crop, color in zip(radar_crops, radar_colors):
    values = profile_norm.loc[crop, FEATURES].tolist()
    values += values[:1]
    ax.plot(angles, values, "o-", linewidth=2, label=crop, color=color)
    ax.fill(angles, values, alpha=0.1, color=color)

ax.set_thetagrids([a * 180 / np.pi for a in angles[:-1]], FEATURES, fontsize=10)
ax.set_ylim(0, 1)
ax.set_title("Crop Feature Profiles (Normalized)", fontsize=14,
             fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
fig.tight_layout()
save_fig(fig, "plots/radar_chart.png", "Radar Chart")


# ================================================================
# 5. NPK Grouped Bar Chart
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5] NPK Comparison (grouped bar chart){Style.RESET_ALL}")
print("-" * 65)

npk_cols = ["N", "P", "K"]
npk_data = crop_profile[npk_cols].sort_index()
crops_sorted = npk_data.index.tolist()

y_pos = np.arange(len(crops_sorted))
bar_h = 0.25

fig, ax = plt.subplots(figsize=(14, 10))
for i, (col, color) in enumerate(zip(npk_cols, ["#2196F3", "#4CAF50", "#FF9800"])):
    ax.barh(y_pos + i * bar_h, npk_data[col], height=bar_h,
            label=col, color=color, edgecolor="white")

ax.set_yticks(y_pos + bar_h)
ax.set_yticklabels(crops_sorted, fontsize=10)
ax.set_xlabel("Mean Value", fontsize=12)
ax.set_title("Mean N, P, K Values by Crop", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save_fig(fig, "plots/npk_comparison.png", "NPK Comparison")


# ================================================================
# 6. Crop Sample Count Bar Chart
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6] Crop Sample Count{Style.RESET_ALL}")
print("-" * 65)

counts = df["label"].value_counts().sort_values(ascending=False)
n_crops = len(counts)
cmap = cm.get_cmap("viridis", n_crops)
bar_colors = [cmap(i) for i in range(n_crops)]

fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.bar(counts.index, counts.values, color=bar_colors, edgecolor="white")
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_title("Sample Count per Crop", fontsize=14, fontweight="bold")
ax.set_xlabel("Crop", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
save_fig(fig, "plots/crop_sample_count.png", "Crop Sample Count")


# ================================================================
# 7. Violin Plots (ph & rainfall)
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7] Violin Plots (ph, rainfall){Style.RESET_ALL}")
print("-" * 65)

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

for ax, feat, pal in zip(axes, ["ph", "rainfall"], ["Set2", "Set3"]):
    order = df.groupby("label")[feat].median().sort_values().index
    sns.violinplot(data=df, x="label", y=feat, order=order,
                   palette=pal, ax=ax, linewidth=0.6, inner="box")
    ax.set_title(f"Distribution of {feat} by Crop",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
save_fig(fig, "plots/violin_plots.png", "Violin Plots")


# ================================================================
# 8. Crop Similarity Heatmap
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[8] Crop Similarity Heatmap{Style.RESET_ALL}")
print("-" * 65)

# Pivot the pairwise distances into a square matrix
all_crops = sorted(set(crop_similarity["Crop_A"]) | set(crop_similarity["Crop_B"]))
dist_matrix = pd.DataFrame(0.0, index=all_crops, columns=all_crops)

for _, row in crop_similarity.iterrows():
    dist_matrix.loc[row["Crop_A"], row["Crop_B"]] = row["Distance"]
    dist_matrix.loc[row["Crop_B"], row["Crop_A"]] = row["Distance"]

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(dist_matrix, annot=True, fmt=".0f", cmap="YlOrRd",
            linewidths=0.3, square=True, ax=ax,
            cbar_kws={"shrink": 0.7, "label": "Euclidean Distance"},
            annot_kws={"fontsize": 7})
ax.set_title("Crop-to-Crop Euclidean Distance",
             fontsize=14, fontweight="bold")
ax.tick_params(axis="x", rotation=45, labelsize=9)
ax.tick_params(axis="y", rotation=0, labelsize=9)
fig.tight_layout()
save_fig(fig, "plots/crop_similarity_heatmap.png", "Crop Similarity Heatmap")


# ================================================================
# 9. PCA 2D Scatter Plot
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[9] PCA 2D Scatter{Style.RESET_ALL}")
print("-" * 65)

X_feat = df[FEATURES].values
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_feat)

ev1, ev2 = pca.explained_variance_ratio_
print(f"  PC1 explained variance: {ev1:.4f} ({ev1*100:.2f}%)")
print(f"  PC2 explained variance: {ev2:.4f} ({ev2*100:.2f}%)")
print(f"  Total explained       : {(ev1+ev2)*100:.2f}%")

fig, ax = plt.subplots(figsize=(14, 10))
cmap = cm.get_cmap("tab20", len(crop_list))

for i, crop in enumerate(crop_list):
    mask = df["label"] == crop
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=[cmap(i)], label=crop, s=30, alpha=0.7, edgecolors="none")

ax.set_xlabel(f"PC1 ({ev1*100:.1f}%)", fontsize=12)
ax.set_ylabel(f"PC2 ({ev2*100:.1f}%)", fontsize=12)
ax.set_title("PCA - 2D Feature Space (colored by crop)",
             fontsize=14, fontweight="bold")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8,
          ncol=1, frameon=True, markerscale=1.5)
ax.grid(alpha=0.3)
fig.tight_layout()
save_fig(fig, "plots/pca_scatter.png", "PCA Scatter")


# ================================================================
# 10. Feature Variance Contribution
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[10] Feature Variance Contribution{Style.RESET_ALL}")
print("-" * 65)

variances = df[FEATURES].var()
var_pct = (variances / variances.sum() * 100).round(2)
var_sorted = var_pct.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
cmap_grad = cm.get_cmap("YlOrRd")
norm_vals = (var_sorted - var_sorted.min()) / (var_sorted.max() - var_sorted.min())
bar_colors = [cmap_grad(v) for v in norm_vals]

bars = ax.barh(var_sorted.index, var_sorted.values, color=bar_colors,
               edgecolor="white", height=0.6)
for bar, val in zip(bars, var_sorted.values):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")

ax.set_xlabel("Variance Contribution (%)", fontsize=12)
ax.set_title("Feature Variance Contribution (%)", fontsize=14, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save_fig(fig, "plots/feature_variance.png", "Feature Variance")


# ================================================================
# 11. Crop Category Comparison
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[11] Crop Category Comparison{Style.RESET_ALL}")
print("-" * 65)

crop_category_map = {
    "Cereals":    ["rice", "maize"],
    "Pulses":     ["chickpea", "kidneybeans", "pigeonpeas",
                   "lentil", "mothbeans", "mungbean", "blackgram"],
    "Fruits":     ["mango", "grapes", "watermelon", "muskmelon", "apple",
                   "orange", "papaya", "coconut", "banana", "pomegranate"],
    "Commercial": ["cotton", "jute", "coffee"],
}

# Build reverse mapping: crop -> category
crop_to_cat = {}
for cat, crops in crop_category_map.items():
    for c in crops:
        crop_to_cat[c] = cat

df["category"] = df["label"].map(crop_to_cat)

cat_means = df.groupby("category")[["temperature", "rainfall"]].mean().round(2)

categories = cat_means.index.tolist()
x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width / 2, cat_means["temperature"], width,
               label="Temperature (C)", color="#FF5722", edgecolor="white")
bars2 = ax.bar(x + width / 2, cat_means["rainfall"], width,
               label="Rainfall (mm)", color="#2196F3", edgecolor="white")

# Value labels
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.set_title("Mean Temperature & Rainfall by Crop Category",
             fontsize=14, fontweight="bold")
ax.set_ylabel("Value", fontsize=12)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save_fig(fig, "plots/category_comparison.png", "Category Comparison")

# Drop the temporary category column before saving and save mapping
df.drop(columns=["category"], inplace=True)
save_state({"crop_category_map": crop_category_map})
print(f"  {Fore.GREEN}crop_category_map saved to state.{Style.RESET_ALL}")


# ================================================================
# 12. Summary of All Saved Plots
# ================================================================
print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PLOT SUMMARY{Style.RESET_ALL}")
print("=" * 65)


def generate_all_plots():
    """Print a summary table of all plots saved in this run."""
    rows = []
    for name, path in saved_plots:
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            rows.append([name, path, f"{size_kb:.1f}"])
        else:
            rows.append([name, path, "N/A"])

    print(tabulate(
        rows,
        headers=["Plot Name", "Path", "Size (KB)"],
        tablefmt="pretty",
        stralign="right",
    ))
    print(f"\n  Total plots saved: {len(rows)}")


generate_all_plots()

print(f"\n  {Fore.GREEN}{Style.BRIGHT}Part 3 Complete.{Style.RESET_ALL}"
      f"  Run: {Fore.CYAN}python part4_preprocessing.py{Style.RESET_ALL}\n")
