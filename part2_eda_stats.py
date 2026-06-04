#!/usr/bin/env python
"""
Part 2 - Exploratory Data Analysis: Statistical Analysis
=========================================================
Crop Recommendation System

Sections:
  1. Feature-level descriptive statistics
  2. Per-crop mean profiles
  3. Highest / lowest crop per feature
  4. Coefficient of Variation (CV) analysis
  5. IQR outlier detection
  6. Outlier breakdown by crop
  7. Skewness & kurtosis
  8. Pearson correlation for feature pairs
  9. get_crop_stats() utility function
 10. Crop similarity (Euclidean distance)
 11. Final EDA summary + report file
"""

import os
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import pearsonr
from scipy.spatial.distance import euclidean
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
FEATURES = CONFIG["FEATURE_COLUMNS"]

print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PART 2: EDA - Statistical Analysis{Style.RESET_ALL}")
print("=" * 65)
print()


# ================================================================
# 1. Feature-Level Descriptive Statistics
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[1] Feature Descriptive Statistics{Style.RESET_ALL}")
print("-" * 65)

stats_rows = []
for feat in FEATURES:
    col = df[feat]
    stats_rows.append([
        feat,
        f"{col.min():.2f}",
        f"{col.max():.2f}",
        f"{col.mean():.2f}",
        f"{col.median():.2f}",
        f"{col.std():.2f}",
    ])

print(tabulate(
    stats_rows,
    headers=["Feature", "Min", "Max", "Mean", "Median", "Std"],
    tablefmt="pretty",
    stralign="right",
))
print()


# ================================================================
# 2. Per-Crop Mean Profile
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[2] Per-Crop Mean Profile{Style.RESET_ALL}")
print("-" * 65)

crop_profile = df.groupby("label")[FEATURES].mean().round(2)

profile_rows = []
for crop in crop_profile.index:
    row = [crop] + [f"{crop_profile.loc[crop, f]:.2f}" for f in FEATURES]
    profile_rows.append(row)

print(tabulate(
    profile_rows,
    headers=["Crop"] + FEATURES,
    tablefmt="grid",
    stralign="right",
))

save_state({"crop_profile": crop_profile})
print(f"  {Fore.GREEN}crop_profile saved to state.{Style.RESET_ALL}\n")


# ================================================================
# 3. Highest / Lowest Crop per Feature
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[3] Highest & Lowest Crop per Feature{Style.RESET_ALL}")
print("-" * 65)

hl_rows = []
for feat in FEATURES:
    hi_crop = crop_profile[feat].idxmax()
    hi_val  = crop_profile[feat].max()
    lo_crop = crop_profile[feat].idxmin()
    lo_val  = crop_profile[feat].min()
    hl_rows.append([
        feat,
        f"{Fore.GREEN}{hi_crop}{Style.RESET_ALL}",
        f"{Fore.GREEN}{hi_val:.2f}{Style.RESET_ALL}",
        f"{Fore.RED}{lo_crop}{Style.RESET_ALL}",
        f"{Fore.RED}{lo_val:.2f}{Style.RESET_ALL}",
    ])

print(tabulate(
    hl_rows,
    headers=["Feature", "Highest Crop", "High Value",
             "Lowest Crop", "Low Value"],
    tablefmt="pretty",
    stralign="right",
))
print()


# ================================================================
# 4. Coefficient of Variation (CV) Analysis
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[4] Coefficient of Variation (CV) Analysis{Style.RESET_ALL}")
print("-" * 65)

crop_std  = df.groupby("label")[FEATURES].std()
crop_mean = df.groupby("label")[FEATURES].mean()
crop_cv   = (crop_std / crop_mean * 100).round(2)
crop_cv["Mean_CV"] = crop_cv[FEATURES].mean(axis=1).round(2)

# Rank by Mean CV
cv_ranked = crop_cv[["Mean_CV"]].sort_values("Mean_CV", ascending=False)

most_variable = cv_ranked.index[0]
most_stable   = cv_ranked.index[-1]

print(f"  Most variable crop : {Fore.YELLOW}{most_variable}{Style.RESET_ALL}"
      f"  (Mean CV = {cv_ranked.loc[most_variable, 'Mean_CV']:.2f}%)")
print(f"  Most stable crop   : {Fore.GREEN}{most_stable}{Style.RESET_ALL}"
      f"  (Mean CV = {cv_ranked.loc[most_stable, 'Mean_CV']:.2f}%)")
print()

cv_table = [[crop, f"{cv_ranked.loc[crop, 'Mean_CV']:.2f}%"]
            for crop in cv_ranked.index]
print(tabulate(cv_table, headers=["Crop", "Mean CV (%)"],
               tablefmt="pretty", stralign="right"))
print()


# ================================================================
# 5. IQR Outlier Detection
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5] IQR Outlier Detection{Style.RESET_ALL}")
print("-" * 65)


def detect_outliers_iqr(df, feature):
    """Return outlier stats for a single feature using IQR method."""
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask = (df[feature] < lower) | (df[feature] > upper)
    count = int(mask.sum())
    pct = round(count / len(df) * 100, 2)
    return {
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "outlier_count": count,
        "outlier_percentage": pct,
        "mask": mask,
    }


outlier_report = {}
out_table = []
for feat in FEATURES:
    result = detect_outliers_iqr(df, feat)
    outlier_report[feat] = {k: v for k, v in result.items() if k != "mask"}
    outlier_report[feat]["_mask"] = result["mask"]  # keep for step 6
    out_table.append([
        feat,
        result["lower_bound"],
        result["upper_bound"],
        result["outlier_count"],
        f"{result['outlier_percentage']}%",
    ])

print(tabulate(
    out_table,
    headers=["Feature", "Lower Bound", "Upper Bound",
             "Outlier Count", "Outlier %"],
    tablefmt="pretty",
    stralign="right",
))

# Save without mask (not picklable-friendly in large form)
outlier_save = {k: {kk: vv for kk, vv in v.items() if kk != "_mask"}
                for k, v in outlier_report.items()}
save_state({"outlier_report": outlier_save})
print()


# ================================================================
# 6. Outlier Breakdown by Crop
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6] Outlier Breakdown by Crop (Top 3 per Feature){Style.RESET_ALL}")
print("-" * 65)

has_outliers = False
for feat in FEATURES:
    mask = outlier_report[feat]["_mask"]
    count = mask.sum()
    if count == 0:
        continue
    has_outliers = True
    outlier_crops = df.loc[mask, "label"].value_counts().head(3)
    print(f"\n  {Fore.YELLOW}{feat}{Style.RESET_ALL}  ({count} outlier(s)):")
    crop_rows = [[crop, n] for crop, n in outlier_crops.items()]
    print(tabulate(crop_rows, headers=["Crop", "Count"],
                   tablefmt="simple", stralign="right"))

if not has_outliers:
    print(f"  {Fore.GREEN}No outliers detected in any feature.{Style.RESET_ALL}")
print()


# ================================================================
# 7. Skewness & Kurtosis
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7] Skewness & Kurtosis{Style.RESET_ALL}")
print("-" * 65)

sk_rows = []
for feat in FEATURES:
    skew = df[feat].skew()
    kurt = df[feat].kurt()
    if skew < -0.5:
        stype = "Left Skewed"
        color = Fore.YELLOW
    elif skew > 0.5:
        stype = "Right Skewed"
        color = Fore.YELLOW
    else:
        stype = "Normal"
        color = Fore.GREEN
    sk_rows.append([
        feat,
        f"{skew:.3f}",
        f"{kurt:.3f}",
        f"{color}{stype}{Style.RESET_ALL}",
    ])

print(tabulate(
    sk_rows,
    headers=["Feature", "Skewness", "Kurtosis", "Skew Type"],
    tablefmt="pretty",
    stralign="right",
))
print()


# ================================================================
# 8. Pearson Correlation for Selected Feature Pairs
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[8] Pearson Correlation (Selected Pairs){Style.RESET_ALL}")
print("-" * 65)

PAIRS = [
    ("N", "P"),
    ("N", "K"),
    ("P", "K"),
    ("temperature", "humidity"),
    ("ph", "rainfall"),
]

corr_rows = []
corr_results = []
for a, b in PAIRS:
    r, p = pearsonr(df[a], df[b])
    sig = p < 0.05
    sig_label = (f"{Fore.GREEN}YES{Style.RESET_ALL}" if sig
                 else f"{Fore.RED}NO{Style.RESET_ALL}")
    corr_rows.append([
        f"{a} - {b}",
        f"{r:.4f}",
        f"{p:.2e}",
        sig_label,
    ])
    corr_results.append({"pair": f"{a}-{b}", "r": round(r, 4),
                          "p": p, "significant": sig})

print(tabulate(
    corr_rows,
    headers=["Pair", "Correlation", "P-Value", "Significant?"],
    tablefmt="pretty",
    stralign="right",
))

# Find most correlated pair
best_corr = max(corr_results, key=lambda x: abs(x["r"]))
print(f"\n  Most correlated pair: {Fore.GREEN}{best_corr['pair']}{Style.RESET_ALL}"
      f"  (r = {best_corr['r']:.4f})")
print()


# ================================================================
# 9. get_crop_stats() Utility
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[9] Crop Stats Utility (rice, maize, mango){Style.RESET_ALL}")
print("-" * 65)


def get_crop_stats(crop_name, df):
    """Print a bordered box with full stats for a single crop."""
    subset = df[df["label"] == crop_name]
    if subset.empty:
        print(f"  {Fore.RED}Crop '{crop_name}' not found.{Style.RESET_ALL}")
        return

    W = 62
    border = f"{Fore.CYAN}+{'-' * (W - 2)}+{Style.RESET_ALL}"
    title_pad = (W - 4 - len(crop_name)) // 2

    print(border)
    print(f"{Fore.CYAN}|{Style.RESET_ALL}"
          f"{' ' * (title_pad + 1)}"
          f"{Fore.GREEN}{Style.BRIGHT}{crop_name.upper()}{Style.RESET_ALL}"
          f"{' ' * (W - 3 - title_pad - len(crop_name))}"
          f"{Fore.CYAN}|{Style.RESET_ALL}")
    print(border)

    rows = []
    for feat in FEATURES:
        col = subset[feat]
        mn  = col.min()
        mx  = col.max()
        avg = col.mean()
        std = col.std()
        opt_lo = avg - std
        opt_hi = avg + std
        rows.append([
            feat,
            f"{mn:.2f}",
            f"{mx:.2f}",
            f"{avg:.2f}",
            f"{std:.2f}",
            f"{opt_lo:.2f} - {opt_hi:.2f}",
        ])

    tbl = tabulate(
        rows,
        headers=["Feature", "Min", "Max", "Mean", "Std",
                 "Optimal (mean +/- std)"],
        tablefmt="pretty",
        stralign="right",
    )
    for line in tbl.split("\n"):
        inner = line
        pad = W - 4 - len(inner)
        if pad < 0:
            pad = 0
        print(f"{Fore.CYAN}|{Style.RESET_ALL} {inner}{' ' * pad} "
              f"{Fore.CYAN}|{Style.RESET_ALL}")

    print(border)
    print()


for crop in ["rice", "maize", "mango"]:
    get_crop_stats(crop, df)


# ================================================================
# 10. Crop Similarity (Euclidean Distance)
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[10] Crop Similarity (Euclidean Distance){Style.RESET_ALL}")
print("-" * 65)

# Mean feature vector per crop
mean_vectors = crop_profile  # already computed in section 2

crop_names = sorted(mean_vectors.index.tolist())
sim_records = []
for c1, c2 in combinations(crop_names, 2):
    dist = euclidean(mean_vectors.loc[c1], mean_vectors.loc[c2])
    sim_records.append({"Crop_A": c1, "Crop_B": c2, "Distance": round(dist, 2)})

crop_similarity = pd.DataFrame(sim_records).sort_values("Distance")

# 5 most similar
print(f"\n  {Fore.GREEN}5 Most Similar Crop Pairs:{Style.RESET_ALL}")
top5 = crop_similarity.head(5)
print(tabulate(
    top5.values.tolist(),
    headers=["Crop A", "Crop B", "Euclidean Distance"],
    tablefmt="pretty", stralign="right",
))

# 5 most dissimilar
print(f"\n  {Fore.RED}5 Most Dissimilar Crop Pairs:{Style.RESET_ALL}")
bot5 = crop_similarity.tail(5).iloc[::-1]
print(tabulate(
    bot5.values.tolist(),
    headers=["Crop A", "Crop B", "Euclidean Distance"],
    tablefmt="pretty", stralign="right",
))

save_state({"crop_similarity": crop_similarity})
print(f"  {Fore.GREEN}crop_similarity saved to state.{Style.RESET_ALL}\n")


# ================================================================
# 11. Final EDA Summary + Report File
# ================================================================
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}EDA STATISTICAL SUMMARY{Style.RESET_ALL}")
print("=" * 65)

# Gather summary data
features_with_outliers = [f for f in FEATURES
                          if outlier_save[f]["outlier_count"] > 0]
right_skewed = [f for f in FEATURES if df[f].skew() > 0.5]
left_skewed  = [f for f in FEATURES if df[f].skew() < -0.5]

summary_lines = [
    f"Dataset shape          : {df.shape[0]} rows x {df.shape[1]} columns",
    f"Most correlated pair   : {best_corr['pair']}  (r = {best_corr['r']})",
    f"Most variable crop     : {most_variable}"
    f"  (Mean CV = {cv_ranked.loc[most_variable, 'Mean_CV']:.2f}%)",
    f"Most stable crop       : {most_stable}"
    f"  (Mean CV = {cv_ranked.loc[most_stable, 'Mean_CV']:.2f}%)",
    f"Features with outliers : {len(features_with_outliers)}"
    f"  {features_with_outliers if features_with_outliers else '(none)'}",
    f"Right-skewed features  : {right_skewed if right_skewed else '(none)'}",
    f"Left-skewed features   : {left_skewed if left_skewed else '(none)'}",
]

for line in summary_lines:
    print(f"  {line}")

# Save to reports/
os.makedirs("reports", exist_ok=True)
report_path = "reports/eda_stats_summary.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("EDA Statistical Summary\n")
    f.write("=" * 50 + "\n\n")
    for line in summary_lines:
        f.write(line + "\n")
    f.write(f"\nGenerated by part2_eda_stats.py\n")

print(f"\n  Report saved to: {Fore.CYAN}{report_path}{Style.RESET_ALL}")

print(f"\n  {Fore.GREEN}{Style.BRIGHT}Part 2 Complete.{Style.RESET_ALL}"
      f"  Run: {Fore.CYAN}python part3_eda_visual.py{Style.RESET_ALL}\n")
