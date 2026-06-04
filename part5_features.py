#!/usr/bin/env python
"""
Part 5 - Feature Engineering
======================================
Crop Recommendation System

Steps:
  1. Create basic ratios & sums (NPK_sum, NPK_ratio, temp_humidity_index)
  2. Add categorical features (ph_category, rainfall_category)
  3. Add domain features (GDD_proxy, WSI)
  4. Top 3 original feature polynomial expansion
  5. Interaction features (N_x_temp, P_x_rain, K_x_humidity)
  6. Log transformation of right-skewed features
  7. Compute overall Mutual Information (MI)
  8. Select Top 10 features & Scale
  9. Test FeatureEngineer class
 10. Compare feature sets using RandomForest
 11. Select best feature set
 12. Generate Engineering Report
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from scipy.stats import skew
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from tabulate import tabulate
from colorama import init, Fore, Style

init(autoreset=True)

# ----------------------------------------------------------------
# Load state & config
# ----------------------------------------------------------------
from utils.state_manager import load_state, save_state
from utils.config import CONFIG

state = load_state()
df_processed = state["df_processed"].copy()
y_encoded = state["y_encoded"]
FEATURES = CONFIG["FEATURE_COLUMNS"]
TARGET = CONFIG["TARGET_COLUMN"]

print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PART 5: Feature Engineering{Style.RESET_ALL}")
print("=" * 65)
print()

# Copy to avoid modifying the original processed state directly
df_engineered = df_processed.copy()


# ================================================================
# 5.1 Basic Ratios & Sums
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.1] Basic Ratios & Sums{Style.RESET_ALL}")
print("-" * 65)

df_engineered["NPK_sum"] = df_engineered["N"] + df_engineered["P"] + df_engineered["K"]
df_engineered["NPK_ratio"] = df_engineered["N"] / (df_engineered["P"] + df_engineered["K"] + 1)
df_engineered["temp_humidity_index"] = df_engineered["temperature"] * df_engineered["humidity"] / 100

new_cols = ["NPK_sum", "NPK_ratio", "temp_humidity_index"]
print("  First 5 rows of new features:")
print(tabulate(df_engineered[new_cols].head(), headers="keys", tablefmt="pretty", showindex=False))

stats_rows = []
for col in new_cols:
    stats_rows.append([
        col, 
        f"{df_engineered[col].min():.2f}", 
        f"{df_engineered[col].max():.2f}", 
        f"{df_engineered[col].mean():.2f}"
    ])
print("\n  Stats:")
print(tabulate(stats_rows, headers=["Feature", "Min", "Max", "Mean"], tablefmt="pretty", stralign="right"))
print()


# ================================================================
# 5.2 Categorical Features
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.2] Categorical Features{Style.RESET_ALL}")
print("-" * 65)

df_engineered["ph_category"] = np.where(df_engineered["ph"] < 6.5, 0, 
                                 np.where(df_engineered["ph"] <= 7.5, 1, 2))

df_engineered["rainfall_category"] = np.where(df_engineered["rainfall"] < 100, 0,
                                       np.where(df_engineered["rainfall"] <= 200, 1, 2))

print("  Value counts for ph_category (0=acidic, 1=neutral, 2=alkaline):")
for val, count in df_engineered["ph_category"].value_counts().items():
    print(f"    {val}: {count}")

print("\n  Value counts for rainfall_category (0=low, 1=moderate, 2=high):")
for val, count in df_engineered["rainfall_category"].value_counts().items():
    print(f"    {val}: {count}")

print(f"\n  ph_category dtype: {df_engineered['ph_category'].dtype}")
print(f"  rainfall_category dtype: {df_engineered['rainfall_category'].dtype}")
print()


# ================================================================
# 5.3 Advanced/Proxy Features
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.3] Advanced/Proxy Features{Style.RESET_ALL}")
print("-" * 65)

df_engineered["GDD_proxy"] = np.clip(df_engineered["temperature"] - 10, a_min=0, a_max=None)
df_engineered["WSI"] = df_engineered["rainfall"] / (df_engineered["humidity"] + 1)

print("  **GDD_proxy**: Growing Degree Days proxy. Estimates heat accumulation by subtracting a base temperature (10C) from the daily mean. Useful for predicting plant development stages.")
print("  **WSI**: Water Stress Index. Ratio of rainfall to humidity (plus epsilon). Lower values suggest arid conditions with potential water stress, while higher values indicate abundant moisture.")
print()

stats_rows = []
for col in ["GDD_proxy", "WSI"]:
    stats_rows.append([
        col, 
        f"{df_engineered[col].mean():.2f}", 
        f"{df_engineered[col].std():.2f}", 
        f"{df_engineered[col].min():.2f}", 
        f"{df_engineered[col].max():.2f}"
    ])
print(tabulate(stats_rows, headers=["Feature", "Mean", "Std", "Min", "Max"], tablefmt="pretty", stralign="right"))
print()


# ================================================================
# 5.4 Top 3 Original Features Polynomial Expansion
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.4] Polynomial Expansion for Top 3 Features{Style.RESET_ALL}")
print("-" * 65)

# Calculate MI for original 7 features
mi_orig = mutual_info_classif(df_engineered[FEATURES], y_encoded, random_state=42)
mi_orig_series = pd.Series(mi_orig, index=FEATURES).sort_values(ascending=False)

print("  Mutual Information (Original 7 Features):")
orig_mi_table = [[i+1, feat, f"{score:.4f}"] for i, (feat, score) in enumerate(mi_orig_series.items())]
print(tabulate(orig_mi_table, headers=["Rank", "Feature", "MI Score"], tablefmt="pretty"))
print()

top_3_orig = mi_orig_series.head(3).index.tolist()
print(f"  Top 3 features selected for polynomial expansion: {top_3_orig}")

poly = PolynomialFeatures(degree=2, include_bias=False)
poly_data = poly.fit_transform(df_engineered[top_3_orig])
poly_names = poly.get_feature_names_out(top_3_orig)
df_poly = pd.DataFrame(poly_data, columns=poly_names, index=df_engineered.index)

# Drop the original columns from df_poly since they are already in df_engineered
new_poly_cols = [c for c in poly_names if c not in top_3_orig]
df_poly = df_poly[new_poly_cols]
df_engineered = pd.concat([df_engineered, df_poly], axis=1)

print(f"  Generated {len(new_poly_cols)} new polynomial features: {', '.join(new_poly_cols)}")
print()


# ================================================================
# 5.5 Interaction Features
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.5] Interaction Features{Style.RESET_ALL}")
print("-" * 65)

df_engineered["N_x_temp"] = df_engineered["N"] * df_engineered["temperature"]
df_engineered["P_x_rain"] = df_engineered["P"] * df_engineered["rainfall"]
df_engineered["K_x_humidity"] = df_engineered["K"] * df_engineered["humidity"]

interactions = ["N_x_temp", "P_x_rain", "K_x_humidity"]

# Calculate MI for interactions vs target
mi_inter = mutual_info_classif(df_engineered[interactions], y_encoded, random_state=42)

# Calculate MI for ALL features currently in df_engineered to get rank
mi_all_current = mutual_info_classif(df_engineered.drop(columns=[TARGET]), y_encoded, random_state=42)
mi_all_series = pd.Series(mi_all_current, index=df_engineered.drop(columns=[TARGET]).columns).sort_values(ascending=False)

inter_table = []
for feat, score in zip(interactions, mi_inter):
    rank = mi_all_series.index.get_loc(feat) + 1
    inter_table.append([feat, f"{score:.4f}", f"{rank} of {len(mi_all_series)}"])

print(tabulate(inter_table, headers=["Feature", "MI Score", "Rank among all features"], tablefmt="pretty", stralign="right"))
print()


# ================================================================
# 5.6 Log Transformation
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.6] Log Transformation for Skewed Features{Style.RESET_ALL}")
print("-" * 65)

skewed_features = ["N", "P", "K", "rainfall"]
skew_table = []

for feat in skewed_features:
    orig_skew = skew(df_engineered[feat])
    log_feat = f"log_{feat}"
    df_engineered[log_feat] = np.log1p(df_engineered[feat])
    new_skew = skew(df_engineered[log_feat])
    
    improved = abs(new_skew) < abs(orig_skew)
    color = Fore.GREEN if improved else ""
    reset = Style.RESET_ALL if improved else ""
    
    skew_table.append([
        feat, 
        f"{orig_skew:.3f}", 
        f"{color}{new_skew:.3f}{reset}"
    ])

print(tabulate(skew_table, headers=["Feature", "Original Skew", "After Log Skew"], tablefmt="pretty", stralign="right"))
print()


# ================================================================
# 5.7 Compute Overall Mutual Information
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.7] Overall Mutual Information{Style.RESET_ALL}")
print("-" * 65)

X_all = df_engineered.drop(columns=[TARGET])
all_mi_scores = mutual_info_classif(X_all, y_encoded, random_state=42)
all_mi_series = pd.Series(all_mi_scores, index=X_all.columns).sort_values(ascending=False)

overall_mi_table = []
for i, (feat, score) in enumerate(all_mi_series.items()):
    overall_mi_table.append([i+1, feat, score])

# Save to CSV
os.makedirs("reports", exist_ok=True)
mi_df = pd.DataFrame(overall_mi_table, columns=["Rank", "Feature", "MI_Score"])
mi_df.to_csv("reports/feature_importance_mi.csv", index=False)

# Plot
fig, ax = plt.subplots(figsize=(12, 10))
sns.barplot(x="MI_Score", y="Feature", data=mi_df.head(20), ax=ax, palette="viridis")
ax.set_title("Top 20 Features by Mutual Information Score", fontsize=14, fontweight="bold")
ax.set_xlabel("Mutual Information Score")
ax.set_ylabel("Feature")
plt.tight_layout()
os.makedirs("plots", exist_ok=True)
fig.savefig("plots/feature_importance_mi.png", dpi=150)
plt.close(fig)

print("  Saved: reports/feature_importance_mi.csv")
print("  Saved: plots/feature_importance_mi.png\n")

print("  Top 10 Features:")
print(tabulate(
    [[r, f, f"{s:.4f}"] for r, f, s in overall_mi_table[:10]], 
    headers=["Rank", "Feature", "MI Score"], tablefmt="pretty"
))
print()


# ================================================================
# 5.8 Select Top 10 Features & Scale
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.8] Select Top 10 Features & Scale{Style.RESET_ALL}")
print("-" * 65)

top_10_features = all_mi_series.head(10).index.tolist()
X_selected = df_engineered[top_10_features]

X_train_sel = X_selected.loc[state["X_train"].index]
X_test_sel = X_selected.loc[state["X_test"].index]

sel_scaler = StandardScaler()
X_train_sel_scaled = sel_scaler.fit_transform(X_train_sel)
X_test_sel_scaled = sel_scaler.transform(X_test_sel)

save_state({
    "X_train_sel": X_train_sel_scaled,
    "X_test_sel": X_test_sel_scaled,
    "selected_features": top_10_features
})

print(f"  Selected Features: {', '.join(top_10_features)}")
print(f"  X_train_sel shape: {X_train_sel_scaled.shape}")
print(f"  X_test_sel shape : {X_test_sel_scaled.shape}")
print(f"  {Fore.GREEN}[DONE] Saved selected feature data to state.{Style.RESET_ALL}\n")


# ================================================================
# 5.9 Test FeatureEngineer Class
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.9] Test FeatureEngineer Class{Style.RESET_ALL}")
print("-" * 65)

from utils.feature_engineer import FeatureEngineer

fe = FeatureEngineer(target_column=TARGET)
df_fe_out = fe.fit_transform(df_processed)

print(f"  Original columns : {len(df_processed.columns)}")
print(f"  Engineered columns: {len(df_fe_out.columns)}")
print(f"  Successfully ran FeatureEngineer class pipeline.")
print()


# ================================================================
# 5.10 Compare Feature Sets
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.10] Compare Feature Sets{Style.RESET_ALL}")
print("-" * 65)

# Set A: Original 7 (scaled)
X_train_A = state["X_train_scaled"]
X_test_A = state["X_test_scaled"]

# Set B: All engineered (scaled)
X_train_B_raw = df_engineered.drop(columns=[TARGET]).loc[state["X_train"].index]
X_test_B_raw = df_engineered.drop(columns=[TARGET]).loc[state["X_test"].index]
scaler_B = StandardScaler()
X_train_B = scaler_B.fit_transform(X_train_B_raw)
X_test_B = scaler_B.transform(X_test_B_raw)

# Set C: Top 10 selected (scaled)
X_train_C = X_train_sel_scaled
X_test_C = X_test_sel_scaled

feature_sets = {
    "A (Original 7)": (X_train_A, X_test_A),
    "B (All Engineered)": (X_train_B, X_test_B),
    "C (Top 10 Selected)": (X_train_C, X_test_C)
}

comparison_results = []
feature_set_comparison = {}
best_acc = 0.0
best_set = None

for name, (xtr, xte) in feature_sets.items():
    clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    
    t0 = time.time()
    clf.fit(xtr, state["y_train"])
    t_train = time.time() - t0
    
    preds = clf.predict(xte)
    acc = accuracy_score(state["y_test"], preds)
    
    set_key = name[0]
    feature_set_comparison[set_key] = {
        "n_features": xtr.shape[1],
        "accuracy": acc,
        "train_time": t_train
    }
    
    if acc > best_acc:
        best_acc = acc
        best_set = set_key
        
    comparison_results.append([name, xtr.shape[1], f"{acc:.4f}", f"{t_train:.4f}"])

print(tabulate(
    comparison_results, 
    headers=["Feature Set", "N Features", "Accuracy", "Train Time(s)"], 
    tablefmt="pretty", stralign="right"
))
print()


# ================================================================
# 5.11 Automatically Select Best Feature Set
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[5.11] Automatically Select Best Feature Set{Style.RESET_ALL}")
print("-" * 65)

# Check if there is a tie. If B or C ties with A, we might prefer the smaller one, 
# but for now we just pick the one with absolute max accuracy, defaulting to earlier in loop if tie.
# Re-evaluate best_set strictly based on max accuracy, with preference for simpler model if tie.
best_acc = 0
best_set = 'A'
for s in ['A', 'C', 'B']:  # Order of preference if tie: Original, Top 10, All
    if feature_set_comparison[s]["accuracy"] > best_acc:
        best_acc = feature_set_comparison[s]["accuracy"]
        best_set = s

BEST_FEATURE_SET = best_set

if BEST_FEATURE_SET == 'A':
    X_train_final = X_train_A
    X_test_final = X_test_A
    final_features = FEATURES
elif BEST_FEATURE_SET == 'B':
    X_train_final = X_train_B
    X_test_final = X_test_B
    final_features = df_engineered.drop(columns=[TARGET]).columns.tolist()
else:
    X_train_final = X_train_C
    X_test_final = X_test_C
    final_features = top_10_features

print(f"  {Fore.YELLOW}{Style.BRIGHT}WINNING FEATURE SET: Set {BEST_FEATURE_SET}{Style.RESET_ALL}")
print(f"  Accuracy: {best_acc:.4f} with {len(final_features)} features.")

save_state({
    "BEST_FEATURE_SET": BEST_FEATURE_SET,
    "X_train_final": X_train_final,
    "X_test_final": X_test_final,
    "final_features": final_features,
    "feature_set_comparison": feature_set_comparison
})
print(f"  {Fore.GREEN}[DONE] Saved final feature sets to state.{Style.RESET_ALL}\n")


# ================================================================
# 5.12 Feature Engineering Report
# ================================================================
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}Feature Engineering Report{Style.RESET_ALL}")
print("=" * 65)

report_text = f"""================================================================
Feature Engineering Summary Report
================================================================

1. Original Features (7)
----------------------------------------------------------------
{', '.join(FEATURES)}

2. Engineered Features Created
----------------------------------------------------------------
- NPK_sum = N + P + K
- NPK_ratio = N / (P + K + 1)
- temp_humidity_index = temperature * humidity / 100
- ph_category: 0=acidic, 1=neutral, 2=alkaline
- rainfall_category: 0=low, 1=moderate, 2=high
- GDD_proxy = clip(temperature - 10, min=0)
- WSI (Water Stress Index) = rainfall / (humidity + 1)
- Polynomial Features (Degree 2) for Top 3 Orig: {', '.join(new_poly_cols)}
- Interaction Features: N_x_temp, P_x_rain, K_x_humidity
- Log Transforms: log_N, log_P, log_K, log_rainfall

3. Top 10 Features by Mutual Information
----------------------------------------------------------------
"""
for r, f, s in overall_mi_table[:10]:
    report_text += f"{r}. {f} (MI: {s:.4f})\n"

report_text += f"""
4. Feature Set Comparison (RandomForest baseline)
----------------------------------------------------------------
Set A (Orig 7)   : Acc {feature_set_comparison['A']['accuracy']:.4f} | {feature_set_comparison['A']['n_features']} features
Set B (All)      : Acc {feature_set_comparison['B']['accuracy']:.4f} | {feature_set_comparison['B']['n_features']} features
Set C (Top 10)   : Acc {feature_set_comparison['C']['accuracy']:.4f} | {feature_set_comparison['C']['n_features']} features

WINNING SET: Set {BEST_FEATURE_SET}
Total Final Features: {len(final_features)}
================================================================
"""

print(report_text)

with open("reports/feature_engineering_summary.txt", "w") as f:
    f.write(report_text)
print("Saved report to reports/feature_engineering_summary.txt")

print(f"\n{Fore.GREEN}{Style.BRIGHT}Part 5 Complete.{Style.RESET_ALL} Run: {Fore.CYAN}python part6_models.py{Style.RESET_ALL}\n")
