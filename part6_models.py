#!/usr/bin/env python
"""
Part 6 - Baseline Models
======================================
Crop Recommendation System

Steps:
  1. Load models (LR, DT, KNN, NB, RF, SVC)
  2. Train models with live timing
  3. Predict & evaluate metrics
  4. Bar chart of 4 metrics across models
  5. Top 2 models classification reports
  6. Confusion matrices for Top 2
  7. 5-fold Stratified CV
  8. CV boxplot
  9. Add XGBoost & LightGBM
 10. Analyze best models
 11. Save trained models
 12. Final summary report
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tabulate import tabulate
from colorama import init, Fore, Style

init(autoreset=True)

# ----------------------------------------------------------------
# Load state & config
# ----------------------------------------------------------------
from utils.state_manager import load_state, save_state
from utils.config import CONFIG

state = load_state()
X_train_final = state["X_train_final"]
X_test_final = state["X_test_final"]
y_train = state["y_train"]
y_test = state["y_test"]
label_mapping = state["label_mapping"]
crop_names = [label_mapping[i] for i in range(len(label_mapping))]

print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PART 6: Baseline Models{Style.RESET_ALL}")
print("=" * 65)
print()


# ================================================================
# 6.1 Initialize Base Models
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.1] Initialize Base Models{Style.RESET_ALL}")
print("-" * 65)

models = {
    "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "GaussianNB": GaussianNB(),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "SVC": SVC(kernel="rbf", random_state=42)
}

print("  Initialized models:")
for name in models.keys():
    print(f"    - {Fore.YELLOW}{name}{Style.RESET_ALL}")
print()


# ================================================================
# 6.2 Train Models
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.2] Train Models{Style.RESET_ALL}")
print("-" * 65)

trained_models = {}
training_times = {}

for name, model in models.items():
    sys.stdout.write(f"  Training {Fore.YELLOW}{name:<20}{Style.RESET_ALL}... ")
    sys.stdout.flush()
    
    t0 = time.time()
    model.fit(X_train_final, y_train)
    t_elapsed = time.time() - t0
    
    trained_models[name] = model
    training_times[name] = t_elapsed
    
    print(f"Done in {Fore.GREEN}{t_elapsed:.4f}{Style.RESET_ALL} seconds")
print()


# ================================================================
# 6.3 Predict & Evaluate Metrics
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.3] Evaluate Metrics{Style.RESET_ALL}")
print("-" * 65)

results = {}

def evaluate_model(name, model, X_test, y_test, train_time):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1, "Train Time(s)": train_time}

for name, model in trained_models.items():
    results[name] = evaluate_model(name, model, X_test_final, y_test, training_times[name])

def print_results_table(results_dict):
    sorted_results = sorted(results_dict.items(), key=lambda x: x[1]["Accuracy"], reverse=True)
    table = []
    for i, (name, metrics) in enumerate(sorted_results):
        row = [
            name,
            f"{metrics['Accuracy']:.4f}",
            f"{metrics['Precision']:.4f}",
            f"{metrics['Recall']:.4f}",
            f"{metrics['F1-Score']:.4f}",
            f"{metrics['Train Time(s)']:.4f}"
        ]
        # Highlight best row
        if i == 0:
            row = [f"{Fore.GREEN}{val}{Style.RESET_ALL}" for val in row]
        table.append(row)
        
    print(tabulate(
        table, 
        headers=["Model", "Accuracy", "Precision", "Recall", "F1", "Train Time(s)"],
        tablefmt="pretty"
    ))
    return sorted_results

base_sorted = print_results_table(results)
print()


# ================================================================
# 6.4 Baseline Model Comparison Bar Chart
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.4] Baseline Model Comparison Chart{Style.RESET_ALL}")
print("-" * 65)

df_results = pd.DataFrame(results).T.drop(columns=["Train Time(s)"])
df_results = df_results.loc[[x[0] for x in base_sorted]] # Sort by accuracy

fig, ax = plt.subplots(figsize=(16, 8))
x = np.arange(len(df_results))
width = 0.2

metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

for i, (metric, color) in enumerate(zip(metrics, colors)):
    bars = ax.bar(x + (i - 1.5) * width, df_results[metric], width, label=metric, color=color, edgecolor="white")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(df_results.index, fontsize=12)
ax.set_title("Baseline Model Comparison (6 Base Models)", fontsize=16, fontweight="bold")
ax.set_ylabel("Score", fontsize=12)
ax.set_ylim(0, 1.1)
ax.legend(loc="upper right", bbox_to_anchor=(1.12, 1))
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()

os.makedirs("plots", exist_ok=True)
fig.savefig("plots/baseline_model_comparison.png", dpi=150)
plt.close(fig)
print(f"  {Fore.GREEN}[SAVED]{Style.RESET_ALL} plots/baseline_model_comparison.png\n")


# ================================================================
# 6.5 Top 2 Models Classification Reports
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.5] Top 2 Models Classification Reports{Style.RESET_ALL}")
print("-" * 65)

# Sort by F1-score
f1_sorted = sorted(results.items(), key=lambda x: x[1]["F1-Score"], reverse=True)
top_2_names = [f1_sorted[0][0], f1_sorted[1][0]]

os.makedirs("reports", exist_ok=True)

for i, name in enumerate(top_2_names, 1):
    model = trained_models[name]
    preds = model.predict(X_test_final)
    report = classification_report(y_test, preds, target_names=crop_names, digits=4)
    
    print(f"  {Fore.YELLOW}{Style.BRIGHT}Top {i}: {name}{Style.RESET_ALL}")
    print(report)
    print("-" * 50)
    
    with open(f"reports/report_model{i}_{name}.txt", "w") as f:
        f.write(f"Classification Report for {name}\n")
        f.write("="*50 + "\n")
        f.write(report)
    print(f"  Saved: reports/report_model{i}_{name}.txt\n")


# ================================================================
# 6.6 Top 2 Models Confusion Matrices
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.6] Confusion Matrices for Top 2 Models{Style.RESET_ALL}")
print("-" * 65)

fig, axes = plt.subplots(1, 2, figsize=(24, 10))
for ax, name in zip(axes, top_2_names):
    model = trained_models[name]
    preds = model.predict(X_test_final)
    cm = confusion_matrix(y_test, preds)
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, 
                xticklabels=crop_names, yticklabels=crop_names,
                cbar_kws={"shrink": 0.8}, linewidths=0.5)
    ax.set_title(f"Confusion Matrix: {name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Crop", fontsize=12)
    ax.set_ylabel("True Crop", fontsize=12)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

plt.tight_layout()
fig.savefig("plots/confusion_matrices_baseline.png", dpi=150)
plt.close(fig)
print(f"  {Fore.GREEN}[SAVED]{Style.RESET_ALL} plots/confusion_matrices_baseline.png\n")


# ================================================================
# 6.7 Cross-Validation
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.7] 5-Fold Stratified Cross-Validation{Style.RESET_ALL}")
print("-" * 65)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}
cv_table = []

for name, model in trained_models.items():
    sys.stdout.write(f"  CV running: {Fore.YELLOW}{name:<20}{Style.RESET_ALL} fold ")
    sys.stdout.flush()
    
    # Custom loop to show fold progress
    scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_final, y_train), 1):
        sys.stdout.write(f"{fold}/5...")
        sys.stdout.flush()
        
        # Clone model to ensure fresh state
        from sklearn.base import clone
        cloned = clone(model)
        cloned.fit(X_train_final[train_idx], y_train[train_idx])
        fold_score = cloned.score(X_train_final[val_idx], y_train[val_idx])
        scores.append(fold_score)
        
    scores = np.array(scores)
    cv_results[name] = scores
    
    mean_val = scores.mean()
    std_val = scores.std()
    
    cv_table.append([name, mean_val, std_val, scores.min(), scores.max()])
    print(f" Done. (Mean: {mean_val:.4f})")

cv_table = sorted(cv_table, key=lambda x: x[1], reverse=True)
print("\n  CV Results Table:")
print(tabulate(
    cv_table,
    headers=["Model", "CV Mean", "CV Std", "Min Fold", "Max Fold"],
    floatfmt=".4f",
    tablefmt="pretty"
))
print()


# ================================================================
# 6.8 Cross-Validation Boxplot
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.8] CV Score Boxplot{Style.RESET_ALL}")
print("-" * 65)

cv_df = pd.DataFrame(cv_results)
# Sort columns by mean score descending
cv_df = cv_df[[row[0] for row in cv_table]]

fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=cv_df, ax=ax, palette="Set3", showmeans=True,
            meanprops={"marker":"o", "markerfacecolor":"red", "markeredgecolor":"black", "markersize":8})
sns.stripplot(data=cv_df, ax=ax, color=".3", size=5, jitter=True, alpha=0.6)

ax.set_title("Cross-Validation Score Distribution (5 Folds)", fontsize=14, fontweight="bold")
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_xlabel("Model", fontsize=12)
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()

fig.savefig("plots/cv_boxplot.png", dpi=150)
plt.close(fig)
print(f"  {Fore.GREEN}[SAVED]{Style.RESET_ALL} plots/cv_boxplot.png\n")


# ================================================================
# 6.9 Add Advanced Models (XGBoost, LightGBM)
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.9] Adding Advanced Models (XGBoost, LightGBM){Style.RESET_ALL}")
print("-" * 65)

advanced_models = {
    "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42),
    "LightGBM": LGBMClassifier(random_state=42, verbose=-1)
}

for name, model in advanced_models.items():
    # Train
    sys.stdout.write(f"  Training {Fore.YELLOW}{name:<20}{Style.RESET_ALL}... ")
    t0 = time.time()
    model.fit(X_train_final, y_train)
    t_train = time.time() - t0
    trained_models[name] = model
    training_times[name] = t_train
    print(f"Done in {Fore.GREEN}{t_train:.4f}{Style.RESET_ALL} seconds")
    
    # Evaluate
    results[name] = evaluate_model(name, model, X_test_final, y_test, t_train)
    
    # CV
    sys.stdout.write(f"  CV running: {Fore.YELLOW}{name:<20}{Style.RESET_ALL} fold ")
    scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_final, y_train), 1):
        sys.stdout.write(f"{fold}/5...")
        sys.stdout.flush()
        from sklearn.base import clone
        cloned = clone(model)
        cloned.fit(X_train_final[train_idx], y_train[train_idx])
        scores.append(cloned.score(X_train_final[val_idx], y_train[val_idx]))
    cv_results[name] = np.array(scores)
    print(f" Done. (Mean: {np.mean(scores):.4f})")
print()

print("  Updated Results Table (Sorted by F1-Score):")
f1_sorted_all = sorted(results.items(), key=lambda x: x[1]["F1-Score"], reverse=True)
all_table = []
for i, (name, metrics) in enumerate(f1_sorted_all):
    row = [
        name,
        f"{metrics['Accuracy']:.4f}",
        f"{metrics['Precision']:.4f}",
        f"{metrics['Recall']:.4f}",
        f"{metrics['F1-Score']:.4f}",
        f"{metrics['Train Time(s)']:.4f}"
    ]
    if i == 0:
        row = [f"{Fore.GREEN}{val}{Style.RESET_ALL}" for val in row]
    all_table.append(row)

print(tabulate(
    all_table, 
    headers=["Model", "Accuracy", "Precision", "Recall", "F1", "Train Time(s)"],
    tablefmt="pretty"
))
print()


# ================================================================
# 6.10 Analyze Results
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.10] Results Analysis{Style.RESET_ALL}")
print("-" * 65)

best_acc_model = max(results.items(), key=lambda x: x[1]["Accuracy"])[0]
best_f1_model = max(results.items(), key=lambda x: x[1]["F1-Score"])[0]
best_cv_model = max(cv_results.items(), key=lambda x: x[1].mean())[0]
fastest_model = min(training_times.items(), key=lambda x: x[1])[0]
most_consistent = min(cv_results.items(), key=lambda x: x[1].std())[0]

print(f"  Best Accuracy : {Fore.GREEN}{best_acc_model}{Style.RESET_ALL} ({results[best_acc_model]['Accuracy']:.4f})")
print(f"  Best F1-Score : {Fore.GREEN}{best_f1_model}{Style.RESET_ALL} ({results[best_f1_model]['F1-Score']:.4f})")
print(f"  Best CV Mean  : {Fore.GREEN}{best_cv_model}{Style.RESET_ALL} ({cv_results[best_cv_model].mean():.4f})")
print(f"  Fastest Train : {Fore.CYAN}{fastest_model}{Style.RESET_ALL} ({training_times[fastest_model]:.4f} s)")
print(f"  Most Consistent (Lowest CV Std): {Fore.CYAN}{most_consistent}{Style.RESET_ALL} ({cv_results[most_consistent].std():.4f})")

model_selection_report = {
    "best_acc": best_acc_model,
    "best_f1": best_f1_model,
    "best_cv": best_cv_model,
    "fastest": fastest_model,
    "consistent": most_consistent
}
save_state({"model_selection_report": model_selection_report, "cv_results": cv_results})
print()


# ================================================================
# 6.11 Save Trained Models & Results
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[6.11] Save Artifacts{Style.RESET_ALL}")
print("-" * 65)

os.makedirs("models", exist_ok=True)
saved_table = []

for name, model in trained_models.items():
    path = f"models/baseline_{name.lower()}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    size_kb = os.path.getsize(path) / 1024
    saved_table.append([name, path, f"{size_kb:.1f}"])

# Save results CSV
df_res_all = pd.DataFrame(results).T
df_res_all.index.name = "Model"
df_res_all.to_csv("reports/baseline_results.csv")
saved_table.append(["Results CSV", "reports/baseline_results.csv", f"{os.path.getsize('reports/baseline_results.csv') / 1024:.1f}"])

print(tabulate(
    saved_table,
    headers=["Model/Artifact", "File Path", "Size (KB)"],
    tablefmt="pretty", stralign="right"
))
print()


# ================================================================
# 6.12 Final Summary Report
# ================================================================
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}Part 6 Summary Report{Style.RESET_ALL}")
print("=" * 65)

# Calculate string table for report
plain_table = tabulate(
    [[row[0].replace('\x1b[32m', '').replace('\x1b[0m', '')] + row[1:] for row in all_table],
    headers=["Model", "Accuracy", "Precision", "Recall", "F1", "Train Time(s)"],
    tablefmt="grid"
)

rec_model = best_cv_model
if best_cv_model == "RandomForest" or best_cv_model == "LightGBM" or best_cv_model == "XGBoost":
    rec_reason = "It provides state-of-the-art tree ensemble performance, robust to non-linearities, and achieved top CV mean/F1 score."
else:
    rec_reason = "It achieved the highest cross-validation mean and test F1-score across all models."

report_str = f"""================================================================
Part 6 Baseline Models Summary
================================================================

All Models Performance (Sorted by F1-Score):
{plain_table}

Category Winners:
----------------------------------------------------------------
- Highest Accuracy    : {best_acc_model}
- Highest F1-Score    : {best_f1_model}
- Highest CV Mean     : {best_cv_model}
- Fastest Training    : {fastest_model}
- Most Consistent     : {most_consistent} (Lowest CV Std)

Recommendation for Tuning:
----------------------------------------------------------------
Model: {rec_model}
Why  : {rec_reason}
================================================================
"""

print(report_str)

with open("reports/baseline_summary.txt", "w") as f:
    f.write(report_str)

print(f"{Fore.GREEN}{Style.BRIGHT}Part 6 Complete.{Style.RESET_ALL} Run: {Fore.CYAN}python part7_tuning.py{Style.RESET_ALL}\n")
