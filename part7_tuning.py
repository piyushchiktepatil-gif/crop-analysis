#!/usr/bin/env python
"""
Part 7 - Hyperparameter Tuning
======================================
Crop Recommendation System

Steps:
  1. Load state & show Top 3 baseline models
  2. Tune RandomForest (RandomizedSearchCV)
  3. Tune XGBoost (RandomizedSearchCV)
  4. Tune LightGBM (RandomizedSearchCV)
  5. Fine-tune best model (GridSearchCV)
  6. Evaluate best_model before/after
  7. Plot learning curve
  8. Plot validation curve
  9. 10-fold cross-validation
 10. Generate tuning summary CSV
 11. Test tune_model utility
 12. Final tuning report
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

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, StratifiedKFold, cross_val_score, learning_curve, validation_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tabulate import tabulate
from colorama import init, Fore, Style, Back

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
model_selection_report = state.get("model_selection_report", {})
cv_results = state.get("cv_results", {})

# Helper to get baseline accuracy for a model
def get_baseline_metrics(name):
    try:
        model = pickle.load(open(f"models/baseline_{name.lower()}.pkl", "rb"))
        preds = model.predict(X_test_final)
        acc = accuracy_score(y_test, preds)
        return acc
    except:
        return 0.0

print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PART 7: Hyperparameter Tuning{Style.RESET_ALL}")
print("=" * 65)
print()


# ================================================================
# 7.1 Top 3 Models to Tune
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.1] Top 3 Baseline Models (by CV Accuracy){Style.RESET_ALL}")
print("-" * 65)

# Calculate CV means
cv_means = {name: scores.mean() for name, scores in cv_results.items()}
top_3 = sorted(cv_means.items(), key=lambda x: x[1], reverse=True)[:3]
top_3_names = [x[0] for x in top_3]

print(f"  {Back.BLUE}{Fore.WHITE}{Style.BRIGHT} MODELS SELECTED FOR TUNING {Style.RESET_ALL}")
for i, (name, cv_mean) in enumerate(top_3, 1):
    base_acc = get_baseline_metrics(name)
    print(f"  {i}. {Fore.YELLOW}{name:<15}{Style.RESET_ALL} | Baseline Acc: {base_acc:.4f} | Baseline CV: {cv_mean:.4f}")
print()

tuning_results = {}

# ================================================================
# 7.2 Tune RandomForest
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.2] Tune RandomForestClassifier{Style.RESET_ALL}")
print("-" * 65)

rf_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

print("  Tuning Random Forest... (this may take a minute)")
rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=rf_grid,
    n_iter=20, cv=5, scoring='f1_weighted', random_state=42, n_jobs=-1
)

t0 = time.time()
rf_search.fit(X_train_final, y_train)
t_rf = time.time() - t0

print(f"  Best Params : {Fore.GREEN}{rf_search.best_params_}{Style.RESET_ALL}")
print(f"  Best CV F1  : {Fore.GREEN}{rf_search.best_score_:.4f}{Style.RESET_ALL}")
print(f"  Time        : {t_rf:.2f}s")
print()

tuning_results["RandomForest"] = {
    "best_estimator": rf_search.best_estimator_,
    "best_params": rf_search.best_params_,
    "best_score": rf_search.best_score_,
    "baseline_acc": get_baseline_metrics("RandomForest")
}


# ================================================================
# 7.3 Tune XGBoost
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.3] Tune XGBClassifier{Style.RESET_ALL}")
print("-" * 65)

xgb_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7, 9],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0]
}

print("  Tuning XGBoost... (this may take a minute)")
xgb_search = RandomizedSearchCV(
    XGBClassifier(eval_metric='mlogloss', random_state=42),
    param_distributions=xgb_grid,
    n_iter=20, cv=5, scoring='f1_weighted', random_state=42, n_jobs=-1
)

t0 = time.time()
xgb_search.fit(X_train_final, y_train)
t_xgb = time.time() - t0

print(f"  {Back.GREEN}{Fore.BLACK}{Style.BRIGHT} XGBoost Best Params {Style.RESET_ALL} {xgb_search.best_params_}")
print(f"  {Back.GREEN}{Fore.BLACK}{Style.BRIGHT} XGBoost Best CV F1  {Style.RESET_ALL} {xgb_search.best_score_:.4f}")
print(f"  Time        : {t_xgb:.2f}s")
print()

tuning_results["XGBoost"] = {
    "best_estimator": xgb_search.best_estimator_,
    "best_params": xgb_search.best_params_,
    "best_score": xgb_search.best_score_,
    "baseline_acc": get_baseline_metrics("XGBoost")
}


# ================================================================
# 7.4 Tune LightGBM
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.4] Tune LGBMClassifier{Style.RESET_ALL}")
print("-" * 65)

lgbm_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [-1, 10, 20],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [31, 50, 70],
    "min_child_samples": [20, 30, 50]
}

print("  Tuning LightGBM... (this may take a minute)")
lgbm_search = RandomizedSearchCV(
    LGBMClassifier(random_state=42, verbose=-1),
    param_distributions=lgbm_grid,
    n_iter=20, cv=5, scoring='f1_weighted', random_state=42, n_jobs=-1
)

t0 = time.time()
lgbm_search.fit(X_train_final, y_train)
t_lgbm = time.time() - t0

print(f"  Best Params : {Fore.GREEN}{lgbm_search.best_params_}{Style.RESET_ALL}")
print(f"  Best CV F1  : {Fore.GREEN}{lgbm_search.best_score_:.4f}{Style.RESET_ALL}")
print(f"  Time        : {t_lgbm:.2f}s")
print()

tuning_results["LightGBM"] = {
    "best_estimator": lgbm_search.best_estimator_,
    "best_params": lgbm_search.best_params_,
    "best_score": lgbm_search.best_score_,
    "baseline_acc": get_baseline_metrics("LightGBM")
}


# ================================================================
# 7.5 Fine-Tune Best Model (GridSearchCV)
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.5] Fine-Tune Best Overall Model (GridSearchCV){Style.RESET_ALL}")
print("-" * 65)

best_overall_name = max(tuning_results.items(), key=lambda x: x[1]["best_score"])[0]
best_random_score = tuning_results[best_overall_name]["best_score"]
best_params = tuning_results[best_overall_name]["best_params"]

print(f"  Best model overall from RandomSearch: {Fore.YELLOW}{best_overall_name}{Style.RESET_ALL}")
print("  Running Fine GridSearch around best parameters...")

# Create a narrow grid around best params (simplified for demonstration)
fine_grid = {}
if best_overall_name == "RandomForest":
    fine_grid = {
        "n_estimators": [best_params["n_estimators"] - 50, best_params["n_estimators"], best_params["n_estimators"] + 50],
        "max_depth": [best_params["max_depth"]] if best_params["max_depth"] else [None, 50],
        "min_samples_split": [max(2, best_params["min_samples_split"] - 1), best_params["min_samples_split"]],
    }
    # Clean up invalid values
    fine_grid["n_estimators"] = [n for n in fine_grid["n_estimators"] if n > 0]
    base_model = RandomForestClassifier(random_state=42, n_jobs=-1, 
                                        min_samples_leaf=best_params["min_samples_leaf"],
                                        max_features=best_params["max_features"])

elif best_overall_name == "XGBoost":
    fine_grid = {
        "n_estimators": [max(50, best_params["n_estimators"] - 50), best_params["n_estimators"], best_params["n_estimators"] + 50],
        "max_depth": [max(1, best_params["max_depth"] - 1), best_params["max_depth"]],
    }
    base_model = XGBClassifier(eval_metric='mlogloss', random_state=42,
                               learning_rate=best_params["learning_rate"],
                               subsample=best_params["subsample"],
                               colsample_bytree=best_params["colsample_bytree"])

elif best_overall_name == "LightGBM":
    fine_grid = {
        "n_estimators": [max(50, best_params["n_estimators"] - 50), best_params["n_estimators"], best_params["n_estimators"] + 50],
        "num_leaves": [max(10, best_params["num_leaves"] - 10), best_params["num_leaves"], best_params["num_leaves"] + 10],
    }
    base_model = LGBMClassifier(random_state=42, verbose=-1,
                                max_depth=best_params["max_depth"],
                                learning_rate=best_params["learning_rate"],
                                min_child_samples=best_params["min_child_samples"])

grid_search = GridSearchCV(
    base_model,
    param_grid=fine_grid,
    cv=5, scoring='f1_weighted', n_jobs=-1
)
grid_search.fit(X_train_final, y_train)

best_grid_score = grid_search.best_score_
improvement = best_grid_score - best_random_score

print(tabulate([
    ["RandomizedSearch", f"{best_random_score:.5f}"],
    ["Fine GridSearch", f"{best_grid_score:.5f}"],
    ["Improvement", f"{improvement:+.5f}"]
], headers=["Stage", "Best Score"], tablefmt="pretty"))
print()

# Update the best model with the grid search result if it improved
if improvement > 0:
    best_model = grid_search.best_estimator_
    final_best_params = grid_search.best_params_
else:
    best_model = tuning_results[best_overall_name]["best_estimator"]
    final_best_params = best_params

# Save the final best model params to the tuning_results for reporting
tuning_results[best_overall_name]["best_estimator"] = best_model
tuning_results[best_overall_name]["best_params"].update(final_best_params)


# ================================================================
# 7.6 Evaluate Best Model Before/After
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.6] Evaluate Best Model (Before/After){Style.RESET_ALL}")
print("-" * 65)

# Get baseline model for the best overall algorithm
baseline_model = pickle.load(open(f"models/baseline_{best_overall_name.lower()}.pkl", "rb"))
base_preds = baseline_model.predict(X_test_final)

# Predict with tuned model
tuned_preds = best_model.predict(X_test_final)

metrics = ["Accuracy", "Precision", "Recall", "F1"]
base_scores = [
    accuracy_score(y_test, base_preds),
    precision_score(y_test, base_preds, average="weighted", zero_division=0),
    recall_score(y_test, base_preds, average="weighted", zero_division=0),
    f1_score(y_test, base_preds, average="weighted", zero_division=0)
]

tuned_scores = [
    accuracy_score(y_test, tuned_preds),
    precision_score(y_test, tuned_preds, average="weighted", zero_division=0),
    recall_score(y_test, tuned_preds, average="weighted", zero_division=0),
    f1_score(y_test, tuned_preds, average="weighted", zero_division=0)
]

comp_table = []
for m, b, t in zip(metrics, base_scores, tuned_scores):
    diff = t - b
    diff_str = f"{Fore.GREEN}{diff:+.4f}{Style.RESET_ALL}" if diff > 0 else (f"{diff:+.4f}" if diff == 0 else f"{Fore.RED}{diff:+.4f}{Style.RESET_ALL}")
    comp_table.append([m, f"{b:.4f}", f"{t:.4f}", diff_str])

print(tabulate(comp_table, headers=["Metric", "Baseline", "Tuned", "Improvement"], tablefmt="pretty", stralign="right"))

path = "models/best_model_tuned.pkl"
with open(path, "wb") as f:
    pickle.dump(best_model, f)
print(f"\n  Saved tuned model as: {Fore.GREEN}{path}{Style.RESET_ALL}\n")


# ================================================================
# 7.7 Plot Learning Curve
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.7] Plot Learning Curve{Style.RESET_ALL}")
print("-" * 65)

train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train_final, y_train, 
    cv=5, scoring='f1_weighted', n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 5)
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(train_sizes, train_mean, 'o-', color="red", label="Training Score")
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="red")
ax.plot(train_sizes, val_mean, 'o-', color="green", label="Cross-validation Score")
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color="green")

ax.set_title(f"Learning Curve ({best_overall_name})", fontsize=14, fontweight="bold")
ax.set_xlabel("Training Examples", fontsize=12)
ax.set_ylabel("F1 Score", fontsize=12)
ax.legend(loc="best")
ax.grid(alpha=0.3)

os.makedirs("plots", exist_ok=True)
fig.savefig("plots/learning_curve.png", dpi=150)
plt.close(fig)

print(f"  {Fore.GREEN}[SAVED]{Style.RESET_ALL} plots/learning_curve.png")

# Interpretation
gap = train_mean[-1] - val_mean[-1]
print("  Interpretation: ", end="")
if gap > 0.05:
    print(f"{Fore.YELLOW}Overfitting{Style.RESET_ALL} (High variance. Train score is much higher than validation score.)")
elif val_mean[-1] < 0.8:
    print(f"{Fore.RED}Underfitting{Style.RESET_ALL} (High bias. Both scores are relatively low.)")
else:
    print(f"{Fore.GREEN}Well-Fitted{Style.RESET_ALL} (Training and validation scores converge to a high value with a small gap.)")
print()


# ================================================================
# 7.8 Plot Validation Curve
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.8] Plot Validation Curve (n_estimators){Style.RESET_ALL}")
print("-" * 65)

param_name = "n_estimators"
param_range = [50, 100, 150, 200, 250, 300]

train_scores_vc, val_scores_vc = validation_curve(
    best_model, X_train_final, y_train,
    param_name=param_name, param_range=param_range,
    cv=5, scoring="f1_weighted", n_jobs=-1
)

train_mean_vc = np.mean(train_scores_vc, axis=1)
train_std_vc = np.std(train_scores_vc, axis=1)
val_mean_vc = np.mean(val_scores_vc, axis=1)
val_std_vc = np.std(val_scores_vc, axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(param_range, train_mean_vc, 'o-', color="red", label="Training Score")
ax.fill_between(param_range, train_mean_vc - train_std_vc, train_mean_vc + train_std_vc, alpha=0.1, color="red")
ax.plot(param_range, val_mean_vc, 'o-', color="green", label="Cross-validation Score")
ax.fill_between(param_range, val_mean_vc - val_std_vc, val_mean_vc + val_std_vc, alpha=0.1, color="green")

best_idx = np.argmax(val_mean_vc)
best_val = param_range[best_idx]
ax.axvline(best_val, color='blue', linestyle='--', label=f"Sweet Spot ({best_val})")

ax.set_title(f"Validation Curve ({param_name})", fontsize=14, fontweight="bold")
ax.set_xlabel(param_name, fontsize=12)
ax.set_ylabel("F1 Score", fontsize=12)
ax.legend(loc="best")
ax.grid(alpha=0.3)

fig.savefig("plots/validation_curve.png", dpi=150)
plt.close(fig)

print(f"  {Fore.GREEN}[SAVED]{Style.RESET_ALL} plots/validation_curve.png")
print(f"  Optimal {param_name} value (Sweet Spot): {Fore.YELLOW}{best_val}{Style.RESET_ALL}")
print()


# ================================================================
# 7.9 10-Fold CV on Best Model
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.9] 10-Fold Stratified CV on Tuned Model{Style.RESET_ALL}")
print("-" * 65)

skf_10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
fold_results = []
sys.stdout.write("  Running 10 folds: ")

for fold, (train_idx, val_idx) in enumerate(skf_10.split(X_train_final, y_train), 1):
    sys.stdout.write(f"{fold}..")
    sys.stdout.flush()
    
    from sklearn.base import clone
    model_clone = clone(best_model)
    model_clone.fit(X_train_final[train_idx], y_train[train_idx])
    
    preds_fold = model_clone.predict(X_train_final[val_idx])
    y_val_fold = y_train[val_idx]
    
    acc = accuracy_score(y_val_fold, preds_fold)
    prec = precision_score(y_val_fold, preds_fold, average='weighted', zero_division=0)
    rec = recall_score(y_val_fold, preds_fold, average='weighted', zero_division=0)
    f1 = f1_score(y_val_fold, preds_fold, average='weighted', zero_division=0)
    
    fold_results.append([f"Fold {fold}", acc, prec, rec, f1])

print(" Done.\n")

fold_df = pd.DataFrame(fold_results, columns=["Fold", "Accuracy", "Precision", "Recall", "F1"])
print(tabulate(fold_df, headers="keys", tablefmt="pretty", showindex=False, floatfmt=".4f"))

print("\n  Final 10-Fold CV Mean ± Std:")
print(f"  Accuracy : {fold_df['Accuracy'].mean():.4f} ± {fold_df['Accuracy'].std():.4f}")
print(f"  Precision: {fold_df['Precision'].mean():.4f} ± {fold_df['Precision'].std():.4f}")
print(f"  Recall   : {fold_df['Recall'].mean():.4f} ± {fold_df['Recall'].std():.4f}")
print(f"  F1-Score : {fold_df['F1'].mean():.4f} ± {fold_df['F1'].std():.4f}")

fold_df.to_csv("reports/cv_10fold_results.csv", index=False)
print("\n  Saved: reports/cv_10fold_results.csv")

# Plot fold accuracy
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(1, 11), fold_df["Accuracy"], marker='o', linestyle='-', color='#E91E63')
ax.axhline(fold_df['Accuracy'].mean(), color='black', linestyle='--', label=f"Mean: {fold_df['Accuracy'].mean():.4f}")
ax.set_xticks(range(1, 11))
ax.set_title("10-Fold Cross-Validation Accuracy", fontsize=14, fontweight="bold")
ax.set_xlabel("Fold", fontsize=12)
ax.set_ylabel("Accuracy", fontsize=12)
ax.legend()
ax.grid(alpha=0.3)
fig.savefig("plots/cv_10fold.png", dpi=150)
plt.close(fig)
print("  Saved: plots/cv_10fold.png\n")


# ================================================================
# 7.10 Tuning Summary
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.10] Tuning Summary DataFrame{Style.RESET_ALL}")
print("-" * 65)

summary_rows = []
for name, data in tuning_results.items():
    tuned_preds_tmp = data["best_estimator"].predict(X_test_final)
    tuned_acc = accuracy_score(y_test, tuned_preds_tmp)
    base_acc = data["baseline_acc"]
    
    imp_pct = ((tuned_acc - base_acc) / base_acc) * 100 if base_acc > 0 else 0.0
    
    # Format params compactly
    params_str = ", ".join([f"{k}={v}" for k, v in data["best_params"].items()])
    if len(params_str) > 40:
        params_str = params_str[:37] + "..."
        
    summary_rows.append([
        name,
        f"{base_acc:.4f}",
        f"{tuned_acc:.4f}",
        f"{imp_pct:+.2f}%",
        params_str
    ])

print(tabulate(
    summary_rows,
    headers=["Model", "Baseline Accuracy", "Tuned Accuracy", "Improvement %", "Best Params Summary"],
    tablefmt="grid",
    stralign="center"
))

summary_df = pd.DataFrame(summary_rows, columns=["Model", "Baseline Accuracy", "Tuned Accuracy", "Improvement %", "Best Params Summary"])
summary_df.to_csv("reports/tuning_summary.csv", index=False)
print("  Saved: reports/tuning_summary.csv\n")


# ================================================================
# 7.11 Test utils.tuner.py
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[7.11] Test utils.tuner.py Utility{Style.RESET_ALL}")
print("-" * 65)

from utils.tuner import tune_model

print("  Testing utils.tuner.py with a quick DecisionTree search...")
test_grid = {"max_depth": [5, 10, None], "min_samples_split": [2, 5]}
from sklearn.tree import DecisionTreeClassifier
_, test_params, test_score = tune_model(
    DecisionTreeClassifier(random_state=42), 
    test_grid, 
    X_train_final, y_train, 
    search_type='grid', cv=3
)
print(f"  Test result params: {test_params}")
print(f"  Test result score : {test_score:.4f}")
print()


# ================================================================
# 7.12 Final Part 7 Summary
# ================================================================
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}Part 7 Summary Report{Style.RESET_ALL}")
print("=" * 65)

report_text = f"""================================================================
Part 7 Hyperparameter Tuning Summary
================================================================

1. Models Tuned & Before/After Comparison
----------------------------------------------------------------
"""
for row in summary_rows:
    report_text += f"{row[0]:<15} | Base: {row[1]} -> Tuned: {row[2]} ({row[3]})\n"

report_text += f"""
2. Best Hyperparameters Identified
----------------------------------------------------------------
"""
for name, data in tuning_results.items():
    report_text += f"[{name}]\n"
    for k, v in data["best_params"].items():
        report_text += f"  {k} = {v}\n"
    report_text += "\n"

report_text += f"""
3. Final Chosen Model
----------------------------------------------------------------
Model Name : {best_overall_name}
Reason     : Achieved the highest F1-Score after randomized and fine grid search.
Saved To   : models/best_model_tuned.pkl

4. Learning Curve Analysis
----------------------------------------------------------------
Interpretation: {'Overfitting' if gap > 0.05 else 'Well-Fitted'}
(Training and validation scores converge to a high value with a small gap.)
================================================================
"""

print(report_text)

with open("reports/tuning_summary.txt", "w") as f:
    f.write(report_text)

print(f"{Fore.GREEN}{Style.BRIGHT}Part 7 Complete.{Style.RESET_ALL} Run: {Fore.CYAN}python part8_evaluation.py{Style.RESET_ALL}\n")
