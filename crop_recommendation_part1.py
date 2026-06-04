# %% [markdown]
# # Crop Recommendation System - Part 1: Project Setup & Data Preparation
# ---

# %% ============================================================
# CELL 1: Install Libraries & Import Statements
# ============================================================
"""
Run the pip install line once (uncomment if needed).
All imports for the entire project are gathered here.
"""

# --- Uncomment the line below to install all dependencies at once ---
# !pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost lightgbm shap

# Core data manipulation
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Machine learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score
)

# Ensemble & boosting models
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb

# Explainability
import shap

# Utilities
import pickle
import os
import warnings

warnings.filterwarnings("ignore")
print("[OK] All libraries imported successfully!")


# %% ============================================================
# CELL 2: Load Dataset
# ============================================================
"""
Load the Kaggle Crop Recommendation CSV into a DataFrame.
Update the path below if your file is in a different location.
"""

CSV_PATH = "Crop_recommendation.csv"   # <-- adjust if needed

df = pd.read_csv(CSV_PATH)

# --- First 10 rows ---
print("=" * 70)
print("  FIRST 10 ROWS")
print("=" * 70)
print(df.head(10).to_string(index=False))

# --- Shape ---
print(f"\n  Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")

# --- Column names & data types ---
print("\n" + "=" * 70)
print("  COLUMN INFO")
print("=" * 70)
df.info()


# %% ============================================================
# CELL 3: Dataset Overview - Unique Crops & Value Counts
# ============================================================

total_rows, total_cols = df.shape
print("=" * 70)
print("  DATASET OVERVIEW")
print("=" * 70)
print(f"Total Rows    : {total_rows}")
print(f"Total Columns : {total_cols}")

# Unique crop labels
crop_list = sorted(df["label"].unique().tolist())
print(f"\n  Unique Crops ({len(crop_list)}):")
for i, crop in enumerate(crop_list, 1):
    print(f"   {i:>2}. {crop}")

# Value counts
print("\n" + "-" * 40)
print("  Crop Distribution (value_counts):")
print("-" * 40)
print(df["label"].value_counts().to_string())


# %% ============================================================
# CELL 4: Data Quality Report
# ============================================================

print("=" * 70)
print("  DATA QUALITY REPORT")
print("=" * 70)

# Null / missing values per column
print("\n[1] Null / Missing Values per Column:")
null_counts = df.isnull().sum()
print(null_counts.to_string())
print(f"   >> Total missing values: {null_counts.sum()}")

# Duplicate rows
dup_count = df.duplicated().sum()
print(f"\n[2] Duplicate Rows: {dup_count}")

# Data types
print("\n[3] Data Types:")
print(df.dtypes.to_string())

# Memory usage
mem = df.memory_usage(deep=True)
print("\n[4] Memory Usage (bytes):")
print(mem.to_string())
print(f"   >> Total: {mem.sum():,} bytes  ({mem.sum() / 1024:.1f} KB)")


# %% ============================================================
# CELL 5: Statistical Summary (describe)
# ============================================================

numeric_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

desc = df[numeric_cols].describe().round(2)

print("=" * 70)
print("  STATISTICAL SUMMARY (rounded to 2 d.p.)")
print("=" * 70)
print(desc.to_string())

# If running in Jupyter / Colab, the styled version renders nicely:
# desc.style.set_caption("Statistical Summary").format("{:.2f}")


# %% ============================================================
# CELL 6: Feature / Target Separation + Label Encoding
# ============================================================

X = df.drop(columns=["label"])
y = df["label"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Build readable mapping  {original_label: encoded_int}
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))

print("=" * 70)
print("  LABEL ENCODING MAP")
print("=" * 70)
for crop_name, code in sorted(label_mapping.items(), key=lambda x: x[1]):
    print(f"   {code:>2}  -->  {crop_name}")

print(f"\nFeatures shape : {X.shape}")
print(f"Target shape   : {y_encoded.shape}")


# %% ============================================================
# CELL 7: Train / Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded,
)

print("=" * 70)
print("  TRAIN / TEST SPLIT")
print("=" * 70)
print(f"X_train : {X_train.shape}")
print(f"X_test  : {X_test.shape}")
print(f"y_train : {y_train.shape}")
print(f"y_test  : {y_test.shape}")

# Class distribution (normalized)
train_dist = pd.Series(y_train).value_counts(normalize=True).sort_index()
test_dist  = pd.Series(y_test).value_counts(normalize=True).sort_index()

dist_df = pd.DataFrame({"Train %": train_dist, "Test %": test_dist}).round(4)
print("\n  Class Distribution (normalized):")
print(dist_df.to_string())


# %% ============================================================
# CELL 8: Save Project State to Disk (pickle)
# ============================================================

state = {
    "df": df,
    "X": X,
    "y_encoded": y_encoded,
    "X_train": X_train,
    "X_test": X_test,
    "y_train": y_train,
    "y_test": y_test,
    "le": le,
    "label_mapping": label_mapping,
    "crop_list": crop_list,
}

PICKLE_PATH = "project_state.pkl"

with open(PICKLE_PATH, "wb") as f:
    pickle.dump(state, f)

file_size = os.path.getsize(PICKLE_PATH) / 1024
print(f"[SAVE] Saved {len(state)} variables --> {PICKLE_PATH}  ({file_size:.1f} KB)")


# %% ============================================================
# CELL 9: Reusable Loader & Saver Functions
# ============================================================

def load_project_state(path: str = "project_state.pkl") -> dict:
    """Load all saved project variables from disk."""
    with open(path, "rb") as f:
        state = pickle.load(f)
    print(f"[LOAD] Loaded {len(state)} variables from {path}")
    return state


def save_project_state(updates: dict, path: str = "project_state.pkl") -> None:
    """
    Merge *updates* into the existing saved state and write back.
    Creates a new file if one does not exist.
    """
    if os.path.exists(path):
        with open(path, "rb") as f:
            state = pickle.load(f)
    else:
        state = {}

    state.update(updates)

    with open(path, "wb") as f:
        pickle.dump(state, f)

    print(f"[SAVE] Saved/updated {len(updates)} variable(s) --> {path}  "
          f"(total keys: {len(state)})")


# Quick round-trip test
_test = load_project_state()
print(f"   Keys: {list(_test.keys())}")


# %% ============================================================
# CELL 10: Project Configuration (CONFIG dict)
# ============================================================

CONFIG = {
    "RANDOM_STATE": 42,
    "TEST_SIZE": 0.2,
    "TARGET_COLUMN": "label",
    "FEATURE_COLUMNS": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
    "N_CLASSES": len(crop_list),
    "PROJECT_NAME": "Crop Recommendation System",
}

print("=" * 70)
print("  PROJECT CONFIGURATION")
print("=" * 70)
for key, val in CONFIG.items():
    print(f"   {key:<20} : {val}")

# Persist CONFIG alongside the rest of the state
save_project_state({"CONFIG": CONFIG})


# %% ============================================================
# CELL 11: Data Validation Function
# ============================================================

def validate_dataframe(df: pd.DataFrame, config: dict) -> None:
    """
    Run five data-quality checks against a DataFrame
    using the project configuration dictionary.
    """
    print("=" * 70)
    print("  DATA VALIDATION")
    print("=" * 70)

    checks = []

    # 1. All expected feature columns present
    missing_cols = [c for c in config["FEATURE_COLUMNS"] if c not in df.columns]
    if not missing_cols:
        checks.append(("Feature columns present", "[PASS]", ""))
    else:
        checks.append(("Feature columns present", "[FAIL]",
                        f"Missing: {missing_cols}"))

    # 2. No null values
    total_nulls = df.isnull().sum().sum()
    if total_nulls == 0:
        checks.append(("No null values", "[PASS]", ""))
    else:
        checks.append(("No null values", "[FAIL]",
                        f"{total_nulls} null(s) found"))

    # 3. Label column exists
    if config["TARGET_COLUMN"] in df.columns:
        checks.append(("Label column exists", "[PASS]", ""))
    else:
        checks.append(("Label column exists", "[FAIL]",
                        f"'{config['TARGET_COLUMN']}' not found"))

    # 4. Feature columns are numeric
    non_numeric = [
        c for c in config["FEATURE_COLUMNS"]
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if not non_numeric:
        checks.append(("Features are numeric", "[PASS]", ""))
    else:
        checks.append(("Features are numeric", "[FAIL]",
                        f"Non-numeric: {non_numeric}"))

    # 5. No negative values in N, P, K, rainfall
    non_neg_cols = ["N", "P", "K", "rainfall"]
    neg_cols = [
        c for c in non_neg_cols
        if c in df.columns and (df[c] < 0).any()
    ]
    if not neg_cols:
        checks.append(("No negatives (N/P/K/rainfall)", "[PASS]", ""))
    else:
        checks.append(("No negatives (N/P/K/rainfall)", "[FAIL]",
                        f"Negatives in: {neg_cols}"))

    # Print results
    for name, status, reason in checks:
        line = f"   {status}  {name}"
        if reason:
            line += f"  -- {reason}"
        print(line)

    passed = sum(1 for _, s, _ in checks if "PASS" in s)
    print(f"\n   Result: {passed}/{len(checks)} checks passed.")


# Run it
validate_dataframe(df, CONFIG)


# %% ============================================================
# CELL 12: Project Summary (Markdown for Colab / IPython)
# ============================================================

try:
    from IPython.display import display, Markdown

    summary_md = f"""
# Crop Recommendation System

---

## Dataset Information
| Item | Value |
|------|-------|
| **Rows** | {df.shape[0]:,} |
| **Columns** | {df.shape[1]} |
| **Unique Crops** | {CONFIG['N_CLASSES']} |

## Features
`{' | '.join(CONFIG['FEATURE_COLUMNS'])}`

## Target
`{CONFIG['TARGET_COLUMN']}` -- encoded via `LabelEncoder` ({CONFIG['N_CLASSES']} classes)

## Train / Test Split
| Set | Samples |
|-----|---------|
| **Train** | {X_train.shape[0]:,} |
| **Test** | {X_test.shape[0]:,} |
| **Split Ratio** | {int((1 - CONFIG['TEST_SIZE']) * 100)}% / {int(CONFIG['TEST_SIZE'] * 100)}% |

## Project Roadmap
- [x] Part 1 -- Environment Setup & Data Preparation
- [ ] Part 2 -- Exploratory Data Analysis (EDA)
- [ ] Part 3 -- Feature Engineering
- [ ] Part 4 -- Baseline Models
- [ ] Part 5 -- Hyperparameter Tuning
- [ ] Part 6 -- Model Comparison
- [ ] Part 7 -- Ensemble Methods
- [ ] Part 8 -- SHAP Explainability
- [ ] Part 9 -- Error Analysis
- [ ] Part 10 -- Final Model Pipeline
- [ ] Part 11 -- Deployment Prep
- [ ] Part 12 -- Documentation & Reporting

---
*State saved to `project_state.pkl` -- reload anytime with `load_project_state()`*
"""
    display(Markdown(summary_md))

except ImportError:
    # Fallback: plain-text summary for non-IPython environments
    print("=" * 70)
    print(f"  {CONFIG['PROJECT_NAME']}")
    print("=" * 70)
    print(f"   Rows          : {df.shape[0]:,}")
    print(f"   Columns       : {df.shape[1]}")
    print(f"   Unique Crops  : {CONFIG['N_CLASSES']}")
    print(f"   Features      : {', '.join(CONFIG['FEATURE_COLUMNS'])}")
    print(f"   Target        : {CONFIG['TARGET_COLUMN']}")
    print(f"   Train samples : {X_train.shape[0]:,}")
    print(f"   Test samples  : {X_test.shape[0]:,}")
    print(f"   State file    : project_state.pkl")
    print("=" * 70)

print("\n[DONE] Part 1 complete -- all data prepared and saved!")
