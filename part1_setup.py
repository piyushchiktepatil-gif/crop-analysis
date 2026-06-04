#!/usr/bin/env python
"""
Part 1 - Project Setup & Data Preparation
==========================================
Crop Recommendation System

This script:
  1. Installs all required libraries
  2. Loads and inspects the dataset
  3. Checks data quality
  4. Encodes labels and splits data
  5. Creates project folder structure
  6. Saves project state to disk
  7. Prints a full initialization summary
"""

import subprocess
import sys
import os

# ================================================================
# STEP 1: Install Required Libraries
# ================================================================
REQUIRED_LIBS = [
    ("pandas",       "pandas"),
    ("numpy",        "numpy"),
    ("matplotlib",   "matplotlib"),
    ("seaborn",      "seaborn"),
    ("plotly",       "plotly"),
    ("scikit-learn", "sklearn"),
    ("xgboost",      "xgboost"),
    ("lightgbm",     "lightgbm"),
    ("shap",         "shap"),
    ("colorama",     "colorama"),
    ("tabulate",     "tabulate"),
]

print("=" * 60)
print("  STEP 1: Installing Required Libraries")
print("=" * 60)

for pip_name, import_name in REQUIRED_LIBS:
    try:
        __import__(import_name)
        print(f"  [OK] {pip_name} (already installed)")
    except ImportError:
        print(f"  [..] Installing {pip_name}...", end=" ", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pip_name, "-q"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print("done")
        else:
            print(f"FAILED\n       {result.stderr.strip()}")

# Now import everything
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from colorama import init, Fore, Back, Style
from tabulate import tabulate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

init(autoreset=True)   # colorama: auto-reset after each print
warnings.filterwarnings("ignore")

# Print colored success for each library
print()
libs_ok = [
    "pandas", "numpy", "matplotlib", "seaborn", "plotly",
    "scikit-learn", "xgboost", "lightgbm", "shap",
    "colorama", "tabulate",
]
for lib in libs_ok:
    print(f"  {Fore.GREEN}[OK]{Style.RESET_ALL} {lib} imported successfully")

print(f"\n  {Fore.GREEN}All {len(libs_ok)} libraries ready.{Style.RESET_ALL}\n")


# ================================================================
# STEP 2: Load Dataset
# ================================================================
DATA_PATH = "data/crop_recommendation.csv"

print("=" * 60)
print(f"  {Fore.CYAN}STEP 2: Loading Dataset{Style.RESET_ALL}")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

# First 10 rows
print(f"\n  {Fore.YELLOW}First 10 Rows:{Style.RESET_ALL}")
print("-" * 60)
print(df.head(10).to_string(index=False))

# Shape
print(f"\n  {Fore.YELLOW}Dataset Shape:{Style.RESET_ALL} {df.shape[0]} rows x {df.shape[1]} columns")

# Column info
print(f"\n  {Fore.YELLOW}Column Info:{Style.RESET_ALL}")
print("-" * 60)
df.info()
print()


# ================================================================
# STEP 3: Dataset Overview - Unique Crops & Value Counts
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 3: Dataset Overview{Style.RESET_ALL}")
print("=" * 60)

total_rows, total_cols = df.shape
print(f"  Total Rows    : {total_rows}")
print(f"  Total Columns : {total_cols}")

crop_list = sorted(df["label"].unique().tolist())
print(f"\n  {Fore.YELLOW}Unique Crops ({len(crop_list)}):{Style.RESET_ALL}")
print("-" * 50)
for i, crop in enumerate(crop_list, 1):
    print(f"   {i:>2}. {crop}")

print(f"\n  {Fore.YELLOW}Crop Distribution:{Style.RESET_ALL}")
print("-" * 50)
print(df["label"].value_counts().to_string())
print()


# ================================================================
# STEP 4: Data Quality Check
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 4: Data Quality Report{Style.RESET_ALL}")
print("=" * 60)


def check_data_quality(df):
    """Check nulls, duplicates, dtypes, and memory usage."""

    # Null values
    null_counts = df.isnull().sum()
    total_nulls = null_counts.sum()
    print(f"\n  {Fore.YELLOW}[1] Null Values per Column:{Style.RESET_ALL}")
    print("-" * 50)
    for col, cnt in null_counts.items():
        print(f"   {col:<15} : {cnt}")
    if total_nulls == 0:
        print(f"   {Fore.GREEN}[PASS] No missing values found.{Style.RESET_ALL}")
    else:
        print(f"   {Fore.RED}[FAIL] {total_nulls} missing value(s) found!{Style.RESET_ALL}")

    # Duplicates
    dup_count = df.duplicated().sum()
    print(f"\n  {Fore.YELLOW}[2] Duplicate Rows:{Style.RESET_ALL}")
    print("-" * 50)
    if dup_count == 0:
        print(f"   {Fore.GREEN}[PASS] No duplicate rows.{Style.RESET_ALL}")
    else:
        print(f"   {Fore.RED}[FAIL] {dup_count} duplicate row(s) found!{Style.RESET_ALL}")

    # Data types
    print(f"\n  {Fore.YELLOW}[3] Data Types:{Style.RESET_ALL}")
    print("-" * 50)
    for col, dtype in df.dtypes.items():
        print(f"   {col:<15} : {dtype}")

    # Memory usage
    mem_bytes = df.memory_usage(deep=True).sum()
    mem_kb = mem_bytes / 1024
    print(f"\n  {Fore.YELLOW}[4] Memory Usage:{Style.RESET_ALL}")
    print("-" * 50)
    print(f"   {mem_bytes:,} bytes  ({mem_kb:.1f} KB)")

    return total_nulls == 0 and dup_count == 0


quality_ok = check_data_quality(df)
print()


# ================================================================
# STEP 5: Statistical Summary (tabulate)
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 5: Statistical Summary{Style.RESET_ALL}")
print("=" * 60)

numeric_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
desc = df[numeric_cols].describe().round(2)

# Format with tabulate
table_data = []
for stat in desc.index:
    row = [stat] + [f"{desc.loc[stat, c]:.2f}" for c in numeric_cols]
    table_data.append(row)

headers = ["Statistic"] + numeric_cols
print(tabulate(table_data, headers=headers, tablefmt="pretty", stralign="right"))
print()


# ================================================================
# STEP 6: Feature / Target Separation + Label Encoding
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 6: Feature/Target Split & Label Encoding{Style.RESET_ALL}")
print("=" * 60)

X = df.drop("label", axis=1)
y = df["label"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# label_mapping: {encoded_int: crop_name}
label_mapping = {int(code): name for code, name in
                 zip(le.transform(le.classes_), le.classes_)}

print(f"\n  {Fore.YELLOW}Label Encoding Map:{Style.RESET_ALL}")
print("-" * 50)
for code in sorted(label_mapping.keys()):
    print(f"   {code:>2}. {label_mapping[code]}")

print(f"\n  Features shape : {X.shape}")
print(f"  Target shape   : {y_encoded.shape}")
print()


# ================================================================
# STEP 7: Train / Test Split
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 7: Train / Test Split{Style.RESET_ALL}")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded,
)

print(f"  X_train : {X_train.shape}")
print(f"  X_test  : {X_test.shape}")
print(f"  y_train : {y_train.shape}")
print(f"  y_test  : {y_test.shape}")

train_dist = pd.Series(y_train).value_counts(normalize=True).sort_index()
test_dist  = pd.Series(y_test).value_counts(normalize=True).sort_index()
dist_df = pd.DataFrame({"Train %": train_dist, "Test %": test_dist}).round(4)
print(f"\n  {Fore.YELLOW}Class Distribution (normalized):{Style.RESET_ALL}")
print(dist_df.to_string())
print()


# ================================================================
# STEP 8: Create Folder Structure & Save State
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 8: Folder Structure & State Save{Style.RESET_ALL}")
print("=" * 60)

FOLDERS = ["data", "models", "plots", "reports", "utils", "state"]
for folder in FOLDERS:
    os.makedirs(folder, exist_ok=True)
    print(f"  [DIR] {folder}/")

# Save state
from utils.state_manager import save_state

project_state = {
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

save_state(project_state)
print()


# ================================================================
# STEP 9: Print CONFIG
# ================================================================
print("=" * 60)
print(f"  {Fore.CYAN}STEP 9: Project Configuration{Style.RESET_ALL}")
print("=" * 60)

from utils.config import CONFIG

border = f"{Fore.CYAN}+{'-' * 58}+{Style.RESET_ALL}"
print(border)
print(f"{Fore.CYAN}|{Style.RESET_ALL}  {'CONFIG KEY':<22}  {'VALUE':<32}  {Fore.CYAN}|{Style.RESET_ALL}")
print(border)
for key, val in CONFIG.items():
    val_str = str(val)
    if len(val_str) > 32:
        val_str = val_str[:29] + "..."
    print(f"{Fore.CYAN}|{Style.RESET_ALL}  {key:<22}  {val_str:<32}  {Fore.CYAN}|{Style.RESET_ALL}")
print(border)
print()


# ================================================================
# STEP 10: Data Validation
# ================================================================
from utils.validator import validate_dataframe

validate_dataframe(df, CONFIG)
print()


# ================================================================
# STEP 11: Final Project Summary
# ================================================================
W = 60  # box width

def box_line(text="", fill=" "):
    """Create a bordered line for the summary box."""
    inner = W - 4
    if text:
        padding = inner - len(text)
        return f"{Fore.CYAN}|{Style.RESET_ALL} {text}{' ' * padding} {Fore.CYAN}|{Style.RESET_ALL}"
    else:
        return f"{Fore.CYAN}+{fill * (W - 2)}+{Style.RESET_ALL}"

print(box_line(fill="="))
print(box_line())

title = CONFIG["PROJECT_NAME"].upper()
pad_l = (W - 4 - len(title)) // 2
pad_r = W - 4 - len(title) - pad_l
print(f"{Fore.CYAN}|{Style.RESET_ALL}{' ' * (pad_l + 1)}{Fore.GREEN}{Style.BRIGHT}{title}{Style.RESET_ALL}{' ' * (pad_r + 1)}{Fore.CYAN}|{Style.RESET_ALL}")

print(box_line())
print(box_line(fill="-"))
print(box_line())
print(box_line(f"{Fore.YELLOW}Dataset{Style.RESET_ALL}"))
print(box_line(f"  Rows        : {df.shape[0]:,}"))
print(box_line(f"  Columns     : {df.shape[1]}"))
print(box_line(f"  Crops       : {len(crop_list)}"))
print(box_line())
print(box_line(f"{Fore.YELLOW}Features{Style.RESET_ALL}"))
feat_str = ", ".join(CONFIG["FEATURE_COLUMNS"])
print(box_line(f"  {feat_str}"))
print(box_line())
print(box_line(f"{Fore.YELLOW}Split{Style.RESET_ALL}"))
print(box_line(f"  Train : {X_train.shape[0]:,} samples (80%)"))
print(box_line(f"  Test  : {X_test.shape[0]:,} samples (20%)"))
print(box_line())
print(box_line(f"{Fore.YELLOW}State{Style.RESET_ALL}"))
print(box_line(f"  Saved to: state/project_state.pkl"))
print(box_line())
print(box_line(fill="-"))
print(box_line())
print(box_line(f"{Fore.YELLOW}Project Roadmap{Style.RESET_ALL}"))

parts = [
    ("Part  1", "Environment Setup & Data Prep", True),
    ("Part  2", "Exploratory Data Analysis", False),
    ("Part  3", "Feature Engineering", False),
    ("Part  4", "Baseline Models", False),
    ("Part  5", "Hyperparameter Tuning", False),
    ("Part  6", "Model Comparison", False),
    ("Part  7", "Ensemble Methods", False),
    ("Part  8", "SHAP Explainability", False),
    ("Part  9", "Error Analysis", False),
    ("Part 10", "Final Model Pipeline", False),
    ("Part 11", "Deployment Prep", False),
    ("Part 12", "Documentation & Reporting", False),
]

for part_num, desc, done in parts:
    mark = f"{Fore.GREEN}[x]{Style.RESET_ALL}" if done else f"{Fore.RED}[ ]{Style.RESET_ALL}"
    print(box_line(f"  {mark} {part_num} - {desc}"))

print(box_line())
print(box_line(fill="="))

print(f"\n  {Fore.GREEN}{Style.BRIGHT}Part 1 Complete.{Style.RESET_ALL} "
      f"Run: {Fore.CYAN}python part2_eda_stats.py{Style.RESET_ALL}\n")
