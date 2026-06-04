#!/usr/bin/env python
"""
Part 4 - Data Preprocessing Pipeline
======================================
Crop Recommendation System

Steps:
  1. Check & handle duplicates
  2. Winsorize (IQR capping) outliers
  3. Train/test split + StandardScaler
  4. Verify scaling correctness
  5. Test label utilities
  6. MinMaxScaler alternative
  7. Test preprocessor utility
  8. Data leakage audit
  9. Preprocessing report
 10. Save deployment artifacts
 11. Test CropPreprocessor class
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from tabulate import tabulate
from colorama import init, Fore, Style

init(autoreset=True)

# ----------------------------------------------------------------
# Load state & config
# ----------------------------------------------------------------
from utils.state_manager import load_state, save_state
from utils.config import CONFIG

state = load_state()
df = state["df"].copy()
le = state["le"]
label_mapping = state["label_mapping"]
crop_list = state["crop_list"]
FEATURES = CONFIG["FEATURE_COLUMNS"]

print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}PART 4: Data Preprocessing Pipeline{Style.RESET_ALL}")
print("=" * 65)
print()


# ================================================================
# STEP 1: Check & Handle Duplicates
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 1] Duplicate Handling{Style.RESET_ALL}")
print("-" * 65)

dup_count = df.duplicated().sum()
print(f"  Duplicates found  : {dup_count}")
print(f"  Shape before      : {df.shape}")

df_clean = df.drop_duplicates().reset_index(drop=True)

print(f"  Shape after       : {df_clean.shape}")
print(f"  Rows removed      : {df.shape[0] - df_clean.shape[0]}")

null_check = df_clean.isnull().sum().sum()
print(f"  Nulls in df_clean : {null_check}")

save_state({"df_clean": df_clean})
print(f"  {Fore.GREEN}[DONE] Step 1 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 2: Winsorize Features (IQR Capping)
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 2] Winsorize Features (IQR Capping){Style.RESET_ALL}")
print("-" * 65)


def winsorize_features(df, feature_columns):
    """Cap outliers at Q1 - 1.5*IQR and Q3 + 1.5*IQR for each feature."""
    df_out = df.copy()
    # Cast feature columns to float so IQR bounds can be assigned
    for feat in feature_columns:
        df_out[feat] = df_out[feat].astype(float)
    report = []
    for feat in feature_columns:
        Q1 = df_out[feat].quantile(0.25)
        Q3 = df_out[feat].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        mask_lo = df_out[feat] < lower
        mask_hi = df_out[feat] > upper
        capped = int(mask_lo.sum() + mask_hi.sum())

        df_out.loc[mask_lo, feat] = lower
        df_out.loc[mask_hi, feat] = upper

        report.append([feat, capped, f"{lower:.2f}", f"{upper:.2f}"])

    return df_out, report


df_processed, cap_report = winsorize_features(df_clean, FEATURES)

print(tabulate(
    cap_report,
    headers=["Feature", "Values Capped", "Lower Bound", "Upper Bound"],
    tablefmt="pretty",
    stralign="right",
))

save_state({"df_processed": df_processed})
print(f"  {Fore.GREEN}[DONE] Step 2 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 3: Re-split + StandardScaler
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 3] Train/Test Split + StandardScaler{Style.RESET_ALL}")
print("-" * 65)

X = df_processed[FEATURES]
y = df_processed[CONFIG["TARGET_COLUMN"]]

le_new = LabelEncoder()
y_encoded = le_new.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=CONFIG["TEST_SIZE"],
    random_state=CONFIG["RANDOM_STATE"],
    stratify=y_encoded,
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"  X_train_scaled : {X_train_scaled.shape}")
print(f"  X_test_scaled  : {X_test_scaled.shape}")

# Save scaler
os.makedirs("models", exist_ok=True)
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print(f"  Scaler saved   : models/scaler.pkl")

save_state({
    "X": X, "y_encoded": y_encoded,
    "X_train": X_train, "X_test": X_test,
    "y_train": y_train, "y_test": y_test,
    "X_train_scaled": X_train_scaled,
    "X_test_scaled": X_test_scaled,
    "scaler": scaler, "le": le_new,
})
print(f"  {Fore.GREEN}[DONE] Step 3 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 4: Verify Scaling Correctness
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 4] Verify Scaling{Style.RESET_ALL}")
print("-" * 65)


def verify_scaling(X_train_scaled, X_test_scaled, feature_names):
    """Check that train means ~ 0 and stds ~ 1."""
    rows = []
    warnings = 0
    for i, feat in enumerate(feature_names):
        tr_mean = X_train_scaled[:, i].mean()
        tr_std  = X_train_scaled[:, i].std()
        te_mean = X_test_scaled[:, i].mean()
        te_std  = X_test_scaled[:, i].std()

        warn = ""
        if abs(tr_mean) > 0.1 or abs(tr_std - 1.0) > 0.1:
            warn = f"{Fore.YELLOW}[!]{Style.RESET_ALL}"
            warnings += 1
        if abs(te_mean) > 0.1 or abs(te_std - 1.0) > 0.1:
            warn = f"{Fore.YELLOW}[!]{Style.RESET_ALL}"
            warnings += 1

        rows.append([
            feat,
            f"{tr_mean:.6f}", f"{tr_std:.6f}",
            f"{te_mean:.6f}", f"{te_std:.6f}",
            warn,
        ])

    print(tabulate(
        rows,
        headers=["Feature", "Train Mean", "Train Std",
                 "Test Mean", "Test Std", "Warn"],
        tablefmt="pretty",
        stralign="right",
    ))
    if warnings:
        print(f"  {Fore.YELLOW}[WARNING] {warnings} feature(s) have "
              f"unusual mean/std in test set.{Style.RESET_ALL}")
    else:
        print(f"  {Fore.GREEN}All features scaled correctly.{Style.RESET_ALL}")


verify_scaling(X_train_scaled, X_test_scaled, FEATURES)
print()


# ================================================================
# STEP 5: Test Label Utilities
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 5] Label Utilities Test{Style.RESET_ALL}")
print("-" * 65)

from utils.label_utils import decode_prediction, encode_label, decode_batch

# Test decode_prediction
for enc in [0, 10, 20]:
    name = decode_prediction(enc, le_new)
    print(f"  decode_prediction({enc}) --> {name}")

# Test encode_label
for crop in ["rice", "maize", "mango"]:
    code = encode_label(crop, le_new)
    print(f"  encode_label('{crop}') --> {code}")

# Test decode_batch
batch_in = [0, 5, 10, 15, 20]
batch_out = decode_batch(batch_in, le_new)
print(f"  decode_batch({batch_in}) --> {batch_out}")

print(f"  {Fore.GREEN}[DONE] Step 5 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 6: MinMaxScaler Alternative
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 6] MinMaxScaler Alternative{Style.RESET_ALL}")
print("-" * 65)

minmax_scaler = MinMaxScaler()
X_train_minmax = minmax_scaler.fit_transform(X_train)
X_test_minmax = minmax_scaler.transform(X_test)

with open("models/minmax_scaler.pkl", "wb") as f:
    pickle.dump(minmax_scaler, f)
print(f"  MinMaxScaler saved : models/minmax_scaler.pkl")

# Comparison table
comp_rows = []
for i, feat in enumerate(FEATURES):
    ss_min = X_train_scaled[:, i].min()
    ss_max = X_train_scaled[:, i].max()
    mm_min = X_train_minmax[:, i].min()
    mm_max = X_train_minmax[:, i].max()
    comp_rows.append([
        feat,
        f"[{ss_min:.2f}, {ss_max:.2f}]",
        f"[{mm_min:.2f}, {mm_max:.2f}]",
    ])

print(tabulate(
    comp_rows,
    headers=["Feature", "StandardScaler Range", "MinMaxScaler Range"],
    tablefmt="pretty",
    stralign="right",
))

save_state({
    "X_train_minmax": X_train_minmax,
    "X_test_minmax": X_test_minmax,
    "minmax_scaler": minmax_scaler,
})
print(f"  {Fore.GREEN}[DONE] Step 6 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 7: Test Preprocessor Utility
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 7] Preprocessor Utility Test{Style.RESET_ALL}")
print("-" * 65)

from utils.preprocessor import preprocess_input

test_inputs = [
    {"N": 90, "P": 42, "K": 43, "temperature": 20.88,
     "humidity": 82.00, "ph": 6.50, "rainfall": 202.94},
    {"N": 20, "P": 60, "K": 20, "temperature": 25.0,
     "humidity": 65.0, "ph": 7.0, "rainfall": 100.0},
    {"N": 50, "P": 50, "K": 50, "temperature": 30.0,
     "humidity": 50.0, "ph": 5.5, "rainfall": 80.0},
]

for i, raw in enumerate(test_inputs, 1):
    scaled = preprocess_input(raw, scaler, FEATURES)
    vals = ", ".join(f"{v:.3f}" for v in scaled[0])
    print(f"  Input {i}: {raw}")
    print(f"  Output : [{vals}]")
    print()

print(f"  {Fore.GREEN}[DONE] Step 7 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 8: Data Leakage Audit
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 8] Data Leakage Audit{Style.RESET_ALL}")
print("-" * 65)


def check_data_leakage(X_train, X_test, scaler):
    """Check for common data leakage issues."""
    checks = []

    # 1. No X_test rows in X_train (by index)
    overlap = set(X_train.index).intersection(set(X_test.index))
    if len(overlap) == 0:
        checks.append(("No index overlap", True, ""))
    else:
        checks.append(("No index overlap", False,
                        f"{len(overlap)} overlapping indices"))

    # 2. Scaler fitted on train shape
    n_train_features = X_train.shape[1]
    scaler_features = scaler.n_features_in_
    if scaler_features == n_train_features:
        checks.append(("Scaler fitted on correct shape", True,
                        f"n_features={scaler_features}"))
    else:
        checks.append(("Scaler fitted on correct shape", False,
                        f"Expected {n_train_features}, got {scaler_features}"))

    # 3. Zero row overlap (content check)
    train_set = set(map(tuple, X_train.values))
    test_set  = set(map(tuple, X_test.values))
    content_overlap = len(train_set.intersection(test_set))
    if content_overlap == 0:
        checks.append(("No content overlap", True, ""))
    else:
        checks.append(("No content overlap", False,
                        f"{content_overlap} shared row(s)"))

    all_pass = all(p for _, p, _ in checks)

    for name, passed, detail in checks:
        tag = (f"{Fore.GREEN}[PASS]{Style.RESET_ALL}" if passed
               else f"{Fore.RED}[FAIL]{Style.RESET_ALL}")
        line = f"  {tag}  {name}"
        if detail:
            line += f"  ({detail})"
        print(line)

    if all_pass:
        print(f"\n  {Fore.GREEN}{Style.BRIGHT}LEAKAGE FREE{Style.RESET_ALL}")
    else:
        print(f"\n  {Fore.RED}{Style.BRIGHT}LEAKAGE DETECTED{Style.RESET_ALL}")

    return all_pass


check_data_leakage(X_train, X_test, scaler)
print()


# ================================================================
# STEP 9: Preprocessing Report
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 9] Preprocessing Report{Style.RESET_ALL}")
print("-" * 65)

report_rows = []
for i, feat in enumerate(FEATURES):
    orig_mean = df[feat].mean()
    orig_std  = df[feat].std()
    cap_mean  = df_processed[feat].mean()
    cap_std   = df_processed[feat].std()
    ss_mean   = X_train_scaled[:, i].mean()
    ss_std    = X_train_scaled[:, i].std()
    mm_min    = X_train_minmax[:, i].min()
    mm_max    = X_train_minmax[:, i].max()

    report_rows.append({
        "Feature": feat,
        "Orig_Mean": round(orig_mean, 2),
        "Orig_Std": round(orig_std, 2),
        "Capped_Mean": round(cap_mean, 2),
        "Capped_Std": round(cap_std, 2),
        "SS_Mean": round(ss_mean, 6),
        "SS_Std": round(ss_std, 6),
        "MM_Min": round(mm_min, 4),
        "MM_Max": round(mm_max, 4),
    })

report_df = pd.DataFrame(report_rows)

print(tabulate(
    report_df.values.tolist(),
    headers=report_df.columns.tolist(),
    tablefmt="grid",
    stralign="right",
))

os.makedirs("reports", exist_ok=True)
report_df.to_csv("reports/preprocessing_report.csv", index=False)
print(f"\n  Saved: reports/preprocessing_report.csv")
print(f"  {Fore.GREEN}[DONE] Step 9 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 10: Save Deployment Artifacts
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 10] Save Deployment Artifacts{Style.RESET_ALL}")
print("-" * 65)

# Update label_mapping to use the new encoder
label_mapping_new = {
    int(code): name
    for code, name in zip(le_new.transform(le_new.classes_), le_new.classes_)
}

artifacts = {
    "models/scaler.pkl":           scaler,
    "models/minmax_scaler.pkl":    minmax_scaler,
    "models/le.pkl":               le_new,
    "models/label_mapping.pkl":    label_mapping_new,
    "models/feature_columns.pkl":  FEATURES,
}

art_table = []
for path, obj in artifacts.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    size_kb = os.path.getsize(path) / 1024
    art_table.append([os.path.basename(path), path, f"{size_kb:.1f}"])

print(tabulate(
    art_table,
    headers=["Artifact", "Saved Path", "File Size (KB)"],
    tablefmt="pretty",
    stralign="right",
))

save_state({"label_mapping": label_mapping_new})
print(f"  {Fore.GREEN}[DONE] Step 10 complete.{Style.RESET_ALL}\n")


# ================================================================
# STEP 11: Test CropPreprocessor Class
# ================================================================
print("-" * 65)
print(f"  {Fore.CYAN}[Step 11] CropPreprocessor Class Test{Style.RESET_ALL}")
print("-" * 65)

from utils.preprocessor_class import CropPreprocessor

# Create and fit
cp = CropPreprocessor()
print(f"  Created: {cp}")

X_train_cp = cp.fit_transform(X_train, df_processed.loc[X_train.index, "label"])
print(f"  After fit: {cp}")
print(f"  fit_transform output shape: {X_train_cp.shape}")

# Transform test set
X_test_cp = cp.transform(X_test)
print(f"  transform(X_test) shape  : {X_test_cp.shape}")

# Inverse transform labels
sample_encoded = [0, 5, 10, 15, 21]
decoded = cp.inverse_transform_label(sample_encoded)
print(f"  inverse_transform_label({sample_encoded})")
print(f"    --> {decoded.tolist()}")

# Single input
test_raw = {"N": 90, "P": 42, "K": 43, "temperature": 20.88,
            "humidity": 82.0, "ph": 6.5, "rainfall": 202.94}
single_out = cp.preprocess_single_input(test_raw)
vals = ", ".join(f"{v:.3f}" for v in single_out[0])
print(f"  preprocess_single_input:")
print(f"    Input : {test_raw}")
print(f"    Output: [{vals}]")

# Save and reload
cp.save("models/crop_preprocessor.pkl")
cp_loaded = CropPreprocessor.load("models/crop_preprocessor.pkl")
print(f"  Loaded: {cp_loaded}")

# Verify round-trip
rt = cp_loaded.preprocess_single_input(test_raw)
assert np.allclose(single_out, rt), "Round-trip mismatch!"
print(f"  {Fore.GREEN}Round-trip verification passed.{Style.RESET_ALL}")

print(f"\n  {Fore.GREEN}[DONE] Step 11 complete.{Style.RESET_ALL}")


# ================================================================
# FINAL
# ================================================================
print()
print("=" * 65)
print(f"  {Fore.GREEN}{Style.BRIGHT}Part 4 Complete.{Style.RESET_ALL}"
      f"  Run: {Fore.CYAN}python part5_features.py{Style.RESET_ALL}")
print("=" * 65)
print()
