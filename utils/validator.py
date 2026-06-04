"""
Data validation utilities for the Crop Recommendation project.
Runs structural and quality checks against a DataFrame and config.
"""

import pandas as pd

try:
    from colorama import Fore, Style
except ImportError:
    # Fallback if colorama isn't installed yet
    class _Stub:
        GREEN = RED = CYAN = YELLOW = RESET_ALL = ""
    Fore = Style = _Stub()


def validate_dataframe(df: pd.DataFrame, config: dict) -> bool:
    """
    Run five data-quality checks and print a colored PASS/FAIL for each.
    Returns True if all checks pass, False otherwise.
    """
    print("=" * 60)
    print(f"  {Fore.CYAN}DATA VALIDATION{Style.RESET_ALL}")
    print("=" * 60)

    checks = []

    # 1. All expected feature columns present
    missing = [c for c in config["FEATURE_COLUMNS"] if c not in df.columns]
    if not missing:
        checks.append(("Feature columns present", True, ""))
    else:
        checks.append(("Feature columns present", False,
                        f"Missing: {missing}"))

    # 2. No null values
    total_nulls = int(df.isnull().sum().sum())
    if total_nulls == 0:
        checks.append(("No null values", True, ""))
    else:
        checks.append(("No null values", False,
                        f"{total_nulls} null(s) found"))

    # 3. Label column exists
    if config["TARGET_COLUMN"] in df.columns:
        checks.append(("Label column exists", True, ""))
    else:
        checks.append(("Label column exists", False,
                        f"'{config['TARGET_COLUMN']}' not in columns"))

    # 4. Feature columns are numeric
    non_numeric = [
        c for c in config["FEATURE_COLUMNS"]
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if not non_numeric:
        checks.append(("All features are numeric", True, ""))
    else:
        checks.append(("All features are numeric", False,
                        f"Non-numeric: {non_numeric}"))

    # 5. No negative values in N, P, K, rainfall
    neg_cols = [
        c for c in ["N", "P", "K", "rainfall"]
        if c in df.columns and (df[c] < 0).any()
    ]
    if not neg_cols:
        checks.append(("No negatives (N/P/K/rainfall)", True, ""))
    else:
        checks.append(("No negatives (N/P/K/rainfall)", False,
                        f"Negatives in: {neg_cols}"))

    # Print results
    all_passed = True
    for name, passed, reason in checks:
        if passed:
            tag = f"{Fore.GREEN}[PASS]{Style.RESET_ALL}"
        else:
            tag = f"{Fore.RED}[FAIL]{Style.RESET_ALL}"
            all_passed = False
        line = f"  {tag}  {name}"
        if reason:
            line += f"  -- {reason}"
        print(line)

    n_passed = sum(1 for _, p, _ in checks if p)
    color = Fore.GREEN if all_passed else Fore.RED
    print(f"\n  {color}Result: {n_passed}/{len(checks)} checks passed.{Style.RESET_ALL}")
    print("=" * 60)
    return all_passed
