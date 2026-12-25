"""Reproducible, leakage-free data preparation for UNSW-NB15.

Binary target: ``label`` (0 = normal, 1 = attack).
The split is stratified 60/20/20 (train/validation/test). The StandardScaler is
fitted only on normal training samples and then applied to all splits.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "label"
EXCLUDED_COLUMNS = ("id", "attack_cat", TARGET_COLUMN)


def prepare_data(csv_path, random_state=42):
    """Load UNSW-NB15 and return scaled, stratified splits.

    Parameters
    ----------
    csv_path : str or path-like
        Path to the UNSW-NB15 CSV file. The file must exist; no fallback
        data is generated.
    random_state : int, default 42
        Seed for the stratified splits, making the output reproducible.

    Returns
    -------
    dict
        ``X_train``, ``y_train``: scaled training features and labels.
        ``X_self_train``: scaled normal-only training samples (for one-class fitting).
        ``X_val``, ``y_val``: scaled validation features and labels.
        ``X_test``, ``y_test``: scaled test features and labels.
        ``feature_names``: list of selected feature column names.
        ``scaler``: StandardScaler fitted on normal training samples only.

    Raises
    ------
    FileNotFoundError
        If ``csv_path`` does not exist.
    ValueError
        If the target is missing, non-numeric, non-binary, or contains missing
        values; if no numeric features remain; if feature values are non-finite;
        or if the training set has no normal samples.
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"CSV is missing target column '{TARGET_COLUMN}'")

    y_raw = df[TARGET_COLUMN]
    if not pd.api.types.is_numeric_dtype(y_raw):
        raise ValueError(f"'{TARGET_COLUMN}' must be numeric binary labels (0 or 1)")
    if y_raw.isna().any():
        raise ValueError(f"'{TARGET_COLUMN}' contains missing values")
    if not y_raw.isin([0, 1]).all():
        raise ValueError(f"'{TARGET_COLUMN}' must contain only binary labels 0 and 1")
    y = y_raw.to_numpy().astype(int)

    numeric = df.select_dtypes(include="number")
    feature_names = [c for c in numeric.columns if c not in EXCLUDED_COLUMNS]
    if not feature_names:
        raise ValueError("No numeric feature columns remain after exclusions")

    X = numeric[feature_names].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains non-finite values (NaN or inf)")

    # 60/20/20 stratified split: first carve out 40%, then split it 50/50.
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=random_state
    )

    normal_train_mask = y_train == 0
    if not normal_train_mask.any():
        raise ValueError("Training split contains no normal samples")

    scaler = StandardScaler()
    scaler.fit(X_train[normal_train_mask])

    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    X_self_train = X_train[y_train == 0]

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_self_train": X_self_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
    }
