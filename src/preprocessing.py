"""
Data Preprocessing for Enhanced KYC Pipeline (15 tabular features + 128-dim face)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FACE_EMBEDDING_DIM = 128

TABULAR_FEATURES = [
    "age", "income", "credit_score", "num_accounts", "transaction_count",
    "is_pep", "country_risk",
    "loan_default_history", "sanctions_check",
    "doc_authenticity_score", "biometric_liveness_score",
    "device_risk_score", "network_anomaly_score",
    "transaction_velocity", "aml_risk_score",
]

FACE_COLS = [f"face_{i}" for i in range(FACE_EMBEDDING_DIM)]

FEATURE_TYPES = {
    "continuous_gaussian": ["age", "credit_score", "num_accounts", "transaction_count",
                            "doc_authenticity_score", "biometric_liveness_score",
                            "device_risk_score", "network_anomaly_score", "aml_risk_score"],
    "continuous_laplace":  ["income", "transaction_velocity"],
    "binary_rr":           ["is_pep", "loan_default_history", "sanctions_check"],
    "categorical_exp":     ["country_risk"],
}


def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Add missing new columns with defaults for backward compat
    defaults = {
        "loan_default_history": 0, "sanctions_check": 0,
        "doc_authenticity_score": 0.9, "biometric_liveness_score": 0.9,
        "device_risk_score": 0.1, "network_anomaly_score": 0.1,
        "transaction_velocity": 2.0, "aml_risk_score": 0.1,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    print(f"[+] Loaded: {len(df)} records | {len(TABULAR_FEATURES)} tabular features + {FACE_EMBEDDING_DIM}-dim face")
    return df


def extract_features(df: pd.DataFrame):
    X_tab  = df[TABULAR_FEATURES].values.astype(np.float32)
    X_face = df[FACE_COLS].values.astype(np.float32)
    y      = df["verified"].values.astype(np.int64)
    return X_tab, X_face, y


def preprocess(csv_path: str, test_size: float = 0.2, random_state: int = 42):
    df = load_dataset(csv_path)
    X_tab, X_face, y = extract_features(df)

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size,
                                           random_state=random_state, stratify=y)

    X_tab_train, X_tab_test   = X_tab[train_idx],  X_tab[test_idx]
    X_face_train, X_face_test = X_face[train_idx], X_face[test_idx]
    y_train, y_test           = y[train_idx],      y[test_idx]

    scaler = StandardScaler()
    X_tab_train = scaler.fit_transform(X_tab_train)
    X_tab_test  = scaler.transform(X_tab_test)

    print(f"    Train: {len(train_idx)} | Test: {len(test_idx)}")
    return {
        "X_tab_train": X_tab_train, "X_tab_test": X_tab_test,
        "X_face_train": X_face_train, "X_face_test": X_face_test,
        "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "df": df,
        "train_idx": train_idx, "test_idx": test_idx,
    }
