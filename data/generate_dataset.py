"""
Enhanced KYC Dataset Generator
Real-life features modeled after HyperVerge / Onfido / Jumio KYC workflows.

Features added:
  - loan_default_history    : past loan defaults (binary)
  - sanctions_check         : OFAC/UN sanctions list hit (binary)
  - doc_authenticity_score  : ID document verification score (0-1)
  - biometric_liveness_score: liveness detection score (0-1)
  - device_risk_score       : device fingerprint risk (0-1)
  - network_anomaly_score   : IP/VPN/proxy risk (0-1)
  - transaction_velocity    : transactions per day (rate)
  - aml_risk_score          : Anti-Money Laundering composite score (0-1)
"""

import numpy as np
import pandas as pd
from faker import Faker
import os
import json

fake = Faker()
np.random.seed(42)

FACE_EMBEDDING_DIM = 128


def generate_face_embedding(identity_id: int, noise_level: float = 0.05) -> np.ndarray:
    np.random.seed(identity_id)
    base = np.random.randn(FACE_EMBEDDING_DIM)
    base = base / np.linalg.norm(base)
    noise = np.random.randn(FACE_EMBEDDING_DIM) * noise_level
    emb = base + noise
    return emb / np.linalg.norm(emb)


def generate_kyc_dataset(n_users: int = 300) -> pd.DataFrame:
    records = []

    for i in range(n_users):
        # ── Core demographics ──────────────────────────────────────
        age = np.random.randint(18, 75)
        income = np.random.lognormal(mean=11.0, sigma=0.8)
        credit_score = float(np.clip(np.random.normal(650, 100), 300, 900))
        num_accounts = np.random.randint(1, 10)
        transaction_count = np.random.randint(5, 500)
        is_pep = int(np.random.choice([0, 1], p=[0.95, 0.05]))
        country_risk = int(np.random.choice([0, 1, 2], p=[0.70, 0.20, 0.10]))

        # ── NEW: Financial risk signals ────────────────────────────
        loan_default_history = int(np.random.choice([0, 1], p=[0.88, 0.12]))
        sanctions_check = int(np.random.choice([0, 1], p=[0.98, 0.02]))

        # ── NEW: Document & biometric verification ─────────────────
        # High score = authentic; fraudsters have lower scores
        is_fraudster = (credit_score < 450 or is_pep or country_risk == 2 or loan_default_history)
        doc_authenticity_score = float(np.clip(
            np.random.beta(9, 1) if not is_fraudster else np.random.beta(3, 3), 0, 1
        ))
        biometric_liveness_score = float(np.clip(
            np.random.beta(10, 1) if not is_fraudster else np.random.beta(4, 4), 0, 1
        ))

        # ── NEW: Device & network risk ─────────────────────────────
        device_risk_score = float(np.clip(
            np.random.beta(1, 8) if not is_fraudster else np.random.beta(3, 3), 0, 1
        ))  # Low = safe device
        network_anomaly_score = float(np.clip(
            np.random.beta(1, 9) if not is_fraudster else np.random.beta(4, 3), 0, 1
        ))  # Low = normal network

        # ── NEW: Transaction behavior ──────────────────────────────
        transaction_velocity = float(np.clip(
            np.random.exponential(2.0) if not is_fraudster else np.random.exponential(8.0), 0, 50
        ))  # Transactions per day

        # ── NEW: AML composite risk score ─────────────────────────
        aml_risk_score = float(np.clip(
            0.15 * (country_risk / 2)
            + 0.20 * is_pep
            + 0.15 * loan_default_history
            + 0.10 * sanctions_check
            + 0.15 * device_risk_score
            + 0.10 * network_anomaly_score
            + 0.15 * min(transaction_velocity / 20, 1.0)
            + np.random.normal(0, 0.05),
            0, 1
        ))

        # ── Fraud label (enhanced) ─────────────────────────────────
        fraud_score = (
            (credit_score < 500) * 0.20
            + is_pep * 0.15
            + (country_risk == 2) * 0.10
            + (income < 20000) * 0.05
            + loan_default_history * 0.15
            + sanctions_check * 0.20
            + (doc_authenticity_score < 0.5) * 0.10
            + (biometric_liveness_score < 0.5) * 0.05
            + aml_risk_score * 0.10
            + np.random.normal(0, 0.05)
        )
        verified = int(np.random.rand() > np.clip(fraud_score, 0, 1))

        face_embedding = generate_face_embedding(i)

        record = {
            "user_id": f"USR{i:05d}",
            "name": fake.name(),
            # Core
            "age": age,
            "income": round(income, 2),
            "credit_score": round(credit_score, 1),
            "num_accounts": num_accounts,
            "transaction_count": transaction_count,
            "is_pep": is_pep,
            "country_risk": country_risk,
            # Financial risk
            "loan_default_history": loan_default_history,
            "sanctions_check": sanctions_check,
            # Document & biometric
            "doc_authenticity_score": round(doc_authenticity_score, 4),
            "biometric_liveness_score": round(biometric_liveness_score, 4),
            # Device & network
            "device_risk_score": round(device_risk_score, 4),
            "network_anomaly_score": round(network_anomaly_score, 4),
            # Behavioral
            "transaction_velocity": round(transaction_velocity, 4),
            # AML
            "aml_risk_score": round(aml_risk_score, 4),
            # Label
            "verified": verified,
        }

        for j, val in enumerate(face_embedding):
            record[f"face_{j}"] = round(val, 6)

        records.append(record)

    return pd.DataFrame(records)


def save_dataset(df: pd.DataFrame, output_dir: str = "data"):
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "kyc_dataset.csv"), index=False)

    meta = {
        "n_users": len(df),
        "face_embedding_dim": FACE_EMBEDDING_DIM,
        "tabular_features": [
            "age", "income", "credit_score", "num_accounts", "transaction_count",
            "is_pep", "country_risk", "loan_default_history", "sanctions_check",
            "doc_authenticity_score", "biometric_liveness_score",
            "device_risk_score", "network_anomaly_score",
            "transaction_velocity", "aml_risk_score"
        ],
        "label": "verified",
        "verified_count": int(df["verified"].sum()),
        "flagged_count": int((df["verified"] == 0).sum()),
        "dp_mechanisms": [
            "Gaussian (face embeddings)",
            "Gaussian (continuous tabular)",
            "Laplace (income, transaction_velocity)",
            "Randomized Response (is_pep, loan_default, sanctions)",
            "Exponential Mechanism (country_risk)",
            "Sparse Vector Technique (AML threshold)",
            "RAPPOR (frequency estimation)",
            "Moments Accountant (budget tracking)",
            "Renyi DP (composition)"
        ]
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[+] Dataset: {len(df)} users | Verified: {meta['verified_count']} | Flagged: {meta['flagged_count']}")
    print(f"    Features: {len(meta['tabular_features'])} tabular + {FACE_EMBEDDING_DIM}-dim face")
    return meta


if __name__ == "__main__":
    df = generate_kyc_dataset(n_users=500)
    save_dataset(df, output_dir="data")
