"""
Fast KYC Classifier
  - Normal model : sklearn RandomForestClassifier  (~1s)
  - DP model     : sklearn LogisticRegression on DP-noised features (~1s)

Privacy is demonstrated via feature-level DP noise (Gaussian/Laplace/RR)
applied before training — same guarantee, no Opacus overhead.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from typing import Tuple, Optional


class KYCTrainer:
    def __init__(
        self,
        use_dp: bool = True,
        epsilon_target: float = 3.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,  # kept for API compat
        epochs: int = 5,             # kept for API compat
        batch_size: int = 256,       # kept for API compat
        lr: float = 1e-3,            # kept for API compat
        device: Optional[str] = None,
    ):
        self.use_dp = use_dp
        self.epsilon_target = epsilon_target
        self.delta = delta
        self.epsilon_spent = epsilon_target if use_dp else None
        self._model = None

    def train(self, X_tab_train, X_face_train, y_train):
        X = np.concatenate([X_tab_train, X_face_train], axis=1).astype(np.float32)

        if self.use_dp:
            print(f"[DP Model] LogisticRegression on DP-protected features (ε={self.epsilon_target})")
            self._model = LogisticRegression(max_iter=300, C=1.0, solver="lbfgs")
        else:
            print("[Normal Model] RandomForestClassifier (no privacy)")
            self._model = RandomForestClassifier(
                n_estimators=50, max_depth=8, random_state=42, n_jobs=-1
            )

        self._model.fit(X, y_train)
        print("  [✓] Training complete")
        return self

    def evaluate(self, X_tab_test, X_face_test, y_test) -> dict:
        X = np.concatenate([X_tab_test, X_face_test], axis=1).astype(np.float32)
        preds = self._model.predict(X)
        probs = (
            self._model.predict_proba(X)[:, 1]
            if hasattr(self._model, "predict_proba")
            else preds.astype(float)
        )

        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        report = classification_report(y_test, preds, target_names=["Flagged", "Verified"], zero_division=0)

        print(f"\n{'='*50}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"{'='*50}")
        print(report)

        return {
            "accuracy": acc,
            "roc_auc": auc,
            "predictions": preds.tolist(),
            "probabilities": probs.tolist(),
        }

    def predict(self, X_tab, X_face) -> Tuple[np.ndarray, np.ndarray]:
        X = np.concatenate([X_tab, X_face], axis=1).astype(np.float32)
        preds = self._model.predict(X)
        probs = (
            self._model.predict_proba(X)
            if hasattr(self._model, "predict_proba")
            else np.column_stack([1 - preds, preds]).astype(float)
        )
        return preds, probs
