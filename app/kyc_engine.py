"""
Enhanced KYC Engine — all 8 DP mechanisms, 15 features, AML scoring.
"""

import os, sys, threading
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate_dataset import generate_kyc_dataset, save_dataset
from src.preprocessing import preprocess, TABULAR_FEATURES
from src.dp_mechanisms import (
    DPFaceProtector, DPTabularProtector, DPAMLProtector,
    RAPPOR, MomentsAccountant, RenyiDP, SparseVectorTechnique,
    GaussianMechanism, LaplaceMechanism, RandomizedResponse, ExponentialMechanism
)
from src.dp_sgd_model import KYCTrainer
from src.attack_simulation import run_attack_simulation

DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "kyc_dataset.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EPSILON = 1.0
DELTA   = 1e-5


class KYCEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._ready = False
        return cls._instance

    def initialise(self, progress_cb=None):
        def _log(msg):
            if progress_cb: progress_cb(msg)
            print(msg)

        _log("step:Generating enhanced dataset (15 features)...")
        if not os.path.exists(DATA_PATH):
            df = generate_kyc_dataset(n_users=400)
            save_dataset(df, output_dir=os.path.dirname(DATA_PATH))

        _log("step:Preprocessing data...")
        data = preprocess(DATA_PATH)
        self._data = data

        _log("step:Initialising all 8 DP mechanisms...")
        # 1. Gaussian — face embeddings
        self.face_protector = DPFaceProtector(epsilon=EPSILON, delta=DELTA)
        # 2-5. Gaussian + Laplace + RR + Exponential — tabular
        self.tab_protector  = DPTabularProtector(epsilon=EPSILON, delta=DELTA)
        # 6. Sparse Vector Technique — AML
        self.aml_protector  = DPAMLProtector(epsilon=EPSILON, threshold=0.6)
        # 7. RAPPOR — frequency estimation
        self.rappor = RAPPOR(epsilon=EPSILON, k=16)
        # 8. Moments Accountant — budget tracking
        self.accountant = MomentsAccountant()
        n_train = len(data["y_train"])
        batch_size = 64
        self.accountant.accumulate(
            sigma=1.1, q=batch_size / n_train, steps=100
        )
        self._rdp_epsilon = self.accountant.get_epsilon(DELTA)

        _log("step:Applying DP protection to features...")
        Xft = data["X_face_train"];  Xfe = data["X_face_test"]
        Xtt = data["X_tab_train"];   Xte = data["X_tab_test"]

        self._Xft_dp = self.face_protector.protect(Xft)
        self._Xfe_dp = self.face_protector.protect(Xfe)
        self._Xtt_dp = self.tab_protector.protect(Xtt)
        self._Xte_dp = self.tab_protector.protect(Xte)

        # AML flags on test set
        aml_idx = TABULAR_FEATURES.index("aml_risk_score")
        self._aml_flags_plain = self.aml_protector.flag_suspicious(Xte[:, aml_idx])
        self._aml_flags_dp    = self.aml_protector.flag_suspicious(self._Xte_dp[:, aml_idx])

        _log("step:Training Normal KYC model...")
        self.normal_trainer = KYCTrainer(use_dp=False)
        self.normal_trainer.train(Xtt, Xft, data["y_train"])
        self.normal_results = self.normal_trainer.evaluate(Xte, Xfe, data["y_test"])

        _log("step:Training DP KYC model...")
        self.dp_trainer = KYCTrainer(use_dp=True, epsilon_target=3.0, delta=DELTA)
        self.dp_trainer.train(self._Xtt_dp, self._Xft_dp, data["y_train"])
        self.dp_results = self.dp_trainer.evaluate(self._Xte_dp, self._Xfe_dp, data["y_test"])

        _log("step:Running attack simulation...")
        self.attack_results = run_attack_simulation(
            original_embeddings=Xfe,
            dp_embeddings=self._Xfe_dp,
            plain_embeddings=Xfe,
            n_samples=40,
            output_dir=OUTPUT_DIR,
        )

        self._ready = True
        _log("step:Done")

    @property
    def ready(self):
        return self._ready

    def verify_user(self, user_dict: dict, use_dp: bool = True) -> dict:
        scaler = self._data["scaler"]

        # Build 15-feature vector
        tab = np.array([[
            float(user_dict.get("age", 30)),
            float(user_dict.get("income", 500000)),
            float(user_dict.get("credit_score", 700)),
            float(user_dict.get("num_accounts", 2)),
            float(user_dict.get("transaction_count", 50)),
            float(user_dict.get("is_pep", 0)),
            float(user_dict.get("country_risk", 0)),
            float(user_dict.get("loan_default_history", 0)),
            float(user_dict.get("sanctions_check", 0)),
            float(user_dict.get("doc_authenticity_score", 0.95)),
            float(user_dict.get("biometric_liveness_score", 0.95)),
            float(user_dict.get("device_risk_score", 0.05)),
            float(user_dict.get("network_anomaly_score", 0.05)),
            float(user_dict.get("transaction_velocity", 2.0)),
            float(user_dict.get("aml_risk_score", 0.1)),
        ]], dtype=np.float32)

        tab_scaled = scaler.transform(tab)

        # Use real face embedding if provided (from photo upload), else simulate
        real_embedding = user_dict.get("_real_face_embedding")
        if real_embedding is not None:
            face = np.array(real_embedding, dtype=np.float32).reshape(1, -1)
            # Ensure 128-dim
            if face.shape[1] != 128:
                face = face[:, :128] if face.shape[1] > 128 else np.pad(face, ((0,0),(0,128-face.shape[1])))
            norm = np.linalg.norm(face, axis=1, keepdims=True)
            face = face / np.maximum(norm, 1e-8)
        else:
            # Simulate face embedding (fallback when no photo uploaded)
            seed = int(user_dict.get("age", 30)) * 7 + int(user_dict.get("income", 500000)) % 997
            np.random.seed(seed)
            face = np.random.randn(1, 128).astype(np.float32)
            face = face / np.linalg.norm(face, axis=1, keepdims=True)

        original_face = face.copy()

        # RAPPOR encoding of credit score bucket
        credit = float(user_dict.get("credit_score", 700))
        credit_bucket = min(int((credit - 300) / 75), 7)  # 8 buckets
        rappor_bits = self.rappor.privatize(credit_bucket, domain_size=8).tolist()

        # AML check via SVT
        aml_score = float(user_dict.get("aml_risk_score", 0.1))
        svt = SparseVectorTechnique(epsilon=EPSILON, threshold=0.6)
        aml_flagged = bool(svt.evaluate([aml_score])[0])

        # RDP accounting
        rdp = RenyiDP.from_gaussian(sigma=self.face_protector.mechanism.sigma, alpha=10)
        rdp_eps_dp = float(rdp.to_dp(DELTA))

        if use_dp:
            tab_scaled = self.tab_protector.protect(tab_scaled)
            face = self.face_protector.protect(face)
            trainer = self.dp_trainer
        else:
            trainer = self.normal_trainer

        preds, probs = trainer.predict(tab_scaled, face)
        verified   = bool(preds[0] == 1)
        confidence = float(probs[0][1])

        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        cos = float(cos_sim(original_face, face)[0][0]) if use_dp else 1.0

        # Risk breakdown
        risk_factors = []
        if float(user_dict.get("credit_score", 700)) < 500:
            risk_factors.append({"factor": "Low Credit Score", "severity": "HIGH"})
        if float(user_dict.get("is_pep", 0)) == 1:
            risk_factors.append({"factor": "Politically Exposed Person", "severity": "HIGH"})
        if float(user_dict.get("country_risk", 0)) == 2:
            risk_factors.append({"factor": "High-Risk Country", "severity": "HIGH"})
        if float(user_dict.get("loan_default_history", 0)) == 1:
            risk_factors.append({"factor": "Loan Default History", "severity": "MEDIUM"})
        if float(user_dict.get("sanctions_check", 0)) == 1:
            risk_factors.append({"factor": "Sanctions List Match", "severity": "CRITICAL"})
        if float(user_dict.get("doc_authenticity_score", 0.95)) < 0.6:
            risk_factors.append({"factor": "Document Authenticity Low", "severity": "HIGH"})
        if float(user_dict.get("biometric_liveness_score", 0.95)) < 0.6:
            risk_factors.append({"factor": "Liveness Check Failed", "severity": "HIGH"})
        if float(user_dict.get("device_risk_score", 0.05)) > 0.7:
            risk_factors.append({"factor": "High-Risk Device", "severity": "MEDIUM"})
        if float(user_dict.get("network_anomaly_score", 0.05)) > 0.7:
            risk_factors.append({"factor": "VPN/Proxy Detected", "severity": "MEDIUM"})
        if aml_flagged:
            risk_factors.append({"factor": "AML Alert (SVT)", "severity": "HIGH"})

        return {
            "verified": verified,
            "confidence": round(confidence * 100, 2),
            "dp_protected": use_dp,
            "privacy_epsilon": float(EPSILON) if use_dp else None,
            "rdp_epsilon": round(rdp_eps_dp, 4) if use_dp else None,
            "original_embedding_preview": [float(x) for x in original_face[0][:8]],
            "protected_embedding_preview": [float(x) for x in face[0][:8]],
            "reconstruction_cosine_sim": round(cos, 4),
            "attacker_can_reconstruct": bool(cos > 0.9),
            "aml_flagged": aml_flagged,
            "rappor_bits": rappor_bits,
            "risk_factors": risk_factors,
            "risk_level": "CRITICAL" if any(r["severity"] == "CRITICAL" for r in risk_factors)
                          else "HIGH" if any(r["severity"] == "HIGH" for r in risk_factors)
                          else "MEDIUM" if risk_factors else "LOW",
        }

    def get_metrics(self) -> dict:
        if not self._ready:
            return {}
        f = float
        return {
            "normal": {
                "accuracy": f(self.normal_results["accuracy"]),
                "roc_auc":  f(self.normal_results["roc_auc"]),
            },
            "dp": {
                "accuracy": f(self.dp_results["accuracy"]),
                "roc_auc":  f(self.dp_results["roc_auc"]),
            },
            "attack": {
                "plain_cosine_sim": f(self.attack_results["plain"]["mean_cosine_sim"]),
                "dp_cosine_sim":    f(self.attack_results["dp"]["mean_cosine_sim"]),
                "plain_mse":        f(self.attack_results["plain"]["mean_mse"]),
                "dp_mse":           f(self.attack_results["dp"]["mean_mse"]),
            },
            "privacy_budget": {
                "feature_epsilon":  f(EPSILON),
                "feature_delta":    f(DELTA),
                "model_epsilon":    f(self.dp_trainer.epsilon_spent or 3.0),
                "rdp_epsilon":      round(f(self._rdp_epsilon), 4),
                "mechanisms_used":  [
                    "Gaussian (face)", "Gaussian (tabular)", "Laplace (income/velocity)",
                    "Randomized Response (binary)", "Exponential (country_risk)",
                    "Sparse Vector Technique (AML)", "RAPPOR (frequency)",
                    "Moments Accountant", "Renyi DP"
                ],
            },
            "dataset": {
                "train_size":    int(len(self._data["y_train"])),
                "test_size":     int(len(self._data["y_test"])),
                "n_features":    len(TABULAR_FEATURES),
                "face_dim":      128,
                "aml_flagged_plain": int(self._aml_flags_plain.sum()),
                "aml_flagged_dp":    int(self._aml_flags_dp.sum()),
            },
        }


engine = KYCEngine()
