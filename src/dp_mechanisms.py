"""
Comprehensive Differential Privacy Mechanisms for KYC
Implements ALL major DP techniques used in production fintech:

1.  Gaussian Mechanism          — (ε,δ)-DP for high-dim data (face embeddings)
2.  Laplace Mechanism           — ε-DP for scalar continuous features
3.  Randomized Response         — Local DP for binary/categorical features
4.  Exponential Mechanism       — DP for categorical selection (country risk)
5.  Sparse Vector Technique     — DP for threshold queries (AML alerts)
6.  RAPPOR                      — Google's Local DP for frequency estimation
7.  Moments Accountant          — Tight privacy budget tracking (Rényi DP)
8.  Rényi Differential Privacy  — Stronger composition than basic DP
"""

import numpy as np
from typing import Union, List, Callable


# ══════════════════════════════════════════════════════════════════
# 1. GAUSSIAN MECHANISM  — (ε, δ)-DP
# ══════════════════════════════════════════════════════════════════

class GaussianMechanism:
    """
    Adds calibrated Gaussian noise to achieve (ε, δ)-DP.
    Best for high-dimensional continuous data (face embeddings, vectors).

    σ = sqrt(2 · ln(1.25/δ)) · Δf / ε
    """
    def __init__(self, epsilon: float, delta: float, sensitivity: float = 1.0):
        assert epsilon > 0 and delta > 0
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.sigma = np.sqrt(2 * np.log(1.25 / delta)) * sensitivity / epsilon

    def add_noise(self, data: np.ndarray) -> np.ndarray:
        return data + np.random.normal(0, self.sigma, size=data.shape)

    def __repr__(self):
        return f"GaussianMechanism(ε={self.epsilon}, δ={self.delta}, σ={self.sigma:.4f})"


# ══════════════════════════════════════════════════════════════════
# 2. LAPLACE MECHANISM  — ε-DP
# ══════════════════════════════════════════════════════════════════

class LaplaceMechanism:
    """
    Adds Laplace noise to achieve ε-DP.
    Best for scalar/low-dimensional continuous values (income, credit score).

    b = Δf / ε
    """
    def __init__(self, epsilon: float, sensitivity: float = 1.0):
        assert epsilon > 0
        self.epsilon = epsilon
        self.sensitivity = sensitivity
        self.scale = sensitivity / epsilon

    def add_noise(self, data: np.ndarray) -> np.ndarray:
        return data + np.random.laplace(0, self.scale, size=data.shape)

    def __repr__(self):
        return f"LaplaceMechanism(ε={self.epsilon}, b={self.scale:.4f})"


# ══════════════════════════════════════════════════════════════════
# 3. RANDOMIZED RESPONSE  — Local ε-DP
# ══════════════════════════════════════════════════════════════════

class RandomizedResponse:
    """
    Local DP for binary features (PEP flag, sanctions, loan default).
    Each value is flipped with probability p = 1 / (1 + e^ε).

    Used in: Google RAPPOR, Apple's iOS telemetry.
    """
    def __init__(self, epsilon: float):
        self.epsilon = epsilon
        self.flip_prob = 1.0 / (1.0 + np.exp(epsilon))

    def randomize(self, data: np.ndarray) -> np.ndarray:
        flip_mask = np.random.rand(*data.shape) < self.flip_prob
        return np.where(flip_mask, 1 - data, data)

    def __repr__(self):
        return f"RandomizedResponse(ε={self.epsilon}, flip_prob={self.flip_prob:.4f})"


# ══════════════════════════════════════════════════════════════════
# 4. EXPONENTIAL MECHANISM  — ε-DP for categorical outputs
# ══════════════════════════════════════════════════════════════════

class ExponentialMechanism:
    """
    Selects a categorical output with probability proportional to exp(ε·u(x,r)/2Δu).
    Used for: country risk classification, risk tier assignment.

    Real-world use: Selecting optimal loan product while preserving privacy.
    """
    def __init__(self, epsilon: float, sensitivity: float = 1.0):
        self.epsilon = epsilon
        self.sensitivity = sensitivity

    def select(self, utility_scores: np.ndarray) -> int:
        """
        Select index with probability ∝ exp(ε · u / 2Δu).
        utility_scores: array of utility values for each option.
        """
        scaled = (self.epsilon * utility_scores) / (2 * self.sensitivity)
        # Numerical stability
        scaled -= scaled.max()
        probs = np.exp(scaled)
        probs /= probs.sum()
        return int(np.random.choice(len(utility_scores), p=probs))

    def noisy_category(self, true_category: int, n_categories: int) -> int:
        """
        Apply exponential mechanism to a categorical value.
        Higher utility for true category, lower for others.
        """
        utilities = np.array([
            1.0 if i == true_category else max(0.0, 1.0 - abs(i - true_category) * 0.3)
            for i in range(n_categories)
        ])
        return self.select(utilities)

    def __repr__(self):
        return f"ExponentialMechanism(ε={self.epsilon})"


# ══════════════════════════════════════════════════════════════════
# 5. SPARSE VECTOR TECHNIQUE  — ε-DP for threshold queries
# ══════════════════════════════════════════════════════════════════

class SparseVectorTechnique:
    """
    Answers a stream of threshold queries with DP, releasing only
    queries that exceed a noisy threshold. Saves privacy budget.

    Real-world use: AML transaction monitoring — only flag transactions
    above a threshold without revealing exact amounts.

    Budget: ε total for k above-threshold answers.
    """
    def __init__(self, epsilon: float, threshold: float, sensitivity: float = 1.0):
        self.epsilon = epsilon
        self.threshold = threshold
        self.sensitivity = sensitivity
        # Split budget: ε/2 for threshold noise, ε/2 for query noise
        self.eps1 = epsilon / 2
        self.eps2 = epsilon / 2

    def evaluate(self, queries: np.ndarray) -> List[bool]:
        """
        Returns list of booleans: True if query exceeds noisy threshold.
        queries: array of query values (e.g., transaction amounts)
        """
        noisy_threshold = self.threshold + np.random.laplace(0, self.sensitivity / self.eps1)
        results = []
        for q in queries:
            noisy_q = q + np.random.laplace(0, 2 * self.sensitivity / self.eps2)
            results.append(bool(noisy_q >= noisy_threshold))
        return results

    def flag_transactions(self, amounts: np.ndarray) -> np.ndarray:
        """Flag transactions above threshold with DP noise."""
        flags = self.evaluate(amounts)
        return np.array(flags, dtype=int)

    def __repr__(self):
        return f"SparseVectorTechnique(ε={self.epsilon}, threshold={self.threshold})"


# ══════════════════════════════════════════════════════════════════
# 6. RAPPOR  — Google's Local DP for frequency estimation
# ══════════════════════════════════════════════════════════════════

class RAPPOR:
    """
    Randomized Aggregatable Privacy-Preserving Ordinal Response.
    Google's production Local DP system (used in Chrome).

    Two-stage process:
    1. Permanent randomized response (PRR) — one-time per user
    2. Instantaneous randomized response (IRR) — per report

    Real-world use: Estimating distribution of credit score ranges
    across a population without seeing individual scores.
    """
    def __init__(self, epsilon: float, k: int = 8):
        """
        epsilon: privacy budget
        k: number of bits in Bloom filter
        """
        self.epsilon = epsilon
        self.k = k
        # PRR probabilities
        self.f = 1.0 / (1.0 + np.exp(epsilon / 2))
        # IRR probabilities
        self.p = 0.5
        self.q = 1.0 - self.p

    def encode(self, value: int, domain_size: int) -> np.ndarray:
        """Encode a categorical value as a one-hot bit vector."""
        bits = np.zeros(min(domain_size, self.k), dtype=int)
        idx = value % self.k
        bits[idx] = 1
        return bits

    def prr(self, bits: np.ndarray) -> np.ndarray:
        """Permanent Randomized Response — applied once per user."""
        result = bits.copy()
        for i in range(len(bits)):
            r = np.random.rand()
            if r < self.f / 2:
                result[i] = 0
            elif r < self.f:
                result[i] = 1
            # else keep original
        return result

    def irr(self, prr_bits: np.ndarray) -> np.ndarray:
        """Instantaneous Randomized Response — applied per report."""
        result = np.zeros_like(prr_bits)
        for i in range(len(prr_bits)):
            if prr_bits[i] == 1:
                result[i] = 1 if np.random.rand() < self.q else 0
            else:
                result[i] = 1 if np.random.rand() < self.p else 0
        return result

    def privatize(self, value: int, domain_size: int) -> np.ndarray:
        """Full RAPPOR pipeline: encode → PRR → IRR."""
        bits = self.encode(value, domain_size)
        prr_bits = self.prr(bits)
        return self.irr(prr_bits)

    def __repr__(self):
        return f"RAPPOR(ε={self.epsilon}, k={self.k}, f={self.f:.4f})"


# ══════════════════════════════════════════════════════════════════
# 7. MOMENTS ACCOUNTANT  — Tight privacy budget tracking
# ══════════════════════════════════════════════════════════════════

class MomentsAccountant:
    """
    Tracks privacy budget using Rényi Differential Privacy moments.
    Provides tighter bounds than basic composition theorem.

    Used in: DP-SGD (TensorFlow Privacy, Opacus).
    Key insight: Gaussian mechanism's moments can be tracked analytically.

    Reference: Abadi et al. "Deep Learning with Differential Privacy" (2016)
    """
    def __init__(self):
        self.total_rdp = {}  # alpha -> rdp_epsilon

    def compute_rdp_gaussian(self, sigma: float, q: float, steps: int, alpha: int) -> float:
        """
        Compute RDP for Gaussian mechanism with subsampling.
        sigma: noise multiplier
        q: sampling rate (batch_size / dataset_size)
        steps: number of gradient steps
        alpha: Rényi order
        """
        # RDP for single step of subsampled Gaussian
        if alpha == 1:
            rdp = q * (np.exp(1 / (sigma ** 2)) - 1)
        else:
            rdp = min(
                alpha * q ** 2 / (2 * sigma ** 2),
                np.log(1 + q ** 2 * alpha * (alpha - 1) / (2 * sigma ** 2))
            )
        return steps * rdp

    def accumulate(self, sigma: float, q: float, steps: int, alphas: List[int] = None):
        """Accumulate privacy cost over training steps."""
        if alphas is None:
            alphas = list(range(2, 64))
        for alpha in alphas:
            rdp = self.compute_rdp_gaussian(sigma, q, steps, alpha)
            self.total_rdp[alpha] = self.total_rdp.get(alpha, 0) + rdp

    def get_epsilon(self, delta: float) -> float:
        """Convert accumulated RDP to (ε, δ)-DP."""
        if not self.total_rdp:
            return float('inf')
        epsilons = []
        for alpha, rdp in self.total_rdp.items():
            eps = rdp + np.log(1 / delta) / (alpha - 1)
            epsilons.append(eps)
        return float(min(epsilons))

    def __repr__(self):
        return f"MomentsAccountant(tracked_orders={len(self.total_rdp)})"


# ══════════════════════════════════════════════════════════════════
# 8. RÉNYI DIFFERENTIAL PRIVACY  — Stronger composition
# ══════════════════════════════════════════════════════════════════

class RenyiDP:
    """
    Rényi Differential Privacy (RDP) — a relaxation of DP using
    Rényi divergence instead of max divergence.

    A mechanism M satisfies (α, ε)-RDP if:
    D_α(M(x) || M(x')) ≤ ε for all adjacent x, x'

    Advantages over standard DP:
    - Tighter composition bounds
    - Better for iterative algorithms (SGD)
    - Converts to (ε, δ)-DP: ε_dp = ε_rdp + log(1/δ)/(α-1)

    Real-world use: Privacy accounting in federated learning.
    """
    def __init__(self, alpha: float, epsilon_rdp: float):
        self.alpha = alpha
        self.epsilon_rdp = epsilon_rdp

    def to_dp(self, delta: float) -> float:
        """Convert (α, ε_rdp)-RDP to (ε, δ)-DP."""
        return self.epsilon_rdp + np.log(1.0 / delta) / (self.alpha - 1)

    def compose(self, other: "RenyiDP") -> "RenyiDP":
        """Sequential composition: RDP epsilons add up at same alpha."""
        assert self.alpha == other.alpha, "Alpha must match for composition"
        return RenyiDP(self.alpha, self.epsilon_rdp + other.epsilon_rdp)

    @staticmethod
    def from_gaussian(sigma: float, alpha: float) -> "RenyiDP":
        """Compute RDP for Gaussian mechanism."""
        eps_rdp = alpha / (2 * sigma ** 2)
        return RenyiDP(alpha, eps_rdp)

    def __repr__(self):
        return f"RenyiDP(α={self.alpha}, ε_rdp={self.epsilon_rdp:.4f})"


# ══════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def clip_embedding(embedding: np.ndarray, clip_norm: float = 1.0) -> np.ndarray:
    """Clip embedding to unit norm (required before Gaussian DP noise)."""
    norm = np.linalg.norm(embedding, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-8)
    return embedding * np.minimum(1.0, clip_norm / norm)


def compute_total_privacy_budget(mechanisms: list) -> dict:
    """Sequential composition: total ε = sum of individual ε."""
    total_eps = sum(getattr(m, 'epsilon', 0) for m in mechanisms)
    total_delta = sum(getattr(m, 'delta', 0) for m in mechanisms)
    return {"total_epsilon": total_eps, "total_delta": total_delta}


# ══════════════════════════════════════════════════════════════════
# HIGH-LEVEL PROTECTORS
# ══════════════════════════════════════════════════════════════════

class DPFaceProtector:
    """Gaussian DP on 128-dim face embeddings."""
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5):
        self.epsilon = epsilon
        self.delta = delta
        self.mechanism = GaussianMechanism(epsilon=epsilon, delta=delta, sensitivity=2.0)
        # Track with Rényi DP
        self.rdp = RenyiDP.from_gaussian(sigma=self.mechanism.sigma, alpha=10)
        print(f"[DP Face]     {self.mechanism}")
        print(f"              RDP: {self.rdp}")

    def protect(self, embeddings: np.ndarray) -> np.ndarray:
        clipped = clip_embedding(embeddings)
        noisy = self.mechanism.add_noise(clipped)
        return clip_embedding(noisy)

    def privacy_budget(self):
        return {"epsilon": self.epsilon, "delta": self.delta,
                "rdp_epsilon": self.rdp.epsilon_rdp, "rdp_alpha": self.rdp.alpha}


class DPTabularProtector:
    """
    Multi-mechanism DP for tabular KYC features.
    Uses different mechanisms per feature type:
    - Continuous: Gaussian
    - Scalar sensitive (income): Laplace
    - Binary (PEP, sanctions): Randomized Response
    - Categorical (country_risk): Exponential Mechanism
    """
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5):
        self.epsilon = epsilon
        self.delta = delta

        # Split budget across mechanisms
        eps_cont = epsilon * 0.4   # Gaussian for most continuous
        eps_lap  = epsilon * 0.2   # Laplace for income
        eps_bin  = epsilon * 0.2   # RR for binary flags
        eps_cat  = epsilon * 0.2   # Exponential for categorical

        self.gaussian_mech   = GaussianMechanism(epsilon=eps_cont, delta=delta, sensitivity=1.0)
        self.laplace_mech    = LaplaceMechanism(epsilon=eps_lap, sensitivity=1.0)
        self.rr_mech         = RandomizedResponse(epsilon=eps_bin)
        self.exp_mech        = ExponentialMechanism(epsilon=eps_cat, sensitivity=1.0)

        print(f"[DP Tabular]  Gaussian:  {self.gaussian_mech}")
        print(f"              Laplace:   {self.laplace_mech}")
        print(f"              RandResp:  {self.rr_mech}")
        print(f"              Exponential: {self.exp_mech}")

    def protect(self, X_tab: np.ndarray) -> np.ndarray:
        """
        Feature layout (15 features):
        0: age                  → Gaussian
        1: income               → Laplace (sensitive scalar)
        2: credit_score         → Gaussian
        3: num_accounts         → Gaussian
        4: transaction_count    → Gaussian
        5: is_pep               → Randomized Response (binary)
        6: country_risk         → Exponential Mechanism (categorical 0/1/2)
        7: loan_default_history → Randomized Response (binary)
        8: sanctions_check      → Randomized Response (binary)
        9: doc_authenticity     → Gaussian
        10: biometric_liveness  → Gaussian
        11: device_risk_score   → Gaussian
        12: network_anomaly     → Gaussian
        13: transaction_velocity→ Laplace
        14: aml_risk_score      → Gaussian
        """
        X_noisy = X_tab.copy().astype(np.float64)
        n = X_tab.shape[0]

        # Gaussian: age, credit_score, num_accounts, transaction_count,
        #           doc_authenticity, biometric_liveness, device_risk, network_anomaly, aml_risk
        gaussian_idx = [0, 2, 3, 4, 9, 10, 11, 12, 14]
        for idx in gaussian_idx:
            if idx < X_tab.shape[1]:
                X_noisy[:, idx] = self.gaussian_mech.add_noise(X_tab[:, idx])

        # Laplace: income (index 1), transaction_velocity (index 13)
        for idx in [1, 13]:
            if idx < X_tab.shape[1]:
                X_noisy[:, idx] = self.laplace_mech.add_noise(X_tab[:, idx])

        # Randomized Response: is_pep (5), loan_default (7), sanctions (8)
        for idx in [5, 7, 8]:
            if idx < X_tab.shape[1]:
                X_noisy[:, idx] = self.rr_mech.randomize(X_tab[:, idx].astype(int))

        # Exponential Mechanism: country_risk (6) — 3 categories
        if X_tab.shape[1] > 6:
            for i in range(n):
                true_cat = int(np.clip(round(X_tab[i, 6]), 0, 2))
                X_noisy[i, 6] = self.exp_mech.noisy_category(true_cat, n_categories=3)

        return X_noisy.astype(np.float32)


class DPAMLProtector:
    """
    Sparse Vector Technique for AML transaction monitoring.
    Flags suspicious transactions above threshold with DP.
    """
    def __init__(self, epsilon: float = 1.0, threshold: float = 0.7):
        self.svt = SparseVectorTechnique(epsilon=epsilon, threshold=threshold)
        print(f"[DP AML]      {self.svt}")

    def flag_suspicious(self, risk_scores: np.ndarray) -> np.ndarray:
        return self.svt.flag_transactions(risk_scores)
