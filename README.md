# Privacy-Preserving Digital KYC Verification System

A production-grade KYC (Know Your Customer) system with **Differential Privacy** — combining real fintech workflows with state-of-the-art privacy guarantees.

---

## What This Builds

| Component | Description |
|-----------|-------------|
| **Face Embedding Protection** | Gaussian DP noise on 128-dim face vectors |
| **Tabular Feature Protection** | Gaussian + Laplace + Randomized Response |
| **DP-SGD Model** | Neural network trained with Opacus (gradient noise) |
| **Attack Simulation** | Proves attacker cannot reconstruct face data |
| **Comparison Report** | Normal KYC vs DP KYC side-by-side |

---

## Architecture

```
User Data (ID + Face + Income)
         │
         ▼
┌─────────────────────────────────┐
│       Preprocessing             │
│  - Normalize tabular features   │
│  - L2-normalize face embeddings │
└────────────┬────────────────────┘
             │
     ┌───────┴────────┐
     ▼                ▼
┌─────────┐    ┌──────────────┐
│DP Face  │    │DP Tabular    │
│Gaussian │    │Gaussian +    │
│Mechanism│    │Laplace + RR  │
└────┬────┘    └──────┬───────┘
     └────────┬───────┘
              ▼
     ┌────────────────┐
     │  KYCNet        │
     │  (DP-SGD)      │
     │  Tab Branch    │
     │  Face Branch   │
     │  Fusion Layer  │
     └───────┬────────┘
             ▼
     Verified / Flagged
```

---

## DP Mechanisms Used

### 1. Gaussian Mechanism (Face Embeddings)
```
σ = sqrt(2 * ln(1.25/δ)) * sensitivity / ε
noise ~ N(0, σ²)
```
Achieves **(ε, δ)-DP**. Used for high-dimensional face vectors.

### 2. Laplace Mechanism (Scalar Features)
```
b = sensitivity / ε
noise ~ Laplace(0, b)
```
Achieves **ε-DP**. Used for income, credit score.

### 3. Randomized Response (Binary Features)
```
flip_prob = 1 / (1 + e^ε)
```
Achieves **ε-DP**. Used for is_pep flag.

### 4. DP-SGD (Model Training via Opacus)
Clips per-sample gradients, adds Gaussian noise before each update.
Tracks privacy budget via Rényi Differential Privacy accounting.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python main.py

# Custom epsilon
python main.py --epsilon 0.5 --dp-sgd-epsilon 2.0 --epochs 30

# Regenerate dataset
python main.py --regen-data --n-users 2000
```

---

## Output Files

```
outputs/
├── kyc_comparison.png     # Normal vs DP KYC comparison (6-panel)
├── attack_simulation.png  # Attacker reconstruction analysis
└── results.json           # All metrics in JSON
```

---

## Key Results (Expected)

| Metric | Normal KYC | DP KYC |
|--------|-----------|--------|
| Accuracy | ~0.85 | ~0.82 |
| ROC-AUC | ~0.88 | ~0.84 |
| Attacker Cosine Sim | ~1.00 ❌ | ~0.15 ✅ |
| Privacy Guarantee | None ❌ | ε=1.0 ✅ |

> Small accuracy drop (~3%) for strong privacy protection.

---

## Dataset

Synthetic dataset generated with `Faker` — simulates realistic KYC records:
- 1000 users, 7 tabular features, 128-dim face embeddings
- Fraud labels based on credit score, PEP status, country risk
- Replace `data/generate_dataset.py` with real ID photo pipeline using DeepFace

---

## Notebook

Open `notebooks/comparison.ipynb` for interactive exploration:
- DP noise visualization across epsilon values
- Privacy-utility trade-off curve
- Model comparison plots
- Attacker simulation
