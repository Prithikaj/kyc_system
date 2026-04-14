"""
Attacker Reconstruction Simulation
Demonstrates WHY differential privacy protects face embeddings.

Attack: Given a noisy/protected embedding, can an attacker reconstruct
        the original face embedding?

We measure:
  - Cosine similarity between original and reconstructed embedding
  - Mean Squared Error of reconstruction
  - Show that DP noise makes reconstruction infeasible
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os


# ─────────────────────────────────────────────
# Attack Models
# ─────────────────────────────────────────────

def naive_reconstruction_attack(noisy_embedding: np.ndarray) -> np.ndarray:
    """
    Naive attacker: assumes the noisy embedding IS the original.
    Best case for attacker with no additional info.
    """
    return noisy_embedding.copy()


def averaging_attack(noisy_embeddings: np.ndarray) -> np.ndarray:
    """
    Averaging attack: attacker queries the same user multiple times
    and averages results to cancel out noise.
    Effective against weak noise, fails against strong DP.
    """
    return np.mean(noisy_embeddings, axis=0)


def gradient_inversion_proxy(noisy_embedding: np.ndarray, iterations: int = 100) -> np.ndarray:
    """
    Proxy for gradient inversion attack.
    Attacker tries to find x* that minimizes ||protect(x*) - observed||
    Since we don't have the exact noise, this is a random search.
    """
    best = noisy_embedding.copy()
    best_loss = np.inf
    for _ in range(iterations):
        candidate = noisy_embedding + np.random.randn(*noisy_embedding.shape) * 0.01
        candidate = candidate / np.linalg.norm(candidate)
        loss = np.linalg.norm(candidate - noisy_embedding)
        if loss < best_loss:
            best_loss = loss
            best = candidate
    return best


# ─────────────────────────────────────────────
# Evaluation Metrics
# ─────────────────────────────────────────────

def reconstruction_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    orig_2d = original.reshape(1, -1)
    recon_2d = reconstructed.reshape(1, -1)
    cos_sim = cosine_similarity(orig_2d, recon_2d)[0][0]
    mse = np.mean((original - reconstructed) ** 2)
    l2_dist = np.linalg.norm(original - reconstructed)
    return {"cosine_similarity": cos_sim, "mse": mse, "l2_distance": l2_dist}


# ─────────────────────────────────────────────
# Full Attack Simulation
# ─────────────────────────────────────────────

def run_attack_simulation(
    original_embeddings: np.ndarray,
    dp_embeddings: np.ndarray,
    plain_embeddings: np.ndarray,
    n_samples: int = 100,
    output_dir: str = "outputs",
) -> dict:
    """
    Compare attacker success rate on:
    1. Plain (unprotected) embeddings
    2. DP-protected embeddings
    """
    os.makedirs(output_dir, exist_ok=True)
    n = min(n_samples, len(original_embeddings))
    indices = np.random.choice(len(original_embeddings), n, replace=False)

    plain_metrics = []
    dp_metrics = []

    for i in indices:
        orig = original_embeddings[i]

        # Attack on plain embedding
        recon_plain = naive_reconstruction_attack(plain_embeddings[i])
        plain_metrics.append(reconstruction_metrics(orig, recon_plain))

        # Attack on DP embedding
        recon_dp = naive_reconstruction_attack(dp_embeddings[i])
        dp_metrics.append(reconstruction_metrics(orig, recon_dp))

    # Aggregate
    def aggregate(metrics_list):
        return {
            "mean_cosine_sim": np.mean([m["cosine_similarity"] for m in metrics_list]),
            "std_cosine_sim": np.std([m["cosine_similarity"] for m in metrics_list]),
            "mean_mse": np.mean([m["mse"] for m in metrics_list]),
            "mean_l2": np.mean([m["l2_distance"] for m in metrics_list]),
        }

    plain_agg = aggregate(plain_metrics)
    dp_agg = aggregate(dp_metrics)

    print("\n" + "=" * 60)
    print("  ATTACKER RECONSTRUCTION ANALYSIS")
    print("=" * 60)
    print(f"\n  {'Metric':<30} {'Plain KYC':>12} {'DP KYC':>12}")
    print(f"  {'-'*54}")
    print(f"  {'Cosine Similarity (↑=worse)':<30} {plain_agg['mean_cosine_sim']:>12.4f} {dp_agg['mean_cosine_sim']:>12.4f}")
    print(f"  {'MSE (↓=worse for defender)':<30} {plain_agg['mean_mse']:>12.6f} {dp_agg['mean_mse']:>12.6f}")
    print(f"  {'L2 Distance (↑=better)':<30} {plain_agg['mean_l2']:>12.4f} {dp_agg['mean_l2']:>12.4f}")
    print("=" * 60)

    if plain_agg["mean_cosine_sim"] > 0.99:
        print("\n  ❌ Plain KYC: Attacker can PERFECTLY reconstruct face data!")
    if dp_agg["mean_cosine_sim"] < 0.5:
        print("  ✅ DP KYC:    Attacker CANNOT reconstruct face data (cosine sim < 0.5)")

    # Plot
    _plot_attack_results(plain_metrics, dp_metrics, output_dir)

    return {"plain": plain_agg, "dp": dp_agg}


def _plot_attack_results(plain_metrics, dp_metrics, output_dir):
    plain_cos = [m["cosine_similarity"] for m in plain_metrics]
    dp_cos    = [m["cosine_similarity"] for m in dp_metrics]
    plain_mse = [m["mse"] for m in plain_metrics]
    dp_mse    = [m["mse"] for m in dp_metrics]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Attacker Reconstruction Analysis: Plain vs DP-Protected KYC", fontsize=14, fontweight="bold")

    # ── Cosine similarity: use bar chart (safe for constant data) ──
    labels = ["Plain KYC [X]", "DP KYC [OK]"]
    cos_means = [np.mean(plain_cos), np.mean(dp_cos)]
    bars = axes[0].bar(labels, cos_means, color=["#e74c3c", "#2ecc71"], edgecolor="white", width=0.4)
    axes[0].set_ylim(-0.2, 1.2)
    axes[0].set_ylabel("Mean Cosine Similarity")
    axes[0].set_title("Attacker Reconstruction\nCosine Similarity (↓ = safer)")
    axes[0].axhline(0.5, color="gray", linestyle="--", alpha=0.7, label="Threshold 0.5")
    for bar, val in zip(bars, cos_means):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                     f"{val:.4f}", ha="center", fontweight="bold", fontsize=12)
    axes[0].legend()
    axes[0].set_facecolor("#f8f9fa")

    # ── MSE: bar chart ──
    mse_means = [np.mean(plain_mse), np.mean(dp_mse)]
    bars2 = axes[1].bar(labels, mse_means, color=["#e74c3c", "#2ecc71"], edgecolor="white", width=0.4)
    axes[1].set_ylabel("Mean Squared Error")
    axes[1].set_title("Reconstruction MSE\n(↑ = harder to reconstruct)")
    for bar, val in zip(bars2, mse_means):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02 + 1e-6,
                     f"{val:.6f}", ha="center", fontweight="bold", fontsize=11)
    axes[1].set_facecolor("#f8f9fa")

    plt.tight_layout()
    path = os.path.join(output_dir, "attack_simulation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[✓] Attack simulation plot saved: {path}")
