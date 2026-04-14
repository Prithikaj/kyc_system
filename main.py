"""
Privacy-Preserving Digital KYC Verification System
Entry point — runs the full pipeline end-to-end.

Usage:
    python main.py
    python main.py --epsilon 0.5 --epochs 30
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generate_dataset import generate_kyc_dataset, save_dataset
from src.kyc_pipeline import KYCPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Privacy-Preserving KYC System")
    parser.add_argument("--epsilon", type=float, default=1.0,
                        help="DP epsilon for feature protection (default: 1.0)")
    parser.add_argument("--delta", type=float, default=1e-5,
                        help="DP delta (default: 1e-5)")
    parser.add_argument("--dp-sgd-epsilon", type=float, default=3.0,
                        help="Target epsilon for DP-SGD model training (default: 3.0)")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Training epochs (default: 5)")
    parser.add_argument("--n-users", type=int, default=300,
                        help="Number of synthetic users to generate (default: 300)")
    parser.add_argument("--regen-data", action="store_true",
                        help="Regenerate dataset even if it exists")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Generate dataset if needed ──────────────────────────────
    data_path = "data/kyc_dataset.csv"
    if not os.path.exists(data_path) or args.regen_data:
        print(f"Generating synthetic KYC dataset ({args.n_users} users)...")
        df = generate_kyc_dataset(n_users=args.n_users)
        save_dataset(df, output_dir="data")
    else:
        print(f"[✓] Using existing dataset: {data_path}")

    # ── Run Pipeline ─────────────────────────────────────────────
    pipeline = KYCPipeline(
        data_path=data_path,
        epsilon=args.epsilon,
        delta=args.delta,
        dp_sgd_epsilon=args.dp_sgd_epsilon,
        epochs=args.epochs,
    )
    results = pipeline.run()

    print("\n[✓] Pipeline complete. Check outputs/ for plots and results.json")
    return results


if __name__ == "__main__":
    main()
