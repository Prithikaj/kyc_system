import sys, os, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generate_dataset import generate_kyc_dataset, save_dataset
from src.preprocessing import preprocess
from src.dp_mechanisms import DPFaceProtector, DPTabularProtector
from src.dp_sgd_model import KYCTrainer
from src.attack_simulation import run_attack_simulation
import numpy as np

try:
    print("=== Step 1: Dataset ===")
    if not os.path.exists("data/kyc_dataset.csv"):
        df = generate_kyc_dataset(n_users=300)
        save_dataset(df, output_dir="data")
    else:
        print("  dataset exists, skipping")
    print("  PASS")
except: traceback.print_exc(); sys.exit(1)

try:
    print("=== Step 2: Preprocess ===")
    data = preprocess("data/kyc_dataset.csv")
    print(f"  y_train unique: {set(data['y_train'].tolist())}")
    print("  PASS")
except: traceback.print_exc(); sys.exit(1)

try:
    print("=== Step 3: DP Protect ===")
    fp = DPFaceProtector(epsilon=1.0, delta=1e-5)
    tp = DPTabularProtector(epsilon=1.0, delta=1e-5)
    Xft_dp = fp.protect(data["X_face_train"])
    Xfe_dp = fp.protect(data["X_face_test"])
    Xtt_dp = tp.protect(data["X_tab_train"])
    Xte_dp = tp.protect(data["X_tab_test"])
    print("  PASS")
except: traceback.print_exc(); sys.exit(1)

try:
    print("=== Step 4: Normal Model ===")
    n = KYCTrainer(use_dp=False)
    n.train(data["X_tab_train"], data["X_face_train"], data["y_train"])
    r = n.evaluate(data["X_tab_test"], data["X_face_test"], data["y_test"])
    print(f"  acc={r['accuracy']:.3f}  PASS")
except: traceback.print_exc(); sys.exit(1)

try:
    print("=== Step 5: DP Model ===")
    d = KYCTrainer(use_dp=True)
    d.train(Xtt_dp, Xft_dp, data["y_train"])
    r = d.evaluate(Xte_dp, Xfe_dp, data["y_test"])
    print(f"  acc={r['accuracy']:.3f}  PASS")
except: traceback.print_exc(); sys.exit(1)

try:
    print("=== Step 6: Attack Sim ===")
    os.makedirs("outputs", exist_ok=True)
    run_attack_simulation(data["X_face_test"], Xfe_dp, data["X_face_test"], n_samples=30, output_dir="outputs")
    print("  PASS")
except: traceback.print_exc(); sys.exit(1)

print("\n=== ALL STEPS PASSED ===")
