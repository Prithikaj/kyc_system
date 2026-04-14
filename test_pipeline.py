import sys, os, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    print("1. imports...")
    from data.generate_dataset import generate_kyc_dataset, save_dataset
    from src.preprocessing import preprocess
    from src.dp_mechanisms import DPFaceProtector, DPTabularProtector
    from src.dp_sgd_model import KYCTrainer
    from src.attack_simulation import run_attack_simulation
    import numpy as np
    print("   OK")

    print("2. dataset...")
    if not os.path.exists("data/kyc_dataset.csv"):
        df = generate_kyc_dataset(n_users=300)
        save_dataset(df, output_dir="data")
    print("   OK")

    print("3. preprocess...")
    data = preprocess("data/kyc_dataset.csv")
    print("   OK")

    print("4. DP protect...")
    fp = DPFaceProtector(epsilon=1.0, delta=1e-5)
    tp = DPTabularProtector(epsilon=1.0, delta=1e-5)
    Xft_dp = fp.protect(data["X_face_train"])
    Xfe_dp = fp.protect(data["X_face_test"])
    Xtt_dp = tp.protect(data["X_tab_train"])
    Xte_dp = tp.protect(data["X_tab_test"])
    print("   OK")

    print("5. normal model...")
    n = KYCTrainer(use_dp=False)
    n.train(data["X_tab_train"], data["X_face_train"], data["y_train"])
    n.evaluate(data["X_tab_test"], data["X_face_test"], data["y_test"])
    print("   OK")

    print("6. dp model...")
    d = KYCTrainer(use_dp=True)
    d.train(Xtt_dp, Xft_dp, data["y_train"])
    d.evaluate(Xte_dp, Xfe_dp, data["y_test"])
    print("   OK")

    print("7. attack sim...")
    os.makedirs("outputs", exist_ok=True)
    run_attack_simulation(data["X_face_test"], Xfe_dp, data["X_face_test"], n_samples=30, output_dir="outputs")
    print("   OK")

    print("\nALL DONE - pipeline works!")

except Exception as e:
    print(f"\nFAILED at step above:")
    traceback.print_exc()
