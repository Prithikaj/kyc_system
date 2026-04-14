import sys, os, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for name, stmt in [
    ("generate_dataset", "from data.generate_dataset import generate_kyc_dataset, save_dataset"),
    ("preprocessing",    "from src.preprocessing import preprocess"),
    ("dp_mechanisms",    "from src.dp_mechanisms import DPFaceProtector, DPTabularProtector"),
    ("dp_sgd_model",     "from src.dp_sgd_model import KYCTrainer"),
    ("attack_sim",       "from src.attack_simulation import run_attack_simulation"),
]:
    try:
        exec(stmt)
        print(f"OK  {name}")
    except Exception:
        print(f"FAIL {name}")
        traceback.print_exc()
        break
