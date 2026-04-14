import sys; sys.path.insert(0, '.')
from src.external_apis import check_network_risk, check_sanctions, check_ofac, compute_aml_score

print("=== 1. Network check (8.8.8.8 = Google DNS) ===")
r = check_network_risk("8.8.8.8")
print(f"  score={r['network_anomaly_score']}  source={r['source']}")
print(f"  country={r['details'].get('country')}  vpn={r['details'].get('vpn')}  tor={r['details'].get('tor')}")

print("\n=== 2. Sanctions check (clean name) ===")
r = check_sanctions("Rahul Sharma", "1990-01-01")
print(f"  hit={r['sanctions_hit']}  score={r['sanctions_score']}  source={r['source']}")

print("\n=== 3. OFAC check ===")
r = check_ofac("Rahul Sharma")
print(f"  hit={r['ofac_hit']}  source={r['source']}")

print("\n=== 4. AML scoring (high risk profile) ===")
r = compute_aml_score(
    transaction_velocity=25, network_anomaly_score=0.8,
    device_risk_score=0.1, country_risk=1, is_pep=1,
    loan_default_history=0, sanctions_score=0.0,
    income=300000, credit_score=600
)
print(f"  score={r['aml_risk_score']}  level={r['risk_level']}")
print(f"  flags={r['aml_flags']}")

print("\nAll APIs working!")
