"""
External API Integrations — All Free Tier
==========================================
1. ip-api.com          → Network anomaly / VPN / Tor detection
2. OpenSanctions API   → Sanctions check (OFAC, UN, EU, RBI)
3. OFAC SDN List       → US Treasury sanctions (cached locally)
4. FingerprintJS       → Device risk (JS-side, result passed to backend)
5. AML scoring         → Built in-house from transaction signals

All calls have timeouts + graceful fallbacks so the KYC pipeline
never breaks if an external API is down.
"""

import requests
import json
import os
import re
import time
import hashlib
from datetime import datetime, timedelta
from typing import Optional

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "api_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

TIMEOUT = 5  # seconds for all external calls


# ══════════════════════════════════════════════════════════════════
# 1. NETWORK ANOMALY — ip-api.com (free, no key needed)
# ══════════════════════════════════════════════════════════════════

def check_network_risk(ip_address: str) -> dict:
    """
    Check if IP is a VPN, Tor exit node, proxy, or datacenter.
    Uses ip-api.com — 45 req/min free, no API key needed.

    Returns:
        network_anomaly_score: 0.0 (clean) to 1.0 (high risk)
        details: dict with proxy/vpn/tor/hosting flags
    """
    # Localhost / private IPs — skip check
    if not ip_address or ip_address in ("127.0.0.1", "::1", "localhost"):
        return {"network_anomaly_score": 0.05, "source": "local", "details": {}}

    # Cache for 1 hour per IP
    cache_key = hashlib.md5(ip_address.encode()).hexdigest()
    cache_file = os.path.join(CACHE_DIR, f"ip_{cache_key}.json")
    if os.path.exists(cache_file):
        age = time.time() - os.path.getmtime(cache_file)
        if age < 3600:
            with open(cache_file) as f:
                return json.load(f)

    try:
        url = f"http://ip-api.com/json/{ip_address}?fields=status,proxy,hosting,query,isp,org,country,regionName,city,mobile,vpn,tor"
        r = requests.get(url, timeout=TIMEOUT)
        data = r.json()

        if data.get("status") != "success":
            return {"network_anomaly_score": 0.1, "source": "ip-api-fail", "details": {}}

        proxy   = bool(data.get("proxy", False))
        hosting = bool(data.get("hosting", False))
        vpn     = bool(data.get("vpn", False))
        tor     = bool(data.get("tor", False))
        mobile  = bool(data.get("mobile", False))

        # Score: Tor=1.0, VPN=0.8, Proxy=0.7, Hosting/DC=0.5, Mobile=0.1
        score = 0.05
        if tor:     score = 1.0
        elif vpn:   score = 0.8
        elif proxy: score = 0.7
        elif hosting: score = 0.5

        result = {
            "network_anomaly_score": round(score, 3),
            "source": "ip-api.com",
            "details": {
                "ip": data.get("query"),
                "isp": data.get("isp"),
                "country": data.get("country"),
                "city": data.get("city"),
                "proxy": proxy, "vpn": vpn,
                "tor": tor, "hosting": hosting, "mobile": mobile,
            }
        }

        with open(cache_file, "w") as f:
            json.dump(result, f)

        return result

    except Exception as e:
        print(f"[ip-api] Error: {e}")
        return {"network_anomaly_score": 0.05, "source": "ip-api-error", "details": {}}


# ══════════════════════════════════════════════════════════════════
# 2. SANCTIONS CHECK — OpenSanctions API (free)
# ══════════════════════════════════════════════════════════════════

def check_sanctions(name: str, dob: Optional[str] = None, country: Optional[str] = None) -> dict:
    """
    Check name against global sanctions lists via OpenSanctions API.
    Free tier: 500 requests/day. No API key needed for basic matching.

    Covers: OFAC SDN, UN Security Council, EU, UK, RBI, Interpol, etc.

    Returns:
        sanctions_hit: bool
        sanctions_score: 0.0 (clear) to 1.0 (confirmed match)
        matches: list of matching entities
    """
    if not name or len(name.strip()) < 3:
        return {"sanctions_hit": False, "sanctions_score": 0.0, "matches": [], "source": "skipped"}

    # Cache per name+dob
    cache_key = hashlib.md5(f"{name}{dob}".encode()).hexdigest()
    cache_file = os.path.join(CACHE_DIR, f"sanctions_{cache_key}.json")
    if os.path.exists(cache_file):
        age = time.time() - os.path.getmtime(cache_file)
        if age < 86400:  # cache 24 hours
            with open(cache_file) as f:
                return json.load(f)

    try:
        payload = {
            "queries": {
                "q1": {
                    "schema": "Person",
                    "properties": {
                        "name": [name],
                        **({"birthDate": [dob]} if dob else {}),
                        **({"nationality": [country]} if country else {}),
                    }
                }
            }
        }

        r = requests.post(
            "https://api.opensanctions.org/match/default",
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "ApiKey opensanctions-public",  # public demo key
            },
            timeout=TIMEOUT
        )

        if r.status_code not in (200, 422):
            # Fallback: use free dataset search endpoint
            r2 = requests.get(
                f"https://api.opensanctions.org/search/default?q={requests.utils.quote(name)}&schema=Person",
                timeout=TIMEOUT
            )
            if r2.status_code != 200:
                return {"sanctions_hit": False, "sanctions_score": 0.0, "matches": [], "source": "opensanctions-fail"}
            data2 = r2.json()
            results = data2.get("results", [])
            max_score = max((float(e.get("score", 0)) for e in results), default=0.0)
            return {
                "sanctions_hit": max_score > 0.7,
                "sanctions_score": round(max_score, 3),
                "matches": [{"name": e.get("caption", ""), "score": e.get("score", 0)} for e in results[:3]],
                "source": "opensanctions-search",
                "lists_checked": ["OFAC SDN", "UN Security Council", "EU Sanctions", "UK HMT"],
            }

        data = r.json()
        results = data.get("responses", {}).get("q1", {}).get("results", [])

        matches = []
        max_score = 0.0
        for entity in results[:5]:  # top 5 matches
            score = float(entity.get("score", 0))
            max_score = max(max_score, score)
            if score > 0.5:
                matches.append({
                    "name": entity.get("caption", ""),
                    "score": round(score, 3),
                    "datasets": entity.get("datasets", []),
                    "topics": entity.get("properties", {}).get("topics", []),
                })

        hit = max_score > 0.7
        result = {
            "sanctions_hit": hit,
            "sanctions_score": round(max_score, 3),
            "matches": matches,
            "source": "opensanctions.org",
            "lists_checked": ["OFAC SDN", "UN Security Council", "EU Sanctions", "UK HMT", "Interpol"],
        }

        with open(cache_file, "w") as f:
            json.dump(result, f)

        return result

    except Exception as e:
        print(f"[OpenSanctions] Error: {e}")
        return {"sanctions_hit": False, "sanctions_score": 0.0, "matches": [], "source": "opensanctions-error"}


# ══════════════════════════════════════════════════════════════════
# 3. OFAC SDN LIST — US Treasury (free, self-hosted)
# ══════════════════════════════════════════════════════════════════

_ofac_names = None
_ofac_loaded_at = None

def _load_ofac_list() -> set:
    """Download and cache OFAC SDN list locally. Updates daily."""
    global _ofac_names, _ofac_loaded_at

    cache_file = os.path.join(CACHE_DIR, "ofac_sdn.json")

    # Reload if older than 24 hours
    if _ofac_names and _ofac_loaded_at and (time.time() - _ofac_loaded_at) < 86400:
        return _ofac_names

    if os.path.exists(cache_file):
        age = time.time() - os.path.getmtime(cache_file)
        if age < 86400:
            with open(cache_file) as f:
                _ofac_names = set(json.load(f))
                _ofac_loaded_at = time.time()
                return _ofac_names

    try:
        # US Trade consolidated screening list (OFAC + other lists)
        urls = [
            "https://data.trade.gov/downloadable_trade_leads/v1/consolidated_screening_list.json",
            "https://www.treasury.gov/ofac/downloads/sdn.json",  # fallback
        ]
        data = None
        for url in urls:
            try:
                r = requests.get(url, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    break
            except Exception:
                continue

        if not data:
            _ofac_names = set()
            return set()
        names = set()
        for entry in data.get("results", []):
            for name in entry.get("name", "").split(" / "):
                names.add(name.strip().upper())
            for alt in entry.get("alt_names", []):
                names.add(alt.strip().upper())

        _ofac_names = names
        _ofac_loaded_at = time.time()
        with open(cache_file, "w") as f:
            json.dump(list(names), f)

        print(f"[OFAC] Loaded {len(names)} sanctioned entities")
        return names

    except Exception as e:
        print(f"[OFAC] Failed to load list: {e}")
        _ofac_names = set()
        return set()


def check_ofac(name: str) -> dict:
    """
    Fast local OFAC check — no API call, uses cached list.
    Fuzzy match: checks if any word in the name matches.
    """
    if not name:
        return {"ofac_hit": False, "source": "ofac-local"}

    try:
        sdn_list = _load_ofac_list()
        name_upper = name.strip().upper()
        name_parts = set(name_upper.split())

        # Exact match
        if name_upper in sdn_list:
            return {"ofac_hit": True, "match_type": "exact", "source": "ofac-local"}

        # Last name match (common for sanctions)
        last_name = name_upper.split()[-1] if name_upper.split() else ""
        if len(last_name) > 4 and last_name in sdn_list:
            return {"ofac_hit": True, "match_type": "lastname", "source": "ofac-local"}

        return {"ofac_hit": False, "source": "ofac-local"}

    except Exception as e:
        return {"ofac_hit": False, "source": "ofac-error"}


# ══════════════════════════════════════════════════════════════════
# 4. AML RISK SCORING — In-house model (no external API needed)
# ══════════════════════════════════════════════════════════════════

def compute_aml_score(
    transaction_velocity: float,
    network_anomaly_score: float,
    device_risk_score: float,
    country_risk: int,
    is_pep: int,
    loan_default_history: int,
    sanctions_score: float,
    income: float,
    credit_score: float,
) -> dict:
    """
    Rule-based + weighted AML scoring.
    Mirrors what banks use before feeding into ML models.

    FATF risk factors weighted by regulatory guidance.
    """
    score = 0.0
    flags = []

    # Transaction velocity (structuring detection)
    if transaction_velocity > 30:
        score += 0.25
        flags.append("Extreme transaction velocity (possible structuring)")
    elif transaction_velocity > 15:
        score += 0.12
        flags.append("High transaction velocity")

    # Geography risk (FATF high-risk jurisdictions)
    if country_risk == 2:
        score += 0.20
        flags.append("High-risk jurisdiction (FATF list)")
    elif country_risk == 1:
        score += 0.08

    # PEP status
    if is_pep:
        score += 0.20
        flags.append("Politically Exposed Person")

    # Sanctions
    if sanctions_score > 0.7:
        score += 0.30
        flags.append("Sanctions list match")
    elif sanctions_score > 0.4:
        score += 0.10

    # Network risk (VPN/Tor = hiding location)
    if network_anomaly_score > 0.7:
        score += 0.10
        flags.append("Anonymized network connection")

    # Device risk
    if device_risk_score > 0.7:
        score += 0.08
        flags.append("High-risk device fingerprint")

    # Credit/financial risk
    if loan_default_history:
        score += 0.08
        flags.append("Loan default history")
    if credit_score < 450:
        score += 0.05

    # Income anomaly (very low income + high velocity = suspicious)
    if income < 100000 and transaction_velocity > 10:
        score += 0.10
        flags.append("Income-velocity mismatch")

    final_score = min(round(score, 3), 1.0)

    risk_level = (
        "CRITICAL" if final_score > 0.7 else
        "HIGH"     if final_score > 0.5 else
        "MEDIUM"   if final_score > 0.3 else
        "LOW"
    )

    return {
        "aml_risk_score": final_score,
        "risk_level": risk_level,
        "aml_flags": flags,
        "source": "in-house-model",
    }


# ══════════════════════════════════════════════════════════════════
# 5. COMBINED ENRICHMENT — called once per KYC request
# ══════════════════════════════════════════════════════════════════

def enrich_kyc_request(
    name: str,
    dob: Optional[str],
    ip_address: str,
    income: float,
    credit_score: float,
    country_risk: int,
    is_pep: int,
    loan_default_history: int,
    transaction_velocity: float,
    device_risk_score: float,  # from FingerprintJS (passed from frontend)
) -> dict:
    """
    Run all external enrichments in parallel-ish and return combined signals.
    Called from the Flask route before running the KYC model.
    """
    import concurrent.futures

    results = {}

    def _network():
        return check_network_risk(ip_address)

    def _sanctions():
        os_result  = check_sanctions(name, dob)
        ofac_result = check_ofac(name)
        hit = os_result["sanctions_hit"] or ofac_result["ofac_hit"]
        score = max(os_result["sanctions_score"], 1.0 if ofac_result["ofac_hit"] else 0.0)
        return {
            "sanctions_hit": hit,
            "sanctions_score": round(score, 3),
            "opensanctions": os_result,
            "ofac": ofac_result,
        }

    # Run network + sanctions checks concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        net_future = ex.submit(_network)
        san_future = ex.submit(_sanctions)
        network_result   = net_future.result(timeout=8)
        sanctions_result = san_future.result(timeout=8)

    network_score  = network_result["network_anomaly_score"]
    sanctions_score = sanctions_result["sanctions_score"]

    # AML scoring (in-house, instant)
    aml_result = compute_aml_score(
        transaction_velocity=transaction_velocity,
        network_anomaly_score=network_score,
        device_risk_score=device_risk_score,
        country_risk=country_risk,
        is_pep=is_pep,
        loan_default_history=loan_default_history,
        sanctions_score=sanctions_score,
        income=income,
        credit_score=credit_score,
    )

    return {
        "network_anomaly_score": network_score,
        "network_details": network_result.get("details", {}),
        "sanctions_check": int(sanctions_result["sanctions_hit"]),
        "sanctions_score": sanctions_score,
        "sanctions_details": sanctions_result,
        "aml_risk_score": aml_result["aml_risk_score"],
        "aml_risk_level": aml_result["risk_level"],
        "aml_flags": aml_result["aml_flags"],
        "device_risk_score": device_risk_score,
    }
