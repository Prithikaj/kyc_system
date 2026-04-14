"""Flask routes for the enhanced DP-KYC system."""

import os, threading, base64
from flask import Blueprint, jsonify, request, render_template
from app.kyc_engine import engine

bp = Blueprint("kyc", __name__)

_train_log   = []
_train_done  = False
_train_error = None


def _run_training():
    global _train_done, _train_error
    try:
        engine.initialise(progress_cb=lambda msg: _train_log.append(msg))
        _train_done = True
    except Exception as e:
        import traceback
        _train_error = traceback.format_exc()
        _train_log.append(f"error:{e}")
        print(f"[TRAINING ERROR]\n{_train_error}")


# ── Pages ──────────────────────────────────────────────────────────
@bp.route("/")
def index():
    return render_template("index.html")

@bp.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@bp.route("/verify")
def verify_page():
    return render_template("verify.html")

@bp.route("/privacy")
def privacy_page():
    return render_template("privacy.html")

@bp.route("/risk")
def risk_page():
    return render_template("risk.html")


# ── Training API ───────────────────────────────────────────────────
@bp.route("/api/train", methods=["POST"])
def start_training():
    global _train_log, _train_done, _train_error
    if engine.ready:
        return jsonify({"status": "already_trained"})
    _train_log, _train_done, _train_error = [], False, None
    threading.Thread(target=_run_training, daemon=True).start()
    return jsonify({"status": "started"})

@bp.route("/api/train/status")
def train_status():
    return jsonify({
        "ready": engine.ready, "done": _train_done,
        "error": _train_error, "log": _train_log[-20:],
    })


# ── Data API ───────────────────────────────────────────────────────
@bp.route("/api/metrics")
def metrics():
    if not engine.ready:
        return jsonify({"error": "Model not trained yet"}), 503
    return jsonify(engine.get_metrics())

@bp.route("/api/verify", methods=["POST"])
def verify():
    if not engine.ready:
        return jsonify({"error": "Model not trained yet"}), 503
    body   = request.get_json(force=True)
    use_dp = body.pop("use_dp", True)
    return jsonify(engine.verify_user(body, use_dp=use_dp))


# ── Real Photo API ─────────────────────────────────────────────────
@bp.route("/api/extract_face", methods=["POST"])
def extract_face():
    """
    Extract real face embedding from uploaded photo.
    Accepts: multipart file upload OR JSON with base64 image.
    Returns: embedding preview, liveness score, doc authenticity, face detected flag.
    """
    from src.face_pipeline import get_extractor
    extractor = get_extractor()

    try:
        # Handle file upload
        if "file" in request.files:
            f = request.files["file"]
            img_bytes = f.read()
            result = extractor.extract_from_bytes(img_bytes)

        # Handle base64 JSON
        elif request.is_json and "image" in request.get_json():
            b64 = request.get_json()["image"]
            result = extractor.extract_from_base64(b64)

        else:
            return jsonify({"error": "Send file as multipart or base64 JSON {image: ...}"}), 400

        if not result.get("face_detected") and result.get("error"):
            return jsonify({
                "face_detected": False,
                "error": result.get("error", "No face detected"),
                "liveness_score": 0.5,
                "doc_authenticity_score": 0.5,
            }), 200

        embedding = result["embedding"]
        return jsonify({
            "face_detected": bool(result.get("face_detected", False)),
            "embedding_preview": [float(x) for x in embedding[:8]],
            "embedding_full": [float(x) for x in embedding],
            "embedding_dim": int(result["embedding_dim"]),
            "liveness_score": float(result["liveness_score"]),
            "doc_authenticity_score": float(result["doc_authenticity_score"]),
            "backend": result["backend"],
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@bp.route("/api/verify_enriched", methods=["POST"])
def verify_enriched():
    """
    Full KYC with real external API enrichment:
    - ip-api.com for network/VPN check
    - OpenSanctions for sanctions check
    - OFAC SDN list check
    - In-house AML scoring
    """
    if not engine.ready:
        return jsonify({"error": "Model not trained yet"}), 503

    from src.external_apis import enrich_kyc_request

    body       = request.get_json(force=True)
    use_dp     = body.pop("use_dp", True)
    ip_address = request.headers.get("X-Forwarded-For", request.remote_addr)
    name       = body.pop("full_name", "")
    dob        = body.pop("dob", None)
    device_risk_from_js = float(body.pop("device_risk_from_js", 0.05))

    # Run external enrichments
    try:
        enriched = enrich_kyc_request(
            name=name, dob=dob, ip_address=ip_address,
            income=float(body.get("income", 500000)),
            credit_score=float(body.get("credit_score", 700)),
            country_risk=int(body.get("country_risk", 0)),
            is_pep=int(body.get("is_pep", 0)),
            loan_default_history=int(body.get("loan_default_history", 0)),
            transaction_velocity=float(body.get("transaction_velocity", 2.0)),
            device_risk_score=device_risk_from_js,
        )
        # Override body fields with real enriched values
        body["network_anomaly_score"]  = enriched["network_anomaly_score"]
        body["sanctions_check"]        = enriched["sanctions_check"]
        body["aml_risk_score"]         = enriched["aml_risk_score"]
        body["device_risk_score"]      = enriched["device_risk_score"]
    except Exception as e:
        print(f"[Enrichment error] {e}")
        enriched = {}

    result = engine.verify_user(body, use_dp=use_dp)
    result["enrichment"] = enriched
    return jsonify(result)
def verify_with_photo():
    """
    Full KYC verification using a real uploaded photo.
    Extracts face embedding from photo, applies DP, runs model.

    Form data:
      - selfie: image file (selfie / face photo)
      - id_doc: image file (ID card photo) [optional]
      - use_dp: "true"/"false"
      - age, income, credit_score, ... (other KYC fields)
    """
    if not engine.ready:
        return jsonify({"error": "Model not trained yet"}), 503

    from src.face_pipeline import get_extractor
    extractor = get_extractor()

    use_dp = request.form.get("use_dp", "true").lower() == "true"

    # Extract selfie embedding
    selfie_result = {"face_detected": False, "embedding": None, "liveness_score": 0.5, "doc_authenticity_score": 0.9}
    if "selfie" in request.files:
        selfie_bytes = request.files["selfie"].read()
        selfie_result = extractor.extract_from_bytes(selfie_bytes)

    # Extract ID doc embedding (for face match)
    id_result = {"face_detected": False, "embedding": None}
    face_match = None
    if "id_doc" in request.files:
        id_bytes = request.files["id_doc"].read()
        id_result = extractor.extract_from_bytes(id_bytes)

    # Face match: selfie vs ID document
    if selfie_result["face_detected"] and id_result["face_detected"]:
        face_match = extractor.compare_faces(
            selfie_result["embedding"],
            id_result["embedding"]
        )

    # Build user dict for KYC engine
    user_dict = {
        "age":                      float(request.form.get("age", 30)),
        "income":                   float(request.form.get("income", 500000)),
        "credit_score":             float(request.form.get("credit_score", 700)),
        "num_accounts":             float(request.form.get("num_accounts", 2)),
        "transaction_count":        float(request.form.get("transaction_count", 50)),
        "is_pep":                   float(request.form.get("is_pep", 0)),
        "country_risk":             float(request.form.get("country_risk", 0)),
        "loan_default_history":     float(request.form.get("loan_default_history", 0)),
        "sanctions_check":          float(request.form.get("sanctions_check", 0)),
        "doc_authenticity_score":   float(selfie_result.get("doc_authenticity_score", 0.9)),
        "biometric_liveness_score": float(selfie_result.get("liveness_score", 0.9)),
        "device_risk_score":        float(request.form.get("device_risk_score", 0.05)),
        "network_anomaly_score":    float(request.form.get("network_anomaly_score", 0.05)),
        "transaction_velocity":     float(request.form.get("transaction_velocity", 2.0)),
        "aml_risk_score":           float(request.form.get("aml_risk_score", 0.1)),
        # Pass real embedding if available
        "_real_face_embedding": selfie_result["embedding"].tolist() if selfie_result["face_detected"] else None,
    }

    result = engine.verify_user(user_dict, use_dp=use_dp)

    # Enrich with photo-specific results
    result["face_detected"]    = selfie_result["face_detected"]
    result["liveness_score"]   = float(selfie_result.get("liveness_score", 0.0))
    result["face_match"]       = face_match
    result["embedding_backend"] = selfie_result.get("backend", "simulated")

    if selfie_result["face_detected"]:
        result["original_embedding_preview"] = [float(x) for x in selfie_result["embedding"][:8]]

    return jsonify(result)


@bp.route("/api/plot/<name>")
def get_plot(name):
    allowed = {"kyc_comparison", "attack_simulation"}
    if name not in allowed:
        return jsonify({"error": "not found"}), 404
    path = os.path.join(os.path.dirname(__file__), "..", "outputs", f"{name}.png")
    if not os.path.exists(path):
        return jsonify({"error": "not generated yet"}), 404
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return jsonify({"image": f"data:image/png;base64,{data}"})

@bp.route("/api/dp_mechanisms")
def dp_mechanisms():
    """Return info about all 8 DP mechanisms for the privacy page."""
    return jsonify([
        {
            "id": "gaussian", "name": "Gaussian Mechanism", "type": "(ε, δ)-DP",
            "formula": "σ = √(2·ln(1.25/δ)) · Δf / ε",
            "used_for": "Face embeddings (128-dim vectors)",
            "noise_type": "Normal distribution",
            "real_world": "Apple Face ID, Google Photos face grouping",
            "epsilon": 1.0, "color": "#58a6ff"
        },
        {
            "id": "laplace", "name": "Laplace Mechanism", "type": "ε-DP",
            "formula": "b = Δf / ε",
            "used_for": "Income, transaction velocity (scalar features)",
            "noise_type": "Laplace distribution",
            "real_world": "US Census Bureau income statistics",
            "epsilon": 0.2, "color": "#bc8cff"
        },
        {
            "id": "rr", "name": "Randomized Response", "type": "Local ε-DP",
            "formula": "p_flip = 1 / (1 + e^ε)",
            "used_for": "PEP flag, loan defaults, sanctions (binary features)",
            "noise_type": "Bernoulli flip",
            "real_world": "Apple iOS telemetry, Warner (1965)",
            "epsilon": 0.2, "color": "#3fb950"
        },
        {
            "id": "exponential", "name": "Exponential Mechanism", "type": "ε-DP",
            "formula": "P(r) ∝ exp(ε·u(x,r) / 2Δu)",
            "used_for": "Country risk classification (categorical output)",
            "noise_type": "Utility-weighted sampling",
            "real_world": "DP recommendation systems, auction mechanisms",
            "epsilon": 0.2, "color": "#d29922"
        },
        {
            "id": "svt", "name": "Sparse Vector Technique", "type": "ε-DP",
            "formula": "Release only queries above noisy threshold T̃",
            "used_for": "AML transaction monitoring (threshold queries)",
            "noise_type": "Laplace on threshold + queries",
            "real_world": "Bank fraud detection, AML systems",
            "epsilon": 1.0, "color": "#f85149"
        },
        {
            "id": "rappor", "name": "RAPPOR", "type": "Local (ε, δ)-DP",
            "formula": "PRR + IRR on Bloom filter encoding",
            "used_for": "Credit score frequency estimation across population",
            "noise_type": "Two-stage Bernoulli",
            "real_world": "Google Chrome telemetry (2014), 1B+ users",
            "epsilon": 1.0, "color": "#e3b341"
        },
        {
            "id": "moments", "name": "Moments Accountant", "type": "Rényi DP tracking",
            "formula": "ε(δ) = min_α [RDP(α) + log(1/δ)/(α-1)]",
            "used_for": "Tight privacy budget tracking for DP-SGD training",
            "noise_type": "Analytical moment bounds",
            "real_world": "TensorFlow Privacy, Opacus (PyTorch)",
            "epsilon": None, "color": "#79c0ff"
        },
        {
            "id": "renyi", "name": "Rényi Differential Privacy", "type": "(α, ε)-RDP",
            "formula": "D_α(M(x) || M(x')) ≤ ε",
            "used_for": "Composition of multiple DP mechanisms",
            "noise_type": "Rényi divergence bound",
            "real_world": "Federated learning (Google Gboard, Apple Siri)",
            "epsilon": None, "color": "#56d364"
        },
    ])

_train_log   = []
_train_done  = False
_train_error = None


def _run_training():
    global _train_done, _train_error
    try:
        engine.initialise(progress_cb=lambda msg: _train_log.append(msg))
        _train_done = True
    except Exception as e:
        import traceback
        _train_error = traceback.format_exc()
        _train_log.append(f"error:{e}")
        print(f"[TRAINING ERROR]\n{_train_error}")

