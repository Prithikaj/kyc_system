"""
Real Face Embedding Pipeline — Fast, no TensorFlow dependency.
Uses OpenCV HOG for embeddings (128-dim, real photo features).
DeepFace/FaceNet available as optional upgrade.
"""

import numpy as np
import cv2
import os
import base64
import io
from PIL import Image

# Use HOG by default — fast, no TF overhead
# Set USE_DEEPFACE=1 env var to enable DeepFace/FaceNet
USE_DEEPFACE = os.environ.get("USE_DEEPFACE", "0") == "1"

if USE_DEEPFACE:
    try:
        from deepface import DeepFace
        DEEPFACE_AVAILABLE = True
        print("[Face] DeepFace/FaceNet enabled")
    except Exception:
        DEEPFACE_AVAILABLE = False
        USE_DEEPFACE = False
        print("[Face] DeepFace import failed — using HOG")
else:
    DEEPFACE_AVAILABLE = False
    print("[Face] Using OpenCV HOG embeddings (fast)")

FACE_DIM = 128
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ── Image loading ──────────────────────────────────────────────────

def load_image_from_bytes(img_bytes: bytes) -> np.ndarray:
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    # Resize large images for speed
    h, w = img.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img

def load_image_from_base64(b64: str) -> np.ndarray:
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    return load_image_from_bytes(base64.b64decode(b64))

def load_image_from_path(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load: {path}")
    return img


# ── Face detection ─────────────────────────────────────────────────

def detect_and_crop_face(img_bgr: np.ndarray, target_size: int = 64) -> np.ndarray:
    """
    Detect face with Haar cascade (very lenient params).
    Falls back to using the full image center crop if no face found.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # improve contrast for detection

    cascade = cv2.CascadeClassifier(CASCADE_PATH)

    # Try progressively more lenient detection
    for (scale, neighbors, min_size) in [
        (1.1, 5, 60),
        (1.05, 3, 40),
        (1.03, 2, 30),
        (1.1, 1, 20),
    ]:
        faces = cascade.detectMultiScale(
            gray, scaleFactor=scale, minNeighbors=neighbors,
            minSize=(min_size, min_size)
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            pad = int(0.15 * max(w, h))
            x1 = max(0, x - pad); y1 = max(0, y - pad)
            x2 = min(img_bgr.shape[1], x + w + pad)
            y2 = min(img_bgr.shape[0], y + h + pad)
            crop = img_bgr[y1:y2, x1:x2]
            return cv2.resize(crop, (target_size, target_size)), True

    # Fallback: use center square of image
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2; x0 = (w - side) // 2
    crop = img_bgr[y0:y0+side, x0:x0+side]
    return cv2.resize(crop, (target_size, target_size)), False


# ── Quality scores ─────────────────────────────────────────────────

def compute_liveness_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = min(lap_var / 300.0, 1.0)
    texture = float(np.std(gray.astype(float)))
    texture_score = min(texture / 50.0, 1.0)
    return float(np.clip(0.6 * blur_score + 0.4 * texture_score, 0.1, 1.0))

def compute_doc_authenticity(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.mean() / 255.0
    sharpness = min(edge_density * 8, 1.0)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    color_var = float(np.std(hsv[:, :, 1]))
    color_score = min(color_var / 40.0, 1.0)
    return float(np.clip(0.5 * sharpness + 0.5 * color_score, 0.1, 1.0))


# ── Embedding extraction ───────────────────────────────────────────

def extract_embedding_hog(face_bgr: np.ndarray) -> np.ndarray:
    """HOG descriptor → 128-dim embedding. Fast, no deep learning needed."""
    face64 = cv2.resize(face_bgr, (64, 64))
    gray = cv2.cvtColor(face64, cv2.COLOR_BGR2GRAY)

    hog = cv2.HOGDescriptor(
        _winSize=(64, 64), _blockSize=(16, 16),
        _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9
    )
    descriptor = hog.compute(gray).flatten().astype(np.float32)

    # Fixed random projection to 128-dim (deterministic seed)
    rng = np.random.RandomState(42)
    proj = rng.randn(len(descriptor), FACE_DIM).astype(np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-8
    embedding = descriptor @ proj

    norm = np.linalg.norm(embedding)
    return (embedding / norm).astype(np.float32) if norm > 1e-8 else embedding


def extract_embedding_deepface(face_bgr: np.ndarray) -> np.ndarray:
    img_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    result = DeepFace.represent(
        img_path=img_rgb, model_name="Facenet",
        enforce_detection=False, detector_backend="skip",
    )
    emb = np.array(result[0]["embedding"], dtype=np.float32)
    if len(emb) != FACE_DIM:
        rng = np.random.RandomState(42)
        proj = rng.randn(len(emb), FACE_DIM).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-8
        emb = emb @ proj
    norm = np.linalg.norm(emb)
    return (emb / norm).astype(np.float32) if norm > 1e-8 else emb


# ── Public API ─────────────────────────────────────────────────────

class FaceEmbeddingExtractor:
    def __init__(self):
        self.backend = "DeepFace/Facenet" if USE_DEEPFACE else "OpenCV-HOG"

    def extract_from_image(self, img_bgr: np.ndarray) -> dict:
        try:
            face_crop, face_found = detect_and_crop_face(img_bgr)

            if USE_DEEPFACE and DEEPFACE_AVAILABLE:
                embedding = extract_embedding_deepface(face_crop)
            else:
                embedding = extract_embedding_hog(face_crop)

            liveness  = compute_liveness_score(face_crop)
            doc_auth  = compute_doc_authenticity(img_bgr)

            return {
                "embedding": embedding,
                "face_detected": face_found,   # True = Haar found face, False = used center crop
                "liveness_score": round(liveness, 4),
                "doc_authenticity_score": round(doc_auth, 4),
                "embedding_dim": FACE_DIM,
                "backend": self.backend,
            }
        except Exception as e:
            import traceback
            print(f"[FacePipeline ERROR] {e}\n{traceback.format_exc()}")
            return {
                "embedding": np.zeros(FACE_DIM, dtype=np.float32),
                "face_detected": False,
                "liveness_score": 0.5,
                "doc_authenticity_score": 0.5,
                "error": str(e),
            }

    def extract_from_bytes(self, img_bytes: bytes) -> dict:
        return self.extract_from_image(load_image_from_bytes(img_bytes))

    def extract_from_base64(self, b64: str) -> dict:
        return self.extract_from_image(load_image_from_base64(b64))

    def extract_from_path(self, path: str) -> dict:
        return self.extract_from_image(load_image_from_path(path))

    def compare_faces(self, emb1: np.ndarray, emb2: np.ndarray) -> dict:
        e1 = np.array(emb1); e2 = np.array(emb2)
        cos = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))
        return {
            "cosine_similarity": round(cos, 4),
            "match": bool(cos >= 0.6),
            "threshold": 0.6,
            "confidence": round(min(cos / 0.6, 1.0) * 100, 1),
        }


_extractor = None

def get_extractor() -> FaceEmbeddingExtractor:
    global _extractor
    if _extractor is None:
        _extractor = FaceEmbeddingExtractor()
    return _extractor
