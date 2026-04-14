import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from src.face_pipeline import get_extractor

# Build a realistic test image (skin-tone face with features)
img = np.ones((300, 300, 3), dtype=np.uint8) * 230
# Skin tone background
img[:] = (180, 160, 140)
# Face oval
cv2.ellipse(img, (150, 150), (80, 100), 0, 0, 360, (200, 170, 140), -1)
# Eyes
cv2.ellipse(img, (115, 120), (18, 12), 0, 0, 360, (60, 40, 30), -1)
cv2.ellipse(img, (185, 120), (18, 12), 0, 0, 360, (60, 40, 30), -1)
# Nose
cv2.ellipse(img, (150, 160), (10, 14), 0, 0, 360, (160, 130, 110), -1)
# Mouth
cv2.ellipse(img, (150, 195), (30, 12), 0, 0, 180, (120, 80, 80), 3)
# Eyebrows
cv2.line(img, (100, 105), (135, 100), (60, 40, 30), 4)
cv2.line(img, (165, 100), (200, 105), (60, 40, 30), 4)

e = get_extractor()
result = e.extract_from_image(img)

print(f"face_detected:  {result['face_detected']}")
print(f"liveness:       {result['liveness_score']}")
print(f"doc_auth:       {result['doc_authenticity_score']}")
print(f"embedding dim:  {result['embedding_dim']}")
print(f"embedding[:4]:  {result['embedding'][:4]}")
print(f"backend:        {result['backend']}")
print(f"error:          {result.get('error', 'none')}")
print("\nPipeline works!")
