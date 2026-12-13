# ==================================================
# REGISTER EMPLOYEES — To Build face gallery
# ==================================================

from insightface.app import FaceAnalysis
import cv2
import numpy as np
import pickle
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# ── Setup ────────────────────────────────────────
EMPLOYEES_DIR = config.EMPLOYEES_PHOTOS_DIR
GALLERY_PATH  = config.GALLERY_PATH
os.makedirs(os.path.dirname(GALLERY_PATH), exist_ok=True)
os.makedirs(EMPLOYEES_DIR, exist_ok=True)

# ── Load model on GPU ─────────────────────────────
print("Loading face model on GPU...")
app = FaceAnalysis(
    name='buffalo_sc',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
app.prepare(ctx_id=0, det_size=(480, 480))
print("✅ Model ready\n")

gallery = {}

if not os.listdir(EMPLOYEES_DIR):
    print(f"⚠️  No employee folders found in '{EMPLOYEES_DIR}'")
    print("   Create folders like:")
    print("   data/employees/emp_001_john/  ← put photos here")
    print("   data/employees/emp_002_sara/")
    exit()

for employee_folder in sorted(os.listdir(EMPLOYEES_DIR)):
    folder_path = os.path.join(EMPLOYEES_DIR, employee_folder)
    if not os.path.isdir(folder_path):
        continue

    embeddings = []
    print(f"Processing: {employee_folder}")

    for photo_file in sorted(os.listdir(folder_path)):
        if not photo_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        photo_path = os.path.join(folder_path, photo_file)
        img = cv2.imread(photo_path)
        if img is None:
            print(f"  ⚠ Cannot read {photo_file}")
            continue

        # Resize if too large
        h, w = img.shape[:2]
        if max(h, w) > 1280:
            scale = 1280 / max(h, w)
            img = cv2.resize(img, (int(w*scale), int(h*scale)))

        faces = app.get(img)
        if not faces:
            print(f"  ⚠ No face detected in {photo_file}")
            continue

        # Use largest face if multiple found
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        embeddings.append(face.normed_embedding)
        print(f"  ✓ {photo_file}")

    if embeddings:
        gallery[employee_folder] = np.mean(embeddings, axis=0)
        print(f"  ✅ Registered — {len(embeddings)} photos used\n")
    else:
        print(f"  ❌ Could not register {employee_folder}\n")

with open(GALLERY_PATH, 'wb') as f:
    pickle.dump(gallery, f)

print(f"✅ Gallery saved: {len(gallery)} employees → {GALLERY_PATH}")
print("\nFolder structure used:")
for name in gallery:
    display = name.split("_", 2)[-1].replace("_", " ").title()
    print(f"  {name} → will show as '{display}'")