"""
inference.py — CNN Inference Engine
=====================================
Loads the trained ResNet50 checkpoint once at startup and exposes
a thread-safe predict() function.

Preserves:
  - Original model architecture exactly as in app.py / train_model.py
  - Original preprocessing pipeline (Resize(224) → ToTensor → Normalize ImageNet)
  - Original class-label order from checkpoint
  - Softmax applied on raw logits (matches training evaluation)
"""

import os
import json
import time
import threading
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")

IMG_SIZE = 224
MODEL_VERSION = "resnet50_v1"

# Human-readable class metadata (preserved from original app.py)
CLASS_DESCRIPTIONS = {
    "Choroidal Hemangioma (CH)": {
        "short": "CH",
        "description": "A benign vascular tumor of the choroid. It appears as a dome-shaped, orange-red lesion.",
        "severity": "benign",
    },
    "Choroidal Osteoma (CO)": {
        "short": "CO",
        "description": "A rare benign ossifying tumor of the choroid, typically found in young women.",
        "severity": "benign",
    },
    "Normal": {
        "short": "Normal",
        "description": "No tumorous abnormality detected. The fundus appears within normal limits.",
        "severity": "normal",
    },
    "Retinal Capillary Hemangioma (RCH)": {
        "short": "RCH",
        "description": "A vascular tumor of the retina, often associated with Von Hippel-Lindau disease.",
        "severity": "requires_monitoring",
    },
    "Retinoblastoma (RB)": {
        "short": "RB",
        "description": "A malignant intraocular cancer originating in the retina, most common in children.",
        "severity": "malignant",
    },
    "Uveal Melanoma (UM)": {
        "short": "UM",
        "description": "The most common primary intraocular malignancy in adults, arising from melanocytes.",
        "severity": "malignant",
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None
_class_names = None
_model_lock = threading.Lock()
_model_loaded = False
_model_error = None


def _build_model(num_classes: int) -> nn.Module:
    """Rebuild the exact architecture used during training."""
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )
    return model


def load_model() -> tuple[bool, str]:
    """
    Load the trained checkpoint into the global singleton.
    Returns (success, error_message).
    Safe to call multiple times — only loads once.
    """
    global _model, _class_names, _model_loaded, _model_error

    with _model_lock:
        if _model_loaded:
            return True, ""
        if not os.path.exists(MODEL_PATH):
            _model_error = f"Model weights not found at {MODEL_PATH}"
            print(f"[INFERENCE] ERROR: {_model_error}")
            return False, _model_error

        try:
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
            _class_names = checkpoint["class_names"]
            num_classes = checkpoint["num_classes"]

            model = _build_model(num_classes)
            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(DEVICE)
            model.eval()

            _model = model
            _model_loaded = True
            print(f"[INFERENCE] Model loaded — {num_classes} classes on {DEVICE}")
            print(f"[INFERENCE] Classes: {_class_names}")
            return True, ""

        except Exception as exc:
            _model_error = str(exc)
            print(f"[INFERENCE] Failed to load model: {exc}")
            return False, _model_error


def get_model():
    """Return the loaded model (or None if not loaded)."""
    return _model, _class_names


def get_transform():
    """Inference transform — must match val_transform in train_model.py."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def predict(image: Image.Image) -> dict:
    """
    Run inference on a PIL RGB image.

    Returns a dict with:
      prediction, predicted_index, confidence (0-1), severity,
      description, all_results (sorted by probability desc),
      model_version, processing_time_ms
    """
    if _model is None:
        ok, err = load_model()
        if not ok:
            raise RuntimeError(f"Model unavailable: {err}")

    transform = get_transform()
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = _model(img_tensor)           # raw logits
        probabilities = torch.softmax(outputs, dim=1)[0]
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    probs = probabilities.cpu().numpy()
    predicted_idx = int(probs.argmax())
    predicted_class = _class_names[predicted_idx]
    confidence = float(probs[predicted_idx])

    all_results = []
    class_scores = {}
    for i, name in enumerate(_class_names):
        info = CLASS_DESCRIPTIONS.get(name, {})
        score = float(probs[i])
        class_scores[name] = round(score, 6)
        all_results.append({
            "class_name": name,
            "short_name": info.get("short", name),
            "probability": score,
            "percentage": round(score * 100, 2),
            "description": info.get("description", ""),
            "severity": info.get("severity", "unknown"),
        })

    all_results.sort(key=lambda x: x["probability"], reverse=True)

    meta = CLASS_DESCRIPTIONS.get(predicted_class, {})
    return {
        "prediction": predicted_class,
        "predicted_index": predicted_idx,
        "confidence": confidence,           # 0.0–1.0 float
        "confidence_pct": round(confidence * 100, 2),
        "severity": meta.get("severity", "unknown"),
        "description": meta.get("description", ""),
        "all_results": all_results,
        "class_scores": class_scores,       # {name: prob} for DB storage
        "model_version": MODEL_VERSION,
        "processing_time_ms": elapsed_ms,
    }


def is_model_loaded() -> bool:
    return _model_loaded


def model_error() -> str:
    return _model_error or ""
