"""
quality.py — Image Quality Assessment Module
==============================================
Evaluates uploaded retinal fundus images for technical suitability
before running CNN inference.

Metrics:
  - Blur (Laplacian variance — higher = sharper)
  - Brightness (mean pixel intensity)
  - Contrast (standard deviation of pixel intensity)
  - Resolution adequacy (minimum dimension check)
  - Image decodability

Thresholds are heuristic and should be treated as technical
screening indicators, not clinical acceptability criteria.

Quality Levels:
  good        — all checks pass
  acceptable  — minor warnings, inference proceeds
  poor        — significant warnings, doctor review recommended
  rejected    — critical failure, inference blocked
"""

import json
import numpy as np
from PIL import Image


# ──────────────────────────────────────────────────────────────
# Configurable thresholds
# ──────────────────────────────────────────────────────────────

THRESHOLDS = {
    # Laplacian variance thresholds
    "blur_reject":      30.0,    # Below this → rejected (very blurry)
    "blur_poor":        80.0,    # Below this → poor
    "blur_acceptable": 150.0,    # Below this → acceptable

    # Mean intensity thresholds (0–255)
    "brightness_low_reject":    20.0,
    "brightness_low_poor":      35.0,
    "brightness_low_acceptable": 50.0,
    "brightness_high_reject":  245.0,
    "brightness_high_poor":    230.0,

    # Contrast (std dev) thresholds
    "contrast_reject":     10.0,
    "contrast_poor":       20.0,
    "contrast_acceptable": 30.0,

    # Minimum image dimension (pixels)
    "min_dimension_reject":     100,
    "min_dimension_poor":       200,
}


# ──────────────────────────────────────────────────────────────
# Score weights for overall score
# ──────────────────────────────────────────────────────────────

WEIGHTS = {
    "blur":       0.45,
    "brightness": 0.25,
    "contrast":   0.20,
    "resolution": 0.10,
}


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute Laplacian variance as a blur metric."""
    try:
        import cv2
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())
    except ImportError:
        # Fallback without OpenCV: finite differences
        kernel_h = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
        g = gray.astype(np.float64)
        lap = (
            np.roll(g, -1, 0) + np.roll(g, 1, 0) +
            np.roll(g, -1, 1) + np.roll(g, 1, 1) - 4 * g
        )
        return float(lap.var())


def _score_blur(variance: float) -> tuple[float, str | None]:
    """Return (score 0-100, warning_message | None)."""
    t = THRESHOLDS
    if variance < t["blur_reject"]:
        return 0.0, "Image is severely blurry and unsuitable for analysis."
    if variance < t["blur_poor"]:
        score = 20.0 + 30.0 * (variance - t["blur_reject"]) / (t["blur_poor"] - t["blur_reject"])
        return score, "Image appears blurry. Consider re-capturing for better results."
    if variance < t["blur_acceptable"]:
        score = 50.0 + 30.0 * (variance - t["blur_poor"]) / (t["blur_acceptable"] - t["blur_poor"])
        return score, "Image sharpness is below optimal."
    return min(100.0, 80.0 + 20.0 * min(1.0, (variance - t["blur_acceptable"]) / 200.0)), None


def _score_brightness(mean_val: float) -> tuple[float, str | None]:
    t = THRESHOLDS
    if mean_val < t["brightness_low_reject"] or mean_val > t["brightness_high_reject"]:
        return 0.0, "Extreme brightness detected. Image is unsuitable for analysis."
    if mean_val < t["brightness_low_poor"] or mean_val > t["brightness_high_poor"]:
        return 25.0, "Insufficient or excessive illumination detected."
    if mean_val < t["brightness_low_acceptable"]:
        score = 25.0 + 50.0 * (mean_val - t["brightness_low_poor"]) / (t["brightness_low_acceptable"] - t["brightness_low_poor"])
        return score, "Image may be underexposed."
    return 100.0, None


def _score_contrast(std_val: float) -> tuple[float, str | None]:
    t = THRESHOLDS
    if std_val < t["contrast_reject"]:
        return 0.0, "Extremely low contrast. Image may be uniform or corrupted."
    if std_val < t["contrast_poor"]:
        return 25.0, "Low contrast detected. Image details may be unclear."
    if std_val < t["contrast_acceptable"]:
        score = 50.0 + 50.0 * (std_val - t["contrast_poor"]) / (t["contrast_acceptable"] - t["contrast_poor"])
        return score, "Contrast is below optimal."
    return 100.0, None


def _score_resolution(w: int, h: int) -> tuple[float, str | None]:
    min_dim = min(w, h)
    t = THRESHOLDS
    if min_dim < t["min_dimension_reject"]:
        return 0.0, f"Image resolution too low ({w}×{h}). Minimum dimension: {t['min_dimension_reject']}px."
    if min_dim < t["min_dimension_poor"]:
        return 40.0, f"Low resolution image ({w}×{h}). Results may be less reliable."
    return 100.0, None


def _determine_status(overall: float, warnings: list[str]) -> str:
    if overall < 20.0:
        return "rejected"
    if overall < 45.0:
        return "poor"
    if overall < 70.0:
        return "acceptable"
    return "good"


# ──────────────────────────────────────────────────────────────
# Main assessment function
# ──────────────────────────────────────────────────────────────

def assess_quality(image: Image.Image) -> dict:
    """
    Assess a PIL Image for quality.

    Returns a dict with:
      overall_score (0–100), blur_score, brightness_score,
      contrast_score, resolution_ok, width, height,
      quality_status ('good'|'acceptable'|'poor'|'rejected'),
      warnings (list of strings),
      component_scores (dict)
    """
    warnings = []

    try:
        w, h = image.size
        # Convert to grayscale numpy for metrics
        gray = np.array(image.convert("L"), dtype=np.uint8)
        mean_intensity = float(gray.mean())
        std_intensity  = float(gray.std())
        blur_variance  = _laplacian_variance(gray)
    except Exception as exc:
        return {
            "overall_score":   0.0,
            "blur_score":      0.0,
            "brightness_score": 0.0,
            "contrast_score":  0.0,
            "resolution_ok":   0,
            "width":           0,
            "height":          0,
            "quality_status":  "rejected",
            "warnings":        json.dumps([f"Failed to decode image: {exc}"]),
            "component_scores": {},
        }

    # Score each component
    blur_s, blur_w   = _score_blur(blur_variance)
    bright_s, bright_w = _score_brightness(mean_intensity)
    contrast_s, cont_w = _score_contrast(std_intensity)
    res_s, res_w     = _score_resolution(w, h)

    for msg in [blur_w, bright_w, cont_w, res_w]:
        if msg:
            warnings.append(msg)

    # Weighted overall score
    overall = (
        WEIGHTS["blur"]       * blur_s +
        WEIGHTS["brightness"] * bright_s +
        WEIGHTS["contrast"]   * contrast_s +
        WEIGHTS["resolution"] * res_s
    )
    overall = round(overall, 2)

    status = _determine_status(overall, warnings)
    resolution_ok = 1 if res_s > 0 else 0

    return {
        "overall_score":    overall,
        "blur_score":       round(blur_variance, 2),
        "brightness_score": round(mean_intensity, 2),
        "contrast_score":   round(std_intensity, 2),
        "resolution_ok":    resolution_ok,
        "width":            w,
        "height":           h,
        "quality_status":   status,
        "warnings":         json.dumps(warnings),
        "component_scores": {
            "blur":       round(blur_s, 1),
            "brightness": round(bright_s, 1),
            "contrast":   round(contrast_s, 1),
            "resolution": round(res_s, 1),
        },
    }


def can_proceed_to_inference(quality_result: dict) -> bool:
    """Return True if the image quality is sufficient for CNN inference.
    
    'good', 'acceptable', and 'poor' proceed to inference ('poor' generates clinical warnings).
    Only 'rejected' blocks CNN inference to prevent critical failure.
    """
    return quality_result.get("quality_status") in ("good", "acceptable", "poor")
