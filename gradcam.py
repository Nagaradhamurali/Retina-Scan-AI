"""
gradcam.py — Grad-CAM Visualization and Quantitative Intensity Analysis
========================================================================
Generates Grad-CAM heatmaps, overlay images, and quantitative relative
activation distribution measurements for ResNet-50 UWF retinal fundus scans.

IMPORTANT MEDICAL DISCLAIMER:
  Grad-CAM values represent relative model activation for the selected prediction.
  They do NOT measure clinical severity, tumour size, percentage of retina affected,
  or diagnostic certainty.

References:
  Selvaraju et al., 2017 — "Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization"
"""

import os
import uuid
import numpy as np
import torch
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from inference import get_model, get_transform, DEVICE, IMG_SIZE

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads", "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────
# Central Threshold & Visualization Configuration
# ──────────────────────────────────────────────────────────────
GRADCAM_CONFIG = {
    "normalization_method": "min_max_relative_peak",
    "normalization_description": (
        "Min-Max peak normalization: H = (cam - cam_min) / (cam_max - cam_min + 1e-8) "
        "scaled strictly to [0.0, 1.0]. The maximum relative activation evaluates "
        "to 100.0% by definition when positive activation exists."
    ),
    "thresholds": {
        "low_cutoff": 0.33,
        "medium_cutoff": 0.66,
    },
    "bands": {
        "low": "normalized activation < 0.33",
        "medium": "0.33 <= normalized activation < 0.66",
        "high": "normalized activation >= 0.66",
    },
    "coordinate_system": (
        "Original image pixel coordinates (X: column from left [0..W-1], "
        "Y: row from top [0..H-1]; origin=(0,0) at top-left corner)"
    ),
    "disclaimer": (
        "Grad-CAM values represent relative model activation for the selected prediction. "
        "They do not measure clinical severity, tumour size, percentage of retina affected, "
        "or diagnostic certainty."
    ),
}


class GradCAM:
    """
    Grad-CAM implementation for a ResNet50 model.
    Target layer: model.layer4 (the final residual block).
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._hooks: list = []

    def _register_hooks(self):
        """Attach forward and backward hooks to layer4."""
        target_layer = self.model.layer4

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks = [
            target_layer.register_forward_hook(forward_hook),
            target_layer.register_full_backward_hook(backward_hook),
        ]

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def generate(self, img_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """
        Compute Grad-CAM heatmap for the given class index.

        Args:
            img_tensor: (1, 3, H, W) tensor, normalised.
            class_idx:  Target class index. Defaults to argmax (predicted class).

        Returns:
            heatmap: (H, W) numpy array, values in [0, 1].
            class_idx: target class index used.
        """
        self._register_hooks()
        self.model.eval()

        try:
            # Forward pass — gradients needed
            output = self.model(img_tensor)

            if class_idx is None:
                class_idx = output.argmax(dim=1).item()

            # Zero existing grads and backprop on target class score
            self.model.zero_grad()
            score = output[0, class_idx]
            score.backward()

            # Global-average-pool the gradients over spatial dims
            # gradients: (1, C, H, W)  activations: (1, C, H, W)
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = (weights * self.activations).sum(dim=1).squeeze(0)  # (H, W)
            cam = torch.relu(cam).cpu().numpy()

            # Normalise to [0, 1]
            if cam.max() > 0:
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

            return cam, class_idx

        finally:
            self._remove_hooks()


# ──────────────────────────────────────────────────────────────
# Heatmap Normalization & Validation
# ──────────────────────────────────────────────────────────────

def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """
    Validate and normalise a 2D Grad-CAM array to [0.0, 1.0] using Min-Max peak normalization.

    Processing:
      1. Validates array is a non-empty, 2D numpy array with finite elements.
      2. Enforces non-negativity via clipping at 0.0.
      3. Min-Max normalization: (H - min) / (max - min + 1e-8).
         If maximum <= 0 or all elements identical, returns all-zero array.
      4. Clamps strictly to [0.0, 1.0].

    Returns:
        float32 2D numpy array with values in [0.0, 1.0].
    """
    if not isinstance(heatmap, np.ndarray):
        raise ValueError("Heatmap must be a numpy ndarray.")
    if heatmap.size == 0:
        raise ValueError("Heatmap array is empty.")
    if heatmap.ndim != 2:
        raise ValueError(f"Heatmap must be a 2D array, received {heatmap.ndim}D array.")
    if not np.all(np.isfinite(heatmap)):
        raise ValueError("Heatmap contains NaN or infinite values.")

    # Rectify non-negative activation
    rectified = np.maximum(heatmap, 0.0).astype(np.float32)
    h_min = float(np.min(rectified))
    h_max = float(np.max(rectified))

    if h_max <= 0.0 or (h_max - h_min) < 1e-12:
        return np.zeros_like(rectified, dtype=np.float32)

    normalized = (rectified - h_min) / (h_max - h_min + 1e-8)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


# ──────────────────────────────────────────────────────────────
# Retinal Region Masking (Field of View Isolation)
# ──────────────────────────────────────────────────────────────

def generate_retinal_mask(image_input: np.ndarray | Image.Image) -> tuple[np.ndarray | None, bool, str]:
    """
    Detect the illuminated retinal Field-of-View (FOV) aperture in a fundus image,
    excluding unilluminated black border margins.

    Returns:
        (mask, is_applied, description):
          mask: 2D boolean array of shape (H, W) if reliably detected, else None.
          is_applied: bool indicating whether mask was applied.
          description: user-facing explanation of the mask status.
    """
    if isinstance(image_input, Image.Image):
        img_np = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        img_np = image_input
    else:
        return None, False, "Full heatmap (unmasked; invalid image input for mask generation)"

    if img_np.ndim != 3 or img_np.shape[2] < 3:
        return None, False, "Full heatmap (unmasked; image does not contain 3 color channels)"

    h, w, _ = img_np.shape
    total_pixels = h * w
    if total_pixels == 0:
        return None, False, "Full heatmap (unmasked; empty image)"

    try:
        # Standard luminance conversion (0.299 R + 0.587 G + 0.114 B)
        gray = (0.299 * img_np[:, :, 0] + 0.587 * img_np[:, :, 1] + 0.114 * img_np[:, :, 2]).astype(np.uint8)

        # Blur to filter camera sensor noise
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)

        # Segment illuminated tissue from dark background
        _, thresh = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)

        # Morphological closing to seal internal vessel shadow discontinuities
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

        # Connected component analysis to find the central FOV
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened)
        if num_labels <= 1:
            return None, False, "Full heatmap (unmasked; no distinct retinal FOV detected)"

        # Find largest foreground component
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = 1 + int(np.argmax(areas))
        largest_area = stats[largest_idx, cv2.CC_STAT_AREA]
        area_fraction = largest_area / total_pixels

        # Require that the detected FOV covers a realistic portion of a UWF image (15% to 98%)
        if 0.15 <= area_fraction <= 0.98:
            mask = (labels == largest_idx)
            # Fill small holes within the mask
            mask_uint8 = (mask * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(mask_uint8, contours, -1, 255, thickness=cv2.FILLED)
                mask = mask_uint8 > 0
            pct = area_fraction * 100.0
            return mask, True, f"Automated Retinal FOV Mask (covers {pct:.1f}% of image area; excludes dark borders)"
        else:
            return None, False, f"Full heatmap (unmasked; detected aperture covers {area_fraction*100:.1f}%, outside plausible 15%-98% FOV range)"
    except Exception as exc:
        return None, False, f"Full heatmap (unmasked; automated masking fallback: {exc})"


# ──────────────────────────────────────────────────────────────
# Quantitative Grad-CAM Intensity Analysis
# ──────────────────────────────────────────────────────────────

def analyze_gradcam_intensity(
    heatmap: np.ndarray,
    mask: np.ndarray | None = None,
    class_name: str = "Unknown",
    target_class_idx: int = -1,
    threshold_config: dict | None = None,
    mask_description: str | None = None,
    strict: bool = True,
) -> dict:
    """
    Compute quantitative relative activation metrics across the valid retinal area.

    Metrics calculated:
      - Maximum relative activation (%) = max(H_valid) * 100
      - Mean relative activation (%) = mean(H_valid) * 100
      - Low-activation area (%) = (pixels in low band / valid pixels) * 100
      - Medium-activation area (%) = (pixels in medium band / valid pixels) * 100
      - High-activation area (%) = (pixels in high band / valid pixels) * 100
      - Peak activation location: (X, Y) pixel coordinates in original image space

    IMPORTANT:
      These percentages reflect relative model focus/activation, NOT clinical tumour severity,
      tumour size, percentage of retina affected, or certainty of diagnosis.
    """
    # 1. Validation
    try:
        norm_h = normalize_heatmap(heatmap)
    except Exception as exc:
        if strict:
            raise
        return {
            "status": "invalid_array",
            "status_message": f"Heatmap validation failed: {exc}",
            "error": str(exc),
            "predicted_class": class_name,
            "target_class_idx": target_class_idx,
            "max_relative_activation": None,
            "mean_relative_activation": None,
            "low_area_pct": None,
            "medium_area_pct": None,
            "high_area_pct": None,
            "peak_x": None,
            "peak_y": None,
            "coordinate_system": GRADCAM_CONFIG["coordinate_system"],
            "disclaimer": GRADCAM_CONFIG["disclaimer"],
        }

    # 2. Thresholds
    thresholds = dict(GRADCAM_CONFIG["thresholds"])
    if threshold_config:
        thresholds.update(threshold_config)
    low_cutoff = float(thresholds["low_cutoff"])
    medium_cutoff = float(thresholds["medium_cutoff"])
    if not (0.0 <= low_cutoff < medium_cutoff <= 1.0):
        raise ValueError(f"Invalid threshold configuration: low_cutoff={low_cutoff}, medium_cutoff={medium_cutoff}")

    # 3. Mask Validation and Alignment
    if mask is not None:
        if not isinstance(mask, np.ndarray):
            raise ValueError("Mask must be a numpy ndarray.")
        if mask.shape != norm_h.shape:
            raise ValueError(f"Mask dimensions {mask.shape} do not match heatmap dimensions {norm_h.shape}.")
        valid_mask = mask.astype(bool)
        mask_applied = True
        mask_desc = mask_description or "Valid Retinal Field-of-View (FOV) mask applied"
    else:
        valid_mask = np.ones_like(norm_h, dtype=bool)
        mask_applied = False
        mask_desc = mask_description or "Full heatmap (unmasked; statistics cover full image area)"

    valid_pixel_count = int(np.count_nonzero(valid_mask))
    total_pixel_count = int(norm_h.size)

    # 4. Handle Empty Mask Edge Case
    if valid_pixel_count == 0:
        return {
            "status": "empty_mask",
            "status_message": "Retinal region mask contains zero valid pixels",
            "predicted_class": class_name,
            "target_class_idx": target_class_idx,
            "normalization_method": GRADCAM_CONFIG["normalization_description"],
            "threshold_config": thresholds,
            "max_relative_activation": 0.0,
            "mean_relative_activation": 0.0,
            "low_area_pct": 0.0,
            "medium_area_pct": 0.0,
            "high_area_pct": 0.0,
            "peak_x": None,
            "peak_y": None,
            "coordinate_system": GRADCAM_CONFIG["coordinate_system"],
            "mask_applied": mask_applied,
            "mask_description": mask_desc,
            "valid_pixels": 0,
            "total_pixels": total_pixel_count,
            "disclaimer": GRADCAM_CONFIG["disclaimer"],
        }

    # 5. Extract Valid Pixels & Normalize over valid region
    rectified_valid = np.maximum(heatmap[valid_mask], 0.0).astype(np.float32)
    v_max = float(np.max(rectified_valid))
    v_min = float(np.min(rectified_valid))

    # 6. Handle All-Zero / No Positive Activation Edge Case
    if v_max <= 0.0 or (v_max - v_min) < 1e-12:
        return {
            "status": "no_positive_activation",
            "status_message": "No positive activation",
            "predicted_class": class_name,
            "target_class_idx": target_class_idx,
            "normalization_method": GRADCAM_CONFIG["normalization_description"],
            "threshold_config": thresholds,
            "max_relative_activation": 0.0,
            "mean_relative_activation": 0.0,
            "low_area_pct": 0.0,
            "medium_area_pct": 0.0,
            "high_area_pct": 0.0,
            "peak_x": None,
            "peak_y": None,
            "coordinate_system": GRADCAM_CONFIG["coordinate_system"],
            "mask_applied": mask_applied,
            "mask_description": mask_desc,
            "valid_pixels": valid_pixel_count,
            "total_pixels": total_pixel_count,
            "disclaimer": GRADCAM_CONFIG["disclaimer"],
        }

    # Normalize activation strictly over the selected valid region
    h_valid = (rectified_valid - v_min) / (v_max - v_min + 1e-8)
    h_valid = np.clip(h_valid, 0.0, 1.0)
    max_h = float(np.max(h_valid))
    mean_h = float(np.mean(h_valid))

    # Threshold bands:
    # Low: < low_cutoff
    # Medium: low_cutoff <= val < medium_cutoff
    # High: >= medium_cutoff
    low_mask = (h_valid < low_cutoff)
    med_mask = (h_valid >= low_cutoff) & (h_valid < medium_cutoff)
    high_mask = (h_valid >= medium_cutoff)

    low_count = int(np.count_nonzero(low_mask))
    med_count = int(np.count_nonzero(med_mask))
    high_count = int(np.count_nonzero(high_mask))

    low_pct = (low_count / valid_pixel_count) * 100.0
    med_pct = (med_count / valid_pixel_count) * 100.0
    high_pct = (high_count / valid_pixel_count) * 100.0

    # Peak activation location strictly within valid region
    # Mask out invalid pixels by assigning them -1e9
    masked_cam = np.where(valid_mask, heatmap, -1e9)
    flat_max_idx = int(np.argmax(masked_cam))
    peak_y, peak_x = np.unravel_index(flat_max_idx, heatmap.shape)

    return {
        "status": "success",
        "status_message": "Quantitative intensity analysis complete",
        "predicted_class": class_name,
        "target_class_idx": target_class_idx,
        "normalization_method": GRADCAM_CONFIG["normalization_description"],
        "threshold_config": thresholds,
        "max_relative_activation": round(max_h * 100.0, 2),
        "mean_relative_activation": round(mean_h * 100.0, 2),
        "low_area_pct": round(low_pct, 2),
        "medium_area_pct": round(med_pct, 2),
        "high_area_pct": round(high_pct, 2),
        "low_pixels": low_count,
        "medium_pixels": med_count,
        "high_pixels": high_count,
        "peak_x": int(peak_x),
        "peak_y": int(peak_y),
        "coordinate_system": GRADCAM_CONFIG["coordinate_system"],
        "mask_applied": mask_applied,
        "mask_description": mask_desc,
        "valid_pixels": valid_pixel_count,
        "total_pixels": total_pixel_count,
        "disclaimer": GRADCAM_CONFIG["disclaimer"],
    }


# ──────────────────────────────────────────────────────────────
# Visualization Helpers
# ──────────────────────────────────────────────────────────────

def _cam_to_heatmap_rgb(cam: np.ndarray, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """Convert a (H, W) CAM float array [0, 1] to a (H, W, 3) uint8 RGB heatmap."""
    if target_size is not None and (cam.shape[1], cam.shape[0]) != target_size:
        cam_resized = cv2.resize(cam, (target_size[0], target_size[1]), interpolation=cv2.INTER_LINEAR)
    else:
        cam_resized = cam

    # Strictly clip to [0, 1]
    cam_clipped = np.clip(cam_resized, 0.0, 1.0)

    try:
        colormap = matplotlib.colormaps["jet"]
    except (AttributeError, KeyError):
        colormap = cm.get_cmap("jet")
    heatmap_rgba = colormap(cam_clipped)          # (H, W, 4) float [0,1]
    heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
    return heatmap_rgb


def _overlay(original_rgb: np.ndarray, heatmap_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend heatmap onto original image."""
    blended = (alpha * heatmap_rgb.astype(np.float32) +
               (1.0 - alpha) * original_rgb.astype(np.float32))
    return np.clip(blended, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────
# Pipeline Entry Point
# ──────────────────────────────────────────────────────────────

def generate_gradcam(
    image_path: str,
    predicted_idx: int,
    class_name: str | None = None,
    mask: np.ndarray | None = None,
    apply_retinal_mask: bool = True,
) -> dict:
    """
    Generate Grad-CAM heatmap, overlay, and quantitative activation analysis for a stored image.

    Args:
        image_path:         Absolute path to the stored fundus image.
        predicted_idx:      Target class index of the CNN prediction.
        class_name:         Optional human-readable name of the predicted class.
        mask:               Optional explicit binary mask for the retinal region.
        apply_retinal_mask: If True and mask is None, attempts automated FOV isolation.

    Returns:
        dict with keys:
          heatmap_path, overlay_path, heatmap_filename, overlay_filename,
          target_class_idx, target_class_name, intensity_analysis
    """
    model, class_names = get_model()
    if model is None:
        raise RuntimeError("Model not loaded. Cannot generate Grad-CAM.")

    if class_name is None and class_names and 0 <= predicted_idx < len(class_names):
        class_name = class_names[predicted_idx]
    elif class_name is None:
        class_name = f"Class {predicted_idx}"

    # Load original image
    original_pil = Image.open(image_path).convert("RGB")
    original_np  = np.array(original_pil)
    orig_w, orig_h = original_pil.size  # PIL: (width, height)

    # Prepare input tensor (requires_grad for backprop)
    transform = get_transform()
    img_tensor = transform(original_pil).unsqueeze(0).to(DEVICE)
    img_tensor.requires_grad_(True)

    # Run Grad-CAM hook generator
    cam_gen = GradCAM(model)
    raw_cam, used_idx = cam_gen.generate(img_tensor, class_idx=predicted_idx)

    # Resize raw CAM to original image dimensions with spatial alignment
    cam_resized = cv2.resize(raw_cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # Normalize heatmap using defined Min-Max peak normalization
    cam_normalized = normalize_heatmap(cam_resized)

    # Build heatmap RGB and overlay at full resolution from the EXACT normalized array
    heatmap_rgb = _cam_to_heatmap_rgb(cam_normalized)
    overlay_rgb  = _overlay(original_np, heatmap_rgb, alpha=0.45)

    # Retinal Field of View mask handling
    retinal_mask = mask
    mask_applied = False
    mask_desc = "Full heatmap (unmasked)"

    if retinal_mask is None and apply_retinal_mask:
        retinal_mask, mask_applied, mask_desc = generate_retinal_mask(original_np)
    elif retinal_mask is not None:
        mask_applied = True
        mask_desc = "User-provided or external retinal FOV mask"

    # Run Quantitative Grad-CAM Intensity Analysis on the EXACT same array
    intensity_analysis = analyze_gradcam_intensity(
        cam_normalized,
        mask=retinal_mask,
        class_name=class_name,
        target_class_idx=used_idx,
        mask_description=mask_desc,
        strict=False,
    )

    # Save artifact files with UUID names
    uid = uuid.uuid4().hex
    heatmap_filename = f"gradcam_heatmap_{uid}.jpg"
    overlay_filename  = f"gradcam_overlay_{uid}.jpg"
    heatmap_path = os.path.join(ARTIFACTS_DIR, heatmap_filename)
    overlay_path  = os.path.join(ARTIFACTS_DIR, overlay_filename)

    Image.fromarray(heatmap_rgb).save(heatmap_path, format="JPEG", quality=90)
    Image.fromarray(overlay_rgb).save(overlay_path,  format="JPEG", quality=90)

    return {
        "heatmap_path":       heatmap_path,
        "overlay_path":       overlay_path,
        "heatmap_filename":   heatmap_filename,
        "overlay_filename":   overlay_filename,
        "target_class_idx":   used_idx,
        "target_class_name":  class_name,
        "intensity_analysis": intensity_analysis,
    }
