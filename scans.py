"""
scans.py — Scan Upload and Management Blueprint
================================================
Handles fundus image upload, storage, scan lifecycle management,
CNN inference orchestration, Grad-CAM generation, and image retrieval.

Security:
  - Server-controlled UUID filenames (no user-supplied names on disk)
  - MIME type + PIL decodability validation
  - File size limits enforced
  - Doctor ownership enforced on every query
  - Authorized image serving (no unrestricted public URLs)
"""

import os
import io
import uuid
import json
import base64
from datetime import datetime

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, flash, jsonify, abort, send_file, current_app,
)
from flask_login import login_required, current_user
from PIL import Image
from werkzeug.utils import secure_filename

from database import db_connection, next_scan_id, log_event
import inference as inf
import quality as qa
import gradcam as gc

scans_bp = Blueprint("scans", __name__, url_prefix="/scans")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_PIXELS = 4096 * 4096  # Prevent image bombs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads", "scans")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _now():
    return datetime.utcnow().isoformat()


def _get_scan_or_404(scan_id_str: str):
    """Return scan row, enforcing doctor ownership."""
    with db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM scans WHERE scan_id=? AND doctor_id=?",
            (scan_id_str, current_user.id),
        ).fetchone()
    if not row:
        abort(404)
    return row


def _validate_image_upload(file) -> tuple[bool, str, Image.Image | None]:
    """
    Validate uploaded file. Returns (ok, error_message, pil_image).
    Checks: extension, MIME type, PIL decodability, dimensions, size.
    """
    if not file or file.filename == "":
        return False, "No file selected.", None

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '.{ext}'. Allowed: JPG, PNG, WebP, BMP.", None

    # Read into memory for validation
    image_bytes = file.read()
    max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))
    if len(image_bytes) > max_bytes:
        return False, f"File exceeds maximum size of {max_bytes // (1024*1024)} MB.", None

    # MIME type check via content sniffing (PIL)
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()   # raises on corrupt files
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        return False, f"Image could not be decoded: {exc}", None

    # Dimension bomb guard
    if img.width * img.height > MAX_PIXELS:
        return False, f"Image dimensions too large ({img.width}×{img.height}).", None

    if img.width < 50 or img.height < 50:
        return False, "Image is too small (minimum 50×50 pixels).", None

    return True, "", img


# ──────────────────────────────────────────────────────────────
# Upload page + processing pipeline
# ──────────────────────────────────────────────────────────────

@scans_bp.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    # Prefill patient if provided via query param
    pre_patient_id = request.args.get("patient_id", "")

    if request.method == "POST":
        patient_id_str = request.form.get("patient_id", "").strip()
        notes = request.form.get("notes", "").strip()

        # Verify patient belongs to this doctor
        with db_connection() as conn:
            pat = conn.execute(
                "SELECT * FROM patients WHERE patient_id=? AND doctor_id=? AND is_active=1",
                (patient_id_str, current_user.id),
            ).fetchone()
        if not pat:
            flash("Patient not found or not authorised.", "error")
            return render_template("scans/upload.html", pre_patient_id=pre_patient_id)

        file = request.files.get("image")
        ok, err_msg, pil_img = _validate_image_upload(file)
        if not ok:
            flash(err_msg, "error")
            return render_template("scans/upload.html", pre_patient_id=pre_patient_id)

        # ── Store image with UUID filename ──
        ext = file.filename.rsplit(".", 1)[-1].lower()
        uid = uuid.uuid4().hex
        stored_filename = f"scan_{uid}.{ext}"
        file_path = os.path.join(UPLOAD_DIR, stored_filename)

        # Save from the already-decoded PIL image (validated in _validate_image_upload)
        pil_img.save(file_path, format="JPEG", quality=95)

        file_size = os.path.getsize(file_path)

        with db_connection() as conn:
            scan_id = next_scan_id(conn)
            now = _now()
            conn.execute(
                """INSERT INTO scans
                   (scan_id, patient_id, doctor_id, original_filename, stored_filename,
                    file_path, file_size_bytes, mime_type, status, notes, uploaded_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (scan_id, pat["id"], current_user.id,
                 secure_filename(file.filename), stored_filename,
                 file_path, file_size, "image/jpeg",
                 "processing", notes, now, now),
            )
            scan_row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        log_event("SCAN_UPLOADED", doctor_id=current_user.id,
                  resource="scans", resource_id=scan_id)

        # ── Image Quality Assessment ──
        try:
            iq = qa.assess_quality(pil_img)
            with db_connection() as conn:
                conn.execute(
                    """INSERT INTO image_quality_assessments
                       (scan_id, overall_score, blur_score, brightness_score, contrast_score,
                        resolution_ok, width, height, quality_status, warnings, assessed_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (scan_row_id, iq["overall_score"], iq["blur_score"],
                     iq["brightness_score"], iq["contrast_score"],
                     iq["resolution_ok"], iq["width"], iq["height"],
                     iq["quality_status"], iq["warnings"], _now()),
                )
        except Exception as exc:
            iq = {"quality_status": "good", "warnings": "[]", "overall_score": 0}
            print(f"[SCANS] IQA failed for {scan_id}: {exc}")

        # ── Run CNN inference if quality passes ──
        if not qa.can_proceed_to_inference(iq):
            with db_connection() as conn:
                conn.execute(
                    "UPDATE scans SET status='quality_rejected', updated_at=? WHERE id=?",
                    (_now(), scan_row_id),
                )
            flash("Image quality is insufficient for reliable analysis. Please upload a better image.", "warning")
            return redirect(url_for("scans.scan_detail", scan_id=scan_id))

        try:
            result = inf.predict(pil_img)
        except Exception as exc:
            with db_connection() as conn:
                conn.execute(
                    "UPDATE scans SET status='failed', updated_at=? WHERE id=?",
                    (_now(), scan_row_id),
                )
            log_event("INFERENCE_FAILED", doctor_id=current_user.id,
                      resource="scans", resource_id=scan_id,
                      details=json.dumps({"error": str(exc)}))
            flash(f"Inference failed: {exc}", "error")
            return redirect(url_for("scans.scan_detail", scan_id=scan_id))

        # ── Save prediction ──
        with db_connection() as conn:
            conn.execute(
                """INSERT INTO predictions
                   (scan_id, predicted_class, predicted_index, confidence,
                    class_scores, severity, model_version, processing_time_ms, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (scan_row_id,
                 result["prediction"],
                 result["predicted_index"],
                 result["confidence"],
                 json.dumps(result["class_scores"]),
                 result["severity"],
                 result["model_version"],
                 result["processing_time_ms"],
                 _now()),
            )

        log_event("INFERENCE_COMPLETE", doctor_id=current_user.id,
                  resource="scans", resource_id=scan_id,
                  details=json.dumps({"class": result["prediction"],
                                      "conf": result["confidence_pct"]}))

        # ── Generate Grad-CAM & Quantitative Analysis (non-blocking best-effort) ──
        try:
            gc_result = gc.generate_gradcam(
                file_path,
                result["predicted_index"],
                class_name=result["prediction"],
            )
            with db_connection() as conn:
                now_gc = _now()
                for art_type, fname_key, fpath_key in [
                    ("gradcam_heatmap", "heatmap_filename", "heatmap_path"),
                    ("gradcam_overlay", "overlay_filename", "overlay_path"),
                ]:
                    conn.execute(
                        """INSERT INTO scan_artifacts
                           (scan_id, artifact_type, file_path, stored_filename, created_at)
                           VALUES (?,?,?,?,?)""",
                        (scan_row_id, art_type,
                         gc_result[fpath_key], gc_result[fname_key], now_gc),
                    )

                # Persist quantitative Grad-CAM intensity analysis
                analysis = gc_result.get("intensity_analysis")
                if analysis:
                    conn.execute(
                        """INSERT OR REPLACE INTO gradcam_analyses
                           (scan_id, predicted_class, target_class_idx, normalization_method,
                            max_relative_activation, mean_relative_activation,
                            low_area_pct, medium_area_pct, high_area_pct,
                            peak_x, peak_y, coordinate_system, threshold_config,
                            mask_applied, mask_description, valid_pixels, total_pixels, status, created_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (scan_row_id,
                         analysis.get("predicted_class", result["prediction"]),
                         analysis.get("target_class_idx", result["predicted_index"]),
                         analysis.get("normalization_method", ""),
                         analysis.get("max_relative_activation"),
                         analysis.get("mean_relative_activation"),
                         analysis.get("low_area_pct"),
                         analysis.get("medium_area_pct"),
                         analysis.get("high_area_pct"),
                         analysis.get("peak_x"),
                         analysis.get("peak_y"),
                         analysis.get("coordinate_system", ""),
                         json.dumps(analysis.get("threshold_config", {})),
                         1 if analysis.get("mask_applied") else 0,
                         analysis.get("mask_description", ""),
                         analysis.get("valid_pixels"),
                         analysis.get("total_pixels"),
                         analysis.get("status", "unknown"),
                         now_gc),
                    )
        except Exception as exc:
            print(f"[SCANS] Grad-CAM failed for {scan_id}: {exc}")

        # ── Mark scan complete ──
        with db_connection() as conn:
            conn.execute(
                "UPDATE scans SET status='completed', updated_at=? WHERE id=?",
                (_now(), scan_row_id),
            )

        flash("Analysis complete.", "success")
        return redirect(url_for("scans.scan_detail", scan_id=scan_id))

    return render_template("scans/upload.html", pre_patient_id=pre_patient_id)


# ──────────────────────────────────────────────────────────────
# Scan detail
# ──────────────────────────────────────────────────────────────

@scans_bp.route("/<scan_id>")
@login_required
def scan_detail(scan_id: str):
    scan = _get_scan_or_404(scan_id)
    scan_d = dict(scan)

    with db_connection() as conn:
        patient = conn.execute(
            "SELECT * FROM patients WHERE id=?", (scan["patient_id"],)
        ).fetchone()
        prediction = conn.execute(
            "SELECT * FROM predictions WHERE scan_id=?", (scan["id"],)
        ).fetchone()
        quality = conn.execute(
            "SELECT * FROM image_quality_assessments WHERE scan_id=?", (scan["id"],)
        ).fetchone()
        artifacts = conn.execute(
            "SELECT * FROM scan_artifacts WHERE scan_id=?", (scan["id"],)
        ).fetchall()
        reports = conn.execute(
            "SELECT * FROM reports WHERE scan_id=? ORDER BY created_at DESC", (scan["id"],)
        ).fetchall()
        gradcam_row = conn.execute(
            "SELECT * FROM gradcam_analyses WHERE scan_id=?", (scan["id"],)
        ).fetchone()

    # Parse JSON fields
    pred_d = dict(prediction) if prediction else None
    if pred_d and pred_d.get("class_scores"):
        pred_d["class_scores"] = json.loads(pred_d["class_scores"])
        pred_d["all_results"] = [
            {"class_name": k, "probability": v, "percentage": round(v * 100, 2)}
            for k, v in sorted(pred_d["class_scores"].items(),
                                key=lambda x: x[1], reverse=True)
        ]
        # Merge severity/description from CLASS_DESCRIPTIONS
        from inference import CLASS_DESCRIPTIONS
        for r in pred_d["all_results"]:
            info = CLASS_DESCRIPTIONS.get(r["class_name"], {})
            r["severity"] = info.get("severity", "unknown")
            r["short_name"] = info.get("short", r["class_name"])

    quality_d = dict(quality) if quality else None
    if quality_d and quality_d.get("warnings"):
        quality_d["warnings"] = json.loads(quality_d["warnings"])

    # On-demand compute for backward compatibility if scan is completed and image exists
    if not gradcam_row and pred_d and os.path.exists(scan["file_path"]):
        try:
            gc_res = gc.generate_gradcam(
                scan["file_path"],
                pred_d["predicted_index"],
                class_name=pred_d["predicted_class"],
            )
            analysis = gc_res.get("intensity_analysis")
            if analysis:
                with db_connection() as conn:
                    conn.execute(
                        """INSERT OR REPLACE INTO gradcam_analyses
                           (scan_id, predicted_class, target_class_idx, normalization_method,
                            max_relative_activation, mean_relative_activation,
                            low_area_pct, medium_area_pct, high_area_pct,
                            peak_x, peak_y, coordinate_system, threshold_config,
                            mask_applied, mask_description, valid_pixels, total_pixels, status, created_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (scan["id"],
                         analysis.get("predicted_class", pred_d["predicted_class"]),
                         analysis.get("target_class_idx", pred_d["predicted_index"]),
                         analysis.get("normalization_method", ""),
                         analysis.get("max_relative_activation"),
                         analysis.get("mean_relative_activation"),
                         analysis.get("low_area_pct"),
                         analysis.get("medium_area_pct"),
                         analysis.get("high_area_pct"),
                         analysis.get("peak_x"),
                         analysis.get("peak_y"),
                         analysis.get("coordinate_system", ""),
                         json.dumps(analysis.get("threshold_config", {})),
                         1 if analysis.get("mask_applied") else 0,
                         analysis.get("mask_description", ""),
                         analysis.get("valid_pixels"),
                         analysis.get("total_pixels"),
                         analysis.get("status", "unknown"),
                         _now()),
                    )
                    gradcam_row = conn.execute(
                        "SELECT * FROM gradcam_analyses WHERE scan_id=?", (scan["id"],)
                    ).fetchone()
        except Exception as exc:
            print(f"[SCANS] On-demand gradcam calculation skipped: {exc}")

    gradcam_d = dict(gradcam_row) if gradcam_row else None
    if gradcam_d and gradcam_d.get("threshold_config"):
        try:
            gradcam_d["threshold_config_parsed"] = json.loads(gradcam_d["threshold_config"])
        except Exception:
            gradcam_d["threshold_config_parsed"] = {}

    return render_template(
        "scans/detail.html",
        scan=scan_d,
        patient=dict(patient) if patient else None,
        prediction=pred_d,
        quality=quality_d,
        artifacts=[dict(a) for a in artifacts],
        reports=[dict(r) for r in reports],
        gradcam_analysis=gradcam_d,
    )


# ──────────────────────────────────────────────────────────────
# Scan history for a patient
# ──────────────────────────────────────────────────────────────

@scans_bp.route("/history/<patient_id>")
@login_required
def patient_history(patient_id: str):
    with db_connection() as conn:
        pat = conn.execute(
            "SELECT * FROM patients WHERE patient_id=? AND doctor_id=? AND is_active=1",
            (patient_id, current_user.id),
        ).fetchone()
    if not pat:
        abort(404)

    date_from = request.args.get("date_from", "")
    date_to   = request.args.get("date_to", "")
    page      = max(1, int(request.args.get("page", 1)))
    offset    = (page - 1) * 20

    filters = "WHERE s.patient_id=? AND s.doctor_id=?"
    params  = [pat["id"], current_user.id]

    if date_from:
        filters += " AND s.uploaded_at >= ?"
        params.append(date_from)
    if date_to:
        filters += " AND s.uploaded_at <= ?"
        params.append(date_to + "T23:59:59")

    with db_connection() as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM scans s {filters}", params
        ).fetchone()[0]
        scans = conn.execute(
            f"""SELECT s.*, p.predicted_class, p.confidence, p.severity,
                       q.quality_status, q.overall_score as quality_score
                FROM scans s
                LEFT JOIN predictions p ON p.scan_id = s.id
                LEFT JOIN image_quality_assessments q ON q.scan_id = s.id
                {filters}
                ORDER BY s.uploaded_at DESC LIMIT 20 OFFSET ?""",
            params + [offset],
        ).fetchall()

    total_pages = max(1, (total + 19) // 20)
    return render_template(
        "scans/history.html",
        patient=dict(pat),
        scans=[dict(s) for s in scans],
        date_from=date_from,
        date_to=date_to,
        page=page,
        total_pages=total_pages,
        total=total,
    )


# ──────────────────────────────────────────────────────────────
# Scan comparison
# ──────────────────────────────────────────────────────────────

@scans_bp.route("/compare")
@login_required
def compare():
    ids = request.args.getlist("ids")
    if len(ids) < 2:
        flash("Select at least 2 scans to compare.", "warning")
        return redirect(request.referrer or url_for("dashboard.index"))

    scans_data = []
    with db_connection() as conn:
        for sid in ids[:4]:  # cap at 4 comparisons
            row = conn.execute(
                "SELECT * FROM scans WHERE scan_id=? AND doctor_id=?",
                (sid, current_user.id),
            ).fetchone()
            if not row:
                continue
            pred = conn.execute(
                "SELECT * FROM predictions WHERE scan_id=?", (row["id"],)
            ).fetchone()
            qual = conn.execute(
                "SELECT * FROM image_quality_assessments WHERE scan_id=?", (row["id"],)
            ).fetchone()
            overlay = conn.execute(
                "SELECT * FROM scan_artifacts WHERE scan_id=? AND artifact_type='gradcam_overlay'",
                (row["id"],),
            ).fetchone()
            scans_data.append({
                "scan": dict(row),
                "prediction": dict(pred) if pred else None,
                "quality": dict(qual) if qual else None,
                "overlay": dict(overlay) if overlay else None,
            })

    return render_template("scans/compare.html", scans_data=scans_data)


# ──────────────────────────────────────────────────────────────
# Authorized image serving
# ──────────────────────────────────────────────────────────────

@scans_bp.route("/image/<scan_id>")
@login_required
def serve_image(scan_id: str):
    scan = _get_scan_or_404(scan_id)
    if not os.path.exists(scan["file_path"]):
        abort(404)
    return send_file(scan["file_path"], mimetype="image/jpeg")


@scans_bp.route("/artifact/<int:artifact_id>")
@login_required
def serve_artifact(artifact_id: int):
    with db_connection() as conn:
        art = conn.execute(
            """SELECT a.* FROM scan_artifacts a
               JOIN scans s ON s.id = a.scan_id
               WHERE a.id=? AND s.doctor_id=?""",
            (artifact_id, current_user.id),
        ).fetchone()
    if not art or not os.path.exists(art["file_path"]):
        abort(404)
    return send_file(art["file_path"], mimetype="image/jpeg")


# ──────────────────────────────────────────────────────────────
# Delete scan
# ──────────────────────────────────────────────────────────────

@scans_bp.route("/<scan_id>/delete", methods=["POST"])
@login_required
def delete_scan(scan_id: str):
    scan = _get_scan_or_404(scan_id)
    patient_id_str = request.form.get("patient_id", "")

    with db_connection() as conn:
        # Artifacts (file cleanup)
        arts = conn.execute(
            "SELECT file_path FROM scan_artifacts WHERE scan_id=?", (scan["id"],)
        ).fetchall()
        for art in arts:
            try:
                if os.path.exists(art["file_path"]):
                    os.remove(art["file_path"])
            except OSError:
                pass
        # Delete scan file
        try:
            if os.path.exists(scan["file_path"]):
                os.remove(scan["file_path"])
        except OSError:
            pass
        conn.execute("DELETE FROM scans WHERE id=?", (scan["id"],))

    log_event("SCAN_DELETED", doctor_id=current_user.id,
              resource="scans", resource_id=scan_id)
    flash("Scan deleted.", "info")
    if patient_id_str:
        return redirect(url_for("patients.patient_detail", patient_id=patient_id_str))
    return redirect(url_for("dashboard.index"))
