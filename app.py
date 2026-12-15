"""
app.py — RetinaScan AI Platform
=================================
Main Flask application entry point.

Registers all blueprints:
  auth      — /auth/*      — Authentication
  dashboard — /            — Dashboard
  patients  — /patients/*  — Patient management
  scans     — /scans/*     — Scan upload & analysis
  reports   — /reports/*   — Report generation

Loads the CNN model once at startup.
"""

import os
import json
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, jsonify, redirect, url_for, request
from flask_login import login_required, current_user
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# ── Internal modules ──
from database import init_db, db_connection, log_event
import inference as inf

# ── Create app ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-me-in-production")
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", 16)) * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# ── Rate limiter ──
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per hour"],
    storage_uri="memory://",
)

# ── Auth setup ──
from auth import auth_bp, login_manager, Doctor
login_manager.init_app(app)
app.register_blueprint(auth_bp)

# ── Limit sensitive auth routes ──
limiter.limit("10 per minute")(auth_bp)

# ── Other blueprints ──
from patients import patients_bp
from scans import scans_bp
from reports import reports_bp

app.register_blueprint(patients_bp)
app.register_blueprint(scans_bp)
app.register_blueprint(reports_bp)

# ── Initialise DB ──
with app.app_context():
    init_db()

# ── Load CNN model at startup ──
with app.app_context():
    inf.load_model()


# ──────────────────────────────────────────────────────────────
# Dashboard Blueprint (inline — small enough to keep here)
# ──────────────────────────────────────────────────────────────

from flask import Blueprint
dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
@login_required
def index():
    with db_connection() as conn:
        total_patients = conn.execute(
            "SELECT COUNT(*) FROM patients WHERE doctor_id=? AND is_active=1",
            (current_user.id,)
        ).fetchone()[0]

        total_scans = conn.execute(
            "SELECT COUNT(*) FROM scans WHERE doctor_id=?",
            (current_user.id,)
        ).fetchone()[0]

        total_completed = conn.execute(
            "SELECT COUNT(*) FROM scans WHERE doctor_id=? AND status='completed'",
            (current_user.id,)
        ).fetchone()[0]

        total_malignant = conn.execute(
            """SELECT COUNT(*) FROM predictions p
               JOIN scans s ON s.id=p.scan_id
               WHERE s.doctor_id=? AND p.severity='malignant'""",
            (current_user.id,)
        ).fetchone()[0]

        recent_scans = conn.execute(
            """SELECT s.scan_id, s.uploaded_at, s.status,
                      pat.full_name, pat.patient_id,
                      p.predicted_class, p.confidence, p.severity,
                      q.quality_status
               FROM scans s
               JOIN patients pat ON pat.id = s.patient_id
               LEFT JOIN predictions p ON p.scan_id = s.id
               LEFT JOIN image_quality_assessments q ON q.scan_id = s.id
               WHERE s.doctor_id=?
               ORDER BY s.uploaded_at DESC LIMIT 5""",
            (current_user.id,)
        ).fetchall()

        recent_patients = conn.execute(
            """SELECT patient_id, full_name, created_at, gender,
                      (SELECT COUNT(*) FROM scans WHERE patient_id=patients.id) as scan_count
               FROM patients WHERE doctor_id=? AND is_active=1
               ORDER BY created_at DESC LIMIT 5""",
            (current_user.id,)
        ).fetchall()

    return render_template(
        "dashboard.html",
        total_patients=total_patients,
        total_scans=total_scans,
        total_completed=total_completed,
        total_malignant=total_malignant,
        recent_scans=[dict(r) for r in recent_scans],
        recent_patients=[dict(r) for r in recent_patients],
    )


@dashboard_bp.route("/profile")
@login_required
def profile():
    with db_connection() as conn:
        doctor = conn.execute(
            "SELECT * FROM doctors WHERE id=?", (current_user.id,)
        ).fetchone()
    return render_template("profile.html", doctor=dict(doctor) if doctor else {})


app.register_blueprint(dashboard_bp)


# ──────────────────────────────────────────────────────────────
# Legacy inference endpoint (preserved for backward compatibility)
# ──────────────────────────────────────────────────────────────

import io
import base64
from PIL import Image
from flask import request as flask_request

@app.route("/predict", methods=["POST"])
@login_required
def predict_legacy():
    """Original /predict endpoint — preserved for compatibility."""
    if not inf.is_model_loaded():
        return jsonify({"error": "Model not loaded."}), 500

    if "image" not in flask_request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = flask_request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        buffered = io.BytesIO()
        image_resized = image.copy()
        image_resized.thumbnail((400, 400))
        image_resized.save(buffered, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        result = inf.predict(image)
        result["image_preview"] = f"data:image/jpeg;base64,{img_b64}"
        # Map to legacy field names
        result["confidence"] = result["confidence_pct"]
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Failed to process image: {str(e)}"}), 500


# ──────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": inf.is_model_loaded(),
        "model_error": inf.model_error() or None,
        "device": str(inf.DEVICE),
    })


# ──────────────────────────────────────────────────────────────
# Error handlers
# ──────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return render_template("errors/404.html"), 404

@app.errorhandler(403)
def forbidden(e):
    return render_template("errors/403.html"), 403

@app.errorhandler(500)
def server_error(e):
    return render_template("errors/500.html"), 500

@app.errorhandler(413)
def too_large(e):
    from flask import jsonify
    return jsonify({"error": "File too large. Maximum upload size is 16 MB."}), 413


# ──────────────────────────────────────────────────────────────
# Context processors
# ──────────────────────────────────────────────────────────────

@app.context_processor
def inject_globals():
    return {
        "model_loaded": inf.is_model_loaded(),
        "current_year": datetime.utcnow().year,
    }


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  RetinaScan AI — Clinical Analysis Platform")
    print("=" * 60)
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000)
