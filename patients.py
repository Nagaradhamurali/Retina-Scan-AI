"""
patients.py — Patient Management Blueprint
==========================================
Full CRUD for patient records with doctor-scoped access control,
pagination, and search.
"""

import json
import re
from datetime import datetime

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, flash, jsonify, abort,
)
from flask_login import login_required, current_user

from database import db_connection, next_patient_id, log_event

patients_bp = Blueprint("patients", __name__, url_prefix="/patients")

PAGE_SIZE = 15

def _now():
    return datetime.utcnow().isoformat()

def _validate_patient(form: dict) -> list[str]:
    errors = []
    name = form.get("full_name", "").strip()
    if not name or len(name) < 2:
        errors.append("Full name must be at least 2 characters.")
    dob = form.get("date_of_birth", "").strip()
    if dob:
        try:
            datetime.strptime(dob, "%Y-%m-%d")
        except ValueError:
            errors.append("Date of birth must be in YYYY-MM-DD format.")
    gender = form.get("gender", "")
    if gender and gender not in ("male", "female", "other", "prefer_not_to_say"):
        errors.append("Invalid gender value.")
    return errors


def _get_patient_or_404(patient_id_str: str):
    """Return patient row, enforcing doctor ownership."""
    with db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM patients WHERE patient_id=? AND doctor_id=? AND is_active=1",
            (patient_id_str, current_user.id),
        ).fetchone()
    if not row:
        abort(404)
    return row


# ──────────────────────────────────────────────────────────────
# List / Search
# ──────────────────────────────────────────────────────────────

@patients_bp.route("/", methods=["GET"])
@login_required
def list_patients():
    search = request.args.get("q", "").strip()
    page   = max(1, int(request.args.get("page", 1)))
    offset = (page - 1) * PAGE_SIZE

    with db_connection() as conn:
        if search:
            like = f"%{search}%"
            total = conn.execute(
                """SELECT COUNT(*) FROM patients
                   WHERE doctor_id=? AND is_active=1
                   AND (full_name LIKE ? OR patient_id LIKE ? OR contact_email LIKE ?)""",
                (current_user.id, like, like, like),
            ).fetchone()[0]
            rows = conn.execute(
                """SELECT p.*,
                          (SELECT COUNT(*) FROM scans s WHERE s.patient_id=p.id) as scan_count
                   FROM patients p
                   WHERE p.doctor_id=? AND p.is_active=1
                   AND (p.full_name LIKE ? OR p.patient_id LIKE ? OR p.contact_email LIKE ?)
                   ORDER BY p.created_at DESC
                   LIMIT ? OFFSET ?""",
                (current_user.id, like, like, like, PAGE_SIZE, offset),
            ).fetchall()
        else:
            total = conn.execute(
                "SELECT COUNT(*) FROM patients WHERE doctor_id=? AND is_active=1",
                (current_user.id,),
            ).fetchone()[0]
            rows = conn.execute(
                """SELECT p.*,
                          (SELECT COUNT(*) FROM scans s WHERE s.patient_id=p.id) as scan_count
                   FROM patients p
                   WHERE p.doctor_id=? AND p.is_active=1
                   ORDER BY p.created_at DESC
                   LIMIT ? OFFSET ?""",
                (current_user.id, PAGE_SIZE, offset),
            ).fetchall()

    total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    return render_template(
        "patients/list.html",
        patients=[dict(r) for r in rows],
        search=search,
        page=page,
        total_pages=total_pages,
        total=total,
    )


# ──────────────────────────────────────────────────────────────
# Add patient
# ──────────────────────────────────────────────────────────────

@patients_bp.route("/add", methods=["GET", "POST"])
@login_required
def add_patient():
    if request.method == "POST":
        form = request.form.to_dict()
        errors = _validate_patient(form)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("patients/form.html", action="add", form=form)

        with db_connection() as conn:
            pid = next_patient_id(conn)
            now = _now()
            conn.execute(
                """INSERT INTO patients
                   (patient_id, doctor_id, full_name, date_of_birth, gender,
                    contact_phone, contact_email, medical_notes, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (pid, current_user.id,
                 form.get("full_name", "").strip(),
                 form.get("date_of_birth", "").strip() or None,
                 form.get("gender", "prefer_not_to_say"),
                 form.get("contact_phone", "").strip(),
                 form.get("contact_email", "").strip(),
                 form.get("medical_notes", "").strip(),
                 now, now),
            )
        log_event("PATIENT_CREATED", doctor_id=current_user.id,
                  resource="patients", resource_id=pid)
        flash(f"Patient {pid} added successfully.", "success")
        return redirect(url_for("patients.list_patients"))

    return render_template("patients/form.html", action="add", form={})


# ──────────────────────────────────────────────────────────────
# View patient detail
# ──────────────────────────────────────────────────────────────

@patients_bp.route("/<patient_id>")
@login_required
def patient_detail(patient_id: str):
    row = _get_patient_or_404(patient_id)
    with db_connection() as conn:
        scans = conn.execute(
            """SELECT s.*, p.predicted_class, p.confidence, p.severity,
                      q.quality_status, q.overall_score as quality_score
               FROM scans s
               LEFT JOIN predictions p ON p.scan_id = s.id
               LEFT JOIN image_quality_assessments q ON q.scan_id = s.id
               WHERE s.patient_id=?
               ORDER BY s.uploaded_at DESC""",
            (row["id"],),
        ).fetchall()
    return render_template(
        "patients/detail.html",
        patient=dict(row),
        scans=[dict(s) for s in scans],
    )


# ──────────────────────────────────────────────────────────────
# Edit patient
# ──────────────────────────────────────────────────────────────

@patients_bp.route("/<patient_id>/edit", methods=["GET", "POST"])
@login_required
def edit_patient(patient_id: str):
    row = _get_patient_or_404(patient_id)

    if request.method == "POST":
        form = request.form.to_dict()
        errors = _validate_patient(form)
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("patients/form.html", action="edit",
                                   form=form, patient=dict(row))

        with db_connection() as conn:
            conn.execute(
                """UPDATE patients SET
                   full_name=?, date_of_birth=?, gender=?,
                   contact_phone=?, contact_email=?, medical_notes=?, updated_at=?
                   WHERE id=? AND doctor_id=?""",
                (form.get("full_name", "").strip(),
                 form.get("date_of_birth", "").strip() or None,
                 form.get("gender", "prefer_not_to_say"),
                 form.get("contact_phone", "").strip(),
                 form.get("contact_email", "").strip(),
                 form.get("medical_notes", "").strip(),
                 _now(), row["id"], current_user.id),
            )
        log_event("PATIENT_UPDATED", doctor_id=current_user.id,
                  resource="patients", resource_id=patient_id)
        flash("Patient record updated.", "success")
        return redirect(url_for("patients.patient_detail", patient_id=patient_id))

    return render_template("patients/form.html", action="edit",
                           form=dict(row), patient=dict(row))


# ──────────────────────────────────────────────────────────────
# Delete patient (soft delete)
# ──────────────────────────────────────────────────────────────

@patients_bp.route("/<patient_id>/delete", methods=["POST"])
@login_required
def delete_patient(patient_id: str):
    row = _get_patient_or_404(patient_id)
    with db_connection() as conn:
        conn.execute(
            "UPDATE patients SET is_active=0, updated_at=? WHERE id=? AND doctor_id=?",
            (_now(), row["id"], current_user.id),
        )
    log_event("PATIENT_DELETED", doctor_id=current_user.id,
              resource="patients", resource_id=patient_id)
    flash("Patient record removed.", "info")
    return redirect(url_for("patients.list_patients"))


# ──────────────────────────────────────────────────────────────
# API: Search (JSON, used by scan-upload select)
# ──────────────────────────────────────────────────────────────

@patients_bp.route("/api/search")
@login_required
def api_search():
    q = request.args.get("q", "").strip()
    if len(q) < 2:
        return jsonify([])
    like = f"%{q}%"
    with db_connection() as conn:
        rows = conn.execute(
            """SELECT patient_id, full_name, date_of_birth, gender
               FROM patients
               WHERE doctor_id=? AND is_active=1
               AND (full_name LIKE ? OR patient_id LIKE ?)
               ORDER BY full_name LIMIT 10""",
            (current_user.id, like, like),
        ).fetchall()
    return jsonify([dict(r) for r in rows])
