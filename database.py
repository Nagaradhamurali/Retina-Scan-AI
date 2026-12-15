"""
database.py — SQLite Schema and Query Helpers
===============================================
Creates and manages all tables for the RetinaScan AI platform.

Schema:
  doctors                — Registered physicians
  patients               — Patient records (owned by a doctor)
  scans                  — Uploaded fundus image scan records
  predictions            — CNN inference results per scan
  image_quality_assessments — IQA metrics per scan
  scan_artifacts         — Grad-CAM / overlay file references
  reports                — Generated PDF / CSV report metadata
  password_reset_tokens  — Single-use password-reset tokens
  audit_logs             — Security-relevant event log
"""

import os
import sqlite3
import contextlib
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DB_PATH = os.environ.get("DATABASE_PATH", os.path.join(BASE_DIR, "retinascan.db"))


def get_db_path() -> str:
    return _DB_PATH


def get_connection() -> sqlite3.Connection:
    """Open a connection with row_factory and WAL mode for concurrency."""
    conn = sqlite3.connect(_DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextlib.contextmanager
def db_connection():
    """Context manager that auto-commits or rolls back."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ──────────────────────────────────────────────────────────────
# Schema DDL
# ──────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id     TEXT    UNIQUE NOT NULL,           -- e.g. DR-000001
    full_name     TEXT    NOT NULL,
    email         TEXT    UNIQUE NOT NULL,
    password_hash TEXT    NOT NULL,
    specialty     TEXT    DEFAULT '',
    hospital      TEXT    DEFAULT '',
    phone         TEXT    DEFAULT '',
    is_active     INTEGER DEFAULT 1,
    created_at    TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_doctors_email ON doctors(email);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS patients (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT    UNIQUE NOT NULL,           -- e.g. PT-000001
    doctor_id     INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    full_name     TEXT    NOT NULL,
    date_of_birth TEXT,                              -- ISO date YYYY-MM-DD
    gender        TEXT    CHECK(gender IN ('male','female','other','prefer_not_to_say')) DEFAULT 'prefer_not_to_say',
    contact_phone TEXT    DEFAULT '',
    contact_email TEXT    DEFAULT '',
    medical_notes TEXT    DEFAULT '',
    is_active     INTEGER DEFAULT 1,
    created_at    TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_patients_doctor ON patients(doctor_id);
CREATE INDEX IF NOT EXISTS idx_patients_name   ON patients(full_name);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS scans (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id       TEXT    UNIQUE NOT NULL,           -- e.g. SC-000001
    patient_id    INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    doctor_id     INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    original_filename TEXT NOT NULL,
    stored_filename   TEXT NOT NULL,                -- server-controlled UUID filename
    file_path     TEXT    NOT NULL,
    file_size_bytes INTEGER,
    mime_type     TEXT,
    status        TEXT    CHECK(status IN ('uploaded','processing','completed','failed','quality_rejected'))
                         DEFAULT 'uploaded',
    notes         TEXT    DEFAULT '',
    uploaded_at   TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scans_patient ON scans(patient_id);
CREATE INDEX IF NOT EXISTS idx_scans_doctor  ON scans(doctor_id);
CREATE INDEX IF NOT EXISTS idx_scans_status  ON scans(status);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id           INTEGER UNIQUE NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    predicted_class   TEXT    NOT NULL,
    predicted_index   INTEGER NOT NULL,
    confidence        REAL    NOT NULL,             -- 0.0–1.0
    class_scores      TEXT    NOT NULL,             -- JSON: {"ClassName": score, ...}
    severity          TEXT    NOT NULL,
    model_version     TEXT    DEFAULT 'resnet50_v1',
    processing_time_ms INTEGER,
    created_at        TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_scan ON predictions(scan_id);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS image_quality_assessments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id         INTEGER UNIQUE NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    overall_score   REAL    NOT NULL,               -- 0.0–100.0
    blur_score      REAL,                           -- Laplacian variance (higher=sharper)
    brightness_score REAL,                          -- Mean pixel intensity 0–255
    contrast_score  REAL,                           -- Std dev of pixel intensity
    resolution_ok   INTEGER DEFAULT 1,              -- 1/0 boolean
    width           INTEGER,
    height          INTEGER,
    quality_status  TEXT    CHECK(quality_status IN ('good','acceptable','poor','rejected')) DEFAULT 'good',
    warnings        TEXT    DEFAULT '',             -- JSON array of warning strings
    assessed_at     TEXT    NOT NULL
);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS scan_artifacts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id       INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    artifact_type TEXT    CHECK(artifact_type IN ('gradcam_heatmap','gradcam_overlay','other')) NOT NULL,
    file_path     TEXT    NOT NULL,
    stored_filename TEXT  NOT NULL,
    created_at    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_scan ON scan_artifacts(scan_id);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS reports (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id     TEXT    UNIQUE NOT NULL,           -- e.g. RP-000001
    scan_id       INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    doctor_id     INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    report_format TEXT    CHECK(report_format IN ('pdf','csv')) NOT NULL,
    file_path     TEXT    NOT NULL,
    stored_filename TEXT  NOT NULL,
    created_at    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reports_scan   ON reports(scan_id);
CREATE INDEX IF NOT EXISTS idx_reports_doctor ON reports(doctor_id);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS gradcam_analyses (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id                  INTEGER UNIQUE NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    predicted_class          TEXT NOT NULL,
    target_class_idx         INTEGER NOT NULL,
    normalization_method     TEXT NOT NULL,
    max_relative_activation REAL,
    mean_relative_activation REAL,
    low_area_pct             REAL,
    medium_area_pct          REAL,
    high_area_pct            REAL,
    peak_x                   INTEGER,
    peak_y                   INTEGER,
    coordinate_system        TEXT NOT NULL,
    threshold_config         TEXT NOT NULL,
    mask_applied             INTEGER DEFAULT 0,
    mask_description         TEXT DEFAULT '',
    valid_pixels             INTEGER,
    total_pixels             INTEGER,
    status                   TEXT NOT NULL,
    created_at               TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_gradcam_scan ON gradcam_analyses(scan_id);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id   INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    token_hash  TEXT    NOT NULL,                   -- bcrypt hash of the token
    expires_at  TEXT    NOT NULL,                   -- ISO datetime
    used        INTEGER DEFAULT 0,                  -- 1 = consumed
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prt_doctor ON password_reset_tokens(doctor_id);

-- ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS audit_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id   INTEGER REFERENCES doctors(id) ON DELETE SET NULL,
    event_type  TEXT    NOT NULL,
    resource    TEXT,
    resource_id TEXT,
    ip_address  TEXT,
    details     TEXT    DEFAULT '',                 -- JSON safe summary
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_doctor ON audit_logs(doctor_id);
CREATE INDEX IF NOT EXISTS idx_audit_event  ON audit_logs(event_type);
"""


def init_db() -> None:
    """Create all tables if they don't exist. Safe to call on every startup."""
    with db_connection() as conn:
        conn.executescript(_SCHEMA)
        # Safe backward-compatible migrations
        cols = [c[1] for c in conn.execute("PRAGMA table_info(gradcam_analyses)").fetchall()]
        if "valid_pixels" not in cols:
            conn.execute("ALTER TABLE gradcam_analyses ADD COLUMN valid_pixels INTEGER")
        if "total_pixels" not in cols:
            conn.execute("ALTER TABLE gradcam_analyses ADD COLUMN total_pixels INTEGER")
    print("[DB] Schema initialised.")


# ──────────────────────────────────────────────────────────────
# Sequence helpers — generate human-readable IDs
# ──────────────────────────────────────────────────────────────

def _next_id(conn: sqlite3.Connection, table: str, prefix: str, col: str | None = None) -> str:
    """Return the next unique sequential ID like 'SC-000013'.
    
    Extracts the highest numeric index from existing IDs to prevent unique constraint
    collisions when rows have been deleted or skipped.
    """
    if col is None:
        col = f"{table.rstrip('s')}_id" if table.endswith("s") else f"{table}_id"

    max_num = 0
    try:
        cursor = conn.execute(f"SELECT {col} FROM {table} WHERE {col} LIKE ?", (f"{prefix}-%",))
        for row in cursor.fetchall():
            val = row[col] if isinstance(row, sqlite3.Row) else row[0]
            if val and "-" in val:
                try:
                    num = int(val.split("-")[-1])
                    if num > max_num:
                        max_num = num
                except (ValueError, IndexError):
                    continue
    except Exception:
        pass

    next_num = max(max_num + 1, 1)

    # Strictly guarantee candidate does not already exist
    candidate = f"{prefix}-{next_num:06d}"
    while True:
        exists = conn.execute(f"SELECT 1 FROM {table} WHERE {col} = ?", (candidate,)).fetchone()
        if not exists:
            break
        next_num += 1
        candidate = f"{prefix}-{next_num:06d}"

    return candidate


def next_doctor_id(conn: sqlite3.Connection) -> str:
    return _next_id(conn, "doctors", "DR", "doctor_id")


def next_patient_id(conn: sqlite3.Connection) -> str:
    return _next_id(conn, "patients", "PT", "patient_id")


def next_scan_id(conn: sqlite3.Connection) -> str:
    return _next_id(conn, "scans", "SC", "scan_id")


def next_report_id(conn: sqlite3.Connection) -> str:
    return _next_id(conn, "reports", "RP", "report_id")


# ──────────────────────────────────────────────────────────────
# Audit logging helper
# ──────────────────────────────────────────────────────────────

def log_event(
    event_type: str,
    *,
    doctor_id: int | None = None,
    resource: str | None = None,
    resource_id: str | None = None,
    ip_address: str | None = None,
    details: str = "",
) -> None:
    """Append an audit record. Never raises — logging must not break requests."""
    try:
        with db_connection() as conn:
            conn.execute(
                """INSERT INTO audit_logs
                   (doctor_id, event_type, resource, resource_id, ip_address, details, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (doctor_id, event_type, resource, resource_id, ip_address, details,
                 datetime.utcnow().isoformat()),
            )
    except Exception as exc:
        print(f"[AUDIT] Failed to log event '{event_type}': {exc}")
