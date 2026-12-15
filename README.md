# RetinaScan AI — Clinical Retinal Oncology Decision Support Platform

An integrated, doctor-facing clinical web platform for retinal fundus image analysis, cancer detection, explainable AI visualization, patient longitudinal tracking, and automated clinical reporting.

---

## 🌟 Key Capabilities

1. **AI-Powered Diagnostics**:
   - **Trained ResNet50 CNN** classifying Ultra-Widefield (UWF) and standard fundus images into **6 distinct diagnostic categories**:
     - *Choroidal Hemangioma (CH)* — Benign vascular lesion
     - *Choroidal Osteoma (CO)* — Benign ossifying choroidal tumor
     - *Normal* — Healthy fundus within normal limits
     - *Retinal Capillary Hemangioma (RCH)* — Vascular tumor often tied to VHL
     - *Retinoblastoma (RB)* — Pediatric malignant intraocular cancer
     - *Uveal Melanoma (UM)* — Primary adult intraocular malignancy
   - Preserved original architecture, class label order, and preprocessing pipeline.

2. **Explainable AI (Quantitative Grad-CAM Analysis)**:
   - True gradient-weighted class activation mapping targeting ResNet50's final residual block (`layer4`).
   - Generates high-resolution heatmaps and 50% alpha-blended overlays highlighting morphological features.
   - **Automated Retinal FOV Isolation**: Excludes dark unilluminated margins to prevent statistical distortion.
   - **Quantitative Activation Metrics**: Maximum relative activation, mean relative activation, three-tier area coverage (Low <33%, Medium 33-66%, High >=66%), and peak (X,Y) pixel coordinates.
   - Enforced medical safety boundaries: percentages represent relative model attention, not clinical severity.

3. **Multi-Factor Image Quality Assessment (IQA)**:
   - Evaluates incoming scans before clinical review:
     - **Blur Detection**: Laplacian variance sharpness scoring.
     - **Illumination & Contrast**: Mean luminance and standard deviation checks.
     - **Resolution & Aspect**: Safeguards against dimension bombs and pixelation.
   - Intelligent gating: Alerts clinicians if image degradation prevents reliable inference.

4. **Doctor & Patient Management**:
   - Secure physician authentication with session management and password hashing via `bcrypt`.
   - Longitudinal patient directory with search, filtering, and comprehensive scan history.
   - Doctor annotation, notes, and side-by-side comparative scan analysis.

5. **Automated Clinical Reporting**:
   - **ReportLab PDF Generation**: Generates publication-grade diagnostic PDF reports complete with patient history, scan metadata, class probability distributions, IQA breakdown, embedded Grad-CAM overlays, quantitative activation distribution table, and legal medical disclaimers.
   - **Structured CSV Export**: Tabular data exports with quantitative XAI metrics for institutional records and clinical audits.

6. **Enterprise Security & Audit Logging**:
   - Enforced doctor-patient ownership on all queries.
   - Rate limiting on authentication routes via `flask-limiter`.
   - Secure UUID-based file storage (preventing path traversal and filename exploitation).
   - Immutable security audit logs (`audit_logs` table) recording logins, uploads, inferences, and report downloads.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14)
- PyTorch & Torchvision
- Dependencies listed in `requirements.txt`

### 2. Environment Configuration
The application comes preconfigured with a local `.env` file:
```ini
SECRET_KEY=dev-secret-retinascan-changeme-in-production-abc123
DATABASE_PATH=retinascan.db
UPLOAD_FOLDER=uploads
MAX_UPLOAD_MB=16
RESET_TOKEN_EXPIRY_MINUTES=30
```

### 3. Run the Platform
Launch the Flask application:
```powershell
python app.py
```
By default, the server will start on:
👉 **`http://127.0.0.1:5000`**

### 4. Verification / Test Suites
Execute the automated test suites anytime:

```powershell
# 1. Quantitative Grad-CAM Unit & Integration Suite (13 tests)
python test_gradcam_quantitative.py

# 2. Full End-to-End Clinical Flow Test Suite (9 tests)
python test_e2e.py

# 3. Environment & Hardware Verification
python test_platform.py
```

### 5. Generate Comprehensive Technical Report (PDF)
Compile the publication-grade 13-section technical report manuscript:
```powershell
python generate_comprehensive_report.py
```
Outputs: `RetinaScan_AI_Comprehensive_Project_Report.pdf` (300+ KB, fully illustrated).

---

## 📁 Repository Structure

```text
├── app.py                  # Main Flask application entrypoint & error handlers
├── auth.py                 # Physician authentication, registration, session management
├── database.py             # SQLite WAL schema, connection manager, ID generators
├── patients.py             # Patient registry, search, creation, and detail views
├── scans.py                # Scan upload, processing pipeline, and comparison views
├── inference.py            # Singleton ResNet50 CNN inference engine
├── gradcam.py              # Grad-CAM PyTorch hook engine & overlay builder
├── quality.py              # Computer vision image quality assessment (IQA)
├── reports.py              # ReportLab PDF & structured CSV report generation
├── requirements.txt        # Python package dependencies
├── .env                    # Environment configuration
├── templates/              # Jinja2 HTML templates
│   ├── base.html           # Unified sidebar/topbar dark glassmorphism layout
│   ├── auth_base.html      # Authentication layout
│   ├── dashboard.html      # Physician dashboard with clinical KPIs
│   ├── auth/               # Login, registration, password reset templates
│   ├── patients/           # Patient list, registration form, and detail view
│   ├── scans/              # Scan upload, scan detail (XAI), comparison, history
│   ├── reports/            # Report preview templates
│   └── errors/             # 403, 404, 500 error pages
├── static/
│   ├── dashboard.css       # Clinical dark-mode glassmorphism styling
│   ├── dashboard.js        # Responsive UI interactions and form handlers
│   └── style.css           # Legacy style baseline
├── uploads/                # Managed storage (UUID controlled)
│   ├── scans/              # Uploaded fundus images
│   ├── artifacts/          # Generated Grad-CAM heatmaps and overlays
│   └── reports/            # Generated PDF and CSV reports
└── output/
    └── best_model.pth      # Trained ResNet50 model weights
```

---

## ⚖️ Clinical Disclaimer
RetinaScan AI is an investigational computer-aided decision-support tool. It is designed to assist clinical workflows and must not replace independent clinical judgment by a licensed ophthalmologist or ocular oncologist.
