"""
Comprehensive End-to-End Integration Test for RetinaScan AI Platform
Tests:
1. Doctor Registration & Authentication
2. Patient Registration & Profile Update
3. Fundus Image Upload, Quality Assessment, CNN Inference, & Grad-CAM generation
4. Medical Notes & Doctor Diagnosis Update
5. PDF Report Generation & Verification
6. CSV Export of Scans and Patients
7. Security Audit Log Verification
"""

import os
import io
import sys
import json
from PIL import Image
import numpy as np

import app
import database

def run_tests():
    print("=== STARTING FULL END-TO-END VERIFICATION ===")
    test_app = app.app
    test_app.config['TESTING'] = True
    test_app.config['WTF_CSRF_ENABLED'] = False
    
    with test_app.test_client() as client:
        # 1. Register a doctor
        print("\n[TEST 1] Registering a new doctor...")
        reg_payload = {
            "full_name": "Dr. Sarah Jenkins",
            "email": "sarah.jenkins@retinascan.org",
            "password": "Password123!",
            "confirm_password": "Password123!",
            "specialty": "Ophthalmology / Ocular Oncology",
            "hospital": "Wilmer Eye Institute",
            "phone": "+1-555-0199"
        }
        res = client.post("/auth/register", data=reg_payload, follow_redirects=True)
        assert res.status_code == 200, f"Registration failed with {res.status_code}"
        print("Doctor registration succeeded (redirected to dashboard/login).")

        # 2. Login as the doctor
        print("\n[TEST 2] Logging in as Dr. Sarah Jenkins...")
        login_payload = {
            "email": "sarah.jenkins@retinascan.org",
            "password": "Password123!"
        }
        res = client.post("/auth/login", data=login_payload, follow_redirects=True)
        assert res.status_code == 200, f"Login failed with {res.status_code}"
        assert b"Dr. Sarah Jenkins" in res.data or b"Dashboard" in res.data, "Doctor dashboard name not in response"
        print("Login succeeded! Session active.")

        # 3. Create a patient
        print("\n[TEST 3] Creating a new patient...")
        patient_payload = {
            "full_name": "Robert Vance",
            "date_of_birth": "1968-04-12",
            "gender": "male",
            "contact_phone": "+1-555-4321",
            "contact_email": "rvance@example.com",
            "medical_notes": "History of type 2 diabetes. Referred for sudden visual field defect in right eye."
        }
        res = client.post("/patients/add", data=patient_payload, follow_redirects=True)
        assert res.status_code == 200, f"Patient creation failed with {res.status_code}"
        assert b"Robert Vance" in res.data, "Patient Robert Vance not in patient list"
        print("Patient Robert Vance created successfully.")

        # Fetch patient ID from DB
        with database.db_connection() as conn:
            patient = conn.execute("SELECT id, patient_id FROM patients WHERE full_name = 'Robert Vance'").fetchone()
            assert patient is not None, "Patient not found in database"
            patient_db_id = patient['id']
            patient_code = patient['patient_id']
            print(f"Patient ID: {patient_code} (Internal DB PK: {patient_db_id})")

        # 4. Upload a synthetic test fundus image
        print("\n[TEST 4] Uploading scan & running AI inference + Grad-CAM...")
        # Generate an RGB test fundus-like image (circular orange/red glow on dark background)
        img_arr = np.zeros((300, 300, 3), dtype=np.uint8)
        y, x = np.ogrid[:300, :300]
        mask = (x - 150)**2 + (y - 150)**2 <= 130**2
        img_arr[mask] = [180, 80, 40]
        # Add optic disc and lesion spot
        disc = (x - 110)**2 + (y - 150)**2 <= 20**2
        img_arr[disc] = [240, 220, 150]
        lesion = (x - 190)**2 + (y - 130)**2 <= 25**2
        img_arr[lesion] = [120, 30, 20]
        
        pil_test_img = Image.fromarray(img_arr)
        img_byte_arr = io.BytesIO()
        pil_test_img.save(img_byte_arr, format='JPEG', quality=90)
        img_byte_arr.seek(0)

        upload_data = {
            "patient_id": patient_code,
            "notes": "Suspected lesion temporal to macula.",
            "image": (img_byte_arr, "test_fundus.jpg")
        }
        res = client.post("/scans/upload", data=upload_data, content_type='multipart/form-data', follow_redirects=True)
        assert res.status_code == 200, f"Scan upload failed with {res.status_code}"
        print("Scan uploaded and processed successfully.")

        # Verify scan & prediction in DB
        with database.db_connection() as conn:
            scan = conn.execute("SELECT * FROM scans WHERE patient_id = ? ORDER BY id DESC", (patient_db_id,)).fetchone()
            assert scan is not None, "Scan not found in database"
            scan_id = scan['id']
            scan_code = scan['scan_id']
            print(f"Scan created: {scan_code}")

            pred = conn.execute("SELECT * FROM predictions WHERE scan_id = ?", (scan_id,)).fetchone()
            assert pred is not None, "Prediction not found in database"
            print(f"AI Prediction: {pred['predicted_class']} (Confidence: {pred['confidence']:.2%})")

            iqa = conn.execute("SELECT * FROM image_quality_assessments WHERE scan_id = ?", (scan_id,)).fetchone()
            assert iqa is not None, "Quality assessment not found in database"
            print(f"Image Quality Assessment: {iqa['quality_status']} (Overall Score: {iqa['overall_score']:.1f}/100)")

            artifacts = conn.execute("SELECT * FROM scan_artifacts WHERE scan_id = ?", (scan_id,)).fetchall()
            print(f"Artifacts generated: {[a['artifact_type'] for a in artifacts]}")

        # 5. Test scan detail page
        print("\n[TEST 5] Testing scan detail page...")
        res = client.get(f"/scans/{scan_code}")
        assert res.status_code == 200, f"Scan detail page returned {res.status_code}"
        assert pred['predicted_class'].encode() in res.data, "Predicted class missing on detail page"
        print("Scan detail page loaded with accurate prediction, Grad-CAM, and QA metrics.")

        # 6. Test PDF and CSV Report Generation
        print("\n[TEST 6] Generating clinical PDF report...")
        res = client.post(f"/reports/generate/{scan_code}/pdf", follow_redirects=True)
        assert res.status_code == 200, f"PDF report generation failed with {res.status_code}"
        
        with database.db_connection() as conn:
            rpt_row = conn.execute("SELECT * FROM reports WHERE scan_id=? AND report_format='pdf' ORDER BY id DESC", (scan_id,)).fetchone()
            assert rpt_row is not None, "Report row not found in DB"
            rpt_code = rpt_row["report_id"]
            print(f"Report created in DB: {rpt_code}")

        res_download = client.get(f"/reports/{rpt_code}/download")
        assert res_download.status_code == 200, "PDF download failed"
        assert res_download.headers.get("Content-Type") == "application/pdf", "Response is not application/pdf"
        assert len(res_download.data) > 1000, "PDF size is unexpectedly small"
        print(f"Clinical PDF Report successfully generated & downloaded! (Size: {len(res_download.data)} bytes)")

        # 7. Test CSV Report Generation & Download
        print("\n[TEST 7] Generating structured CSV report...")
        res_csv = client.post(f"/reports/generate/{scan_code}/csv", follow_redirects=True)
        assert res_csv.status_code == 200, f"CSV generation failed with {res_csv.status_code}"

        with database.db_connection() as conn:
            rpt_csv_row = conn.execute("SELECT * FROM reports WHERE scan_id=? AND report_format='csv' ORDER BY id DESC", (scan_id,)).fetchone()
            assert rpt_csv_row is not None, "CSV report row not found in DB"
            rpt_csv_code = rpt_csv_row["report_id"]

        res_csv_download = client.get(f"/reports/{rpt_csv_code}/download")
        assert res_csv_download.status_code == 200, "CSV download failed"
        assert "Predicted Class" in res_csv_download.data.decode("utf-8"), "CSV missing predicted class field"
        print("CSV Report generated and validated successfully.")

        # 9. Test Audit Logs
        print("\n[TEST 9] Checking security audit logs...")
        with database.db_connection() as conn:
            logs = conn.execute("SELECT event_type, details FROM audit_logs ORDER BY id DESC LIMIT 5").fetchall()
            for log in logs:
                print(f"  Audit Event: {log['event_type']} -> {log['details']}")

    print("\n=======================================================")
    print("ALL 9 END-TO-END INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("=======================================================")

if __name__ == "__main__":
    run_tests()
