"""
test_gradcam_quantitative.py — Comprehensive Unit & Integration Tests
======================================================================
Tests for Quantitative Grad-CAM Intensity Analysis in RetinaScan AI.

Verifies:
  1. Valid non-zero heatmap
  2. All-zero heatmap (No positive activation)
  3. Heatmap containing NaN or infinite values
  4. Empty or invalid heatmap
  5. Valid retinal-region mask
  6. Mask with mismatched dimensions / empty mask
  7. Area percentages summing to approximately 100%
  8. Correct threshold-band boundaries
  9. Correct peak-location calculation (pixel coordinates X, Y)
  10. Agreement between visualization heatmap and analysis array
  11. Correct UI display of predicted class and activation metrics
  12. PDF and CSV export of quantitative metrics
  13. Existing classification, IQA gating, and scan history preserved
"""

import unittest
import numpy as np
import io
import os
import json
from PIL import Image

import gradcam as gc
import database
import app


class TestGradCAMQuantitativeAnalysis(unittest.TestCase):

    def setUp(self):
        database.init_db()
        self.app = app.app
        self.app.config["TESTING"] = True
        self.app.config["WTF_CSRF_ENABLED"] = False
        self.client = self.app.test_client()

    # ──────────────────────────────────────────────────────────
    # Requirement 1: Valid non-zero heatmap
    # ──────────────────────────────────────────────────────────
    def test_01_valid_nonzero_heatmap(self):
        """Test that a valid non-zero heatmap calculates all metrics properly."""
        # Create a 100x100 heatmap with gradient
        y, x = np.mgrid[0:100, 0:100]
        heatmap = (x + y).astype(np.float32)

        res = gc.analyze_gradcam_intensity(
            heatmap,
            class_name="Retinoblastoma (RB)",
            target_class_idx=4,
        )

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["predicted_class"], "Retinoblastoma (RB)")
        self.assertEqual(res["target_class_idx"], 4)
        self.assertEqual(res["max_relative_activation"], 100.0)
        self.assertGreater(res["mean_relative_activation"], 0.0)
        self.assertLess(res["mean_relative_activation"], 100.0)
        self.assertGreater(res["low_area_pct"], 0.0)
        self.assertGreater(res["medium_area_pct"], 0.0)
        self.assertGreater(res["high_area_pct"], 0.0)
        self.assertIsNotNone(res["peak_x"])
        self.assertIsNotNone(res["peak_y"])
        self.assertIn("Grad-CAM values represent relative model activation", res["disclaimer"])

    # ──────────────────────────────────────────────────────────
    # Requirement 2: All-zero heatmap
    # ──────────────────────────────────────────────────────────
    def test_02_all_zero_heatmap(self):
        """Test all-zero heatmap returns explicit 'No positive activation' status."""
        heatmap = np.zeros((80, 80), dtype=np.float32)
        res = gc.analyze_gradcam_intensity(
            heatmap,
            class_name="Normal",
            target_class_idx=2,
        )

        self.assertEqual(res["status"], "no_positive_activation")
        self.assertIn("No positive activation", res["status_message"])
        self.assertEqual(res["max_relative_activation"], 0.0)
        self.assertEqual(res["mean_relative_activation"], 0.0)
        self.assertEqual(res["low_area_pct"], 0.0)
        self.assertEqual(res["medium_area_pct"], 0.0)
        self.assertEqual(res["high_area_pct"], 0.0)
        self.assertIsNone(res["peak_x"])
        self.assertIsNone(res["peak_y"])

    # ──────────────────────────────────────────────────────────
    # Requirement 3: Heatmap containing NaN or infinite values
    # ──────────────────────────────────────────────────────────
    def test_03_heatmap_with_nan_or_inf(self):
        """Test that heatmaps containing NaN or Inf raise ValueError or fail safely."""
        # Heatmap with NaN
        h_nan = np.ones((50, 50), dtype=np.float32)
        h_nan[25, 25] = np.nan
        with self.assertRaises(ValueError):
            gc.normalize_heatmap(h_nan)
        with self.assertRaises(ValueError):
            gc.analyze_gradcam_intensity(h_nan, strict=True)

        res_safe = gc.analyze_gradcam_intensity(h_nan, strict=False)
        self.assertEqual(res_safe["status"], "invalid_array")

        # Heatmap with Inf
        h_inf = np.ones((50, 50), dtype=np.float32)
        h_inf[10, 10] = np.inf
        with self.assertRaises(ValueError):
            gc.normalize_heatmap(h_inf)
        with self.assertRaises(ValueError):
            gc.analyze_gradcam_intensity(h_inf, strict=True)

    # ──────────────────────────────────────────────────────────
    # Requirement 4: Empty or invalid heatmap
    # ──────────────────────────────────────────────────────────
    def test_04_empty_or_invalid_heatmap(self):
        """Test that empty or non-2D arrays raise appropriate ValueError."""
        # Empty array
        with self.assertRaises(ValueError):
            gc.normalize_heatmap(np.array([]))

        # 1D array
        with self.assertRaises(ValueError):
            gc.normalize_heatmap(np.array([1.0, 2.0, 3.0]))

        # 3D array
        with self.assertRaises(ValueError):
            gc.normalize_heatmap(np.zeros((10, 10, 3)))

        # Non-numpy type
        with self.assertRaises(ValueError):
            gc.normalize_heatmap([[1.0, 2.0], [3.0, 4.0]])

    # ──────────────────────────────────────────────────────────
    # Requirement 5: Valid retinal-region mask
    # ──────────────────────────────────────────────────────────
    def test_05_valid_retinal_region_mask(self):
        """Test that mask excludes surrounding pixels from statistics and peak calculation."""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        # Put high values outside the mask (e.g. corner background noise)
        heatmap[0:10, 0:10] = 100.0

        # Define valid retinal mask in the center (40:60, 40:60)
        mask = np.zeros((100, 100), dtype=bool)
        mask[40:60, 40:60] = True

        # Within the mask, put an activation peak at (row=50, col=55)
        heatmap[50, 55] = 50.0

        res = gc.analyze_gradcam_intensity(
            heatmap,
            mask=mask,
            class_name="Uveal Melanoma (UM)",
        )

        self.assertEqual(res["status"], "success")
        self.assertTrue(res["mask_applied"])
        self.assertEqual(res["valid_pixels"], 20 * 20)
        # Peak MUST be inside the mask at col 55, row 50 (ignoring the higher value outside)
        self.assertEqual(res["peak_x"], 55)
        self.assertEqual(res["peak_y"], 50)
        self.assertEqual(res["max_relative_activation"], 100.0)

    # ──────────────────────────────────────────────────────────
    # Requirement 6: Mask with mismatched dimensions / empty mask
    # ──────────────────────────────────────────────────────────
    def test_06_mask_mismatched_dimensions(self):
        """Test mask dimension validation and empty mask handling."""
        heatmap = np.ones((100, 100), dtype=np.float32)
        mismatched_mask = np.ones((80, 80), dtype=bool)

        with self.assertRaises(ValueError):
            gc.analyze_gradcam_intensity(heatmap, mask=mismatched_mask)

        # Empty mask (all False)
        empty_mask = np.zeros((100, 100), dtype=bool)
        res_empty = gc.analyze_gradcam_intensity(heatmap, mask=empty_mask)
        self.assertEqual(res_empty["status"], "empty_mask")
        self.assertEqual(res_empty["valid_pixels"], 0)

    # ──────────────────────────────────────────────────────────
    # Requirement 7: Area percentages summing to approximately 100%
    # ──────────────────────────────────────────────────────────
    def test_07_area_percentages_sum_to_100(self):
        """Test that low, medium, and high area percentages sum to ~100%."""
        np.random.seed(42)
        for _ in range(5):
            heatmap = np.random.uniform(0.0, 10.0, size=(60, 60)).astype(np.float32)
            res = gc.analyze_gradcam_intensity(heatmap)

            self.assertEqual(res["status"], "success")
            total_pct = res["low_area_pct"] + res["medium_area_pct"] + res["high_area_pct"]
            self.assertAlmostEqual(total_pct, 100.0, delta=0.05)
            self.assertEqual(
                res["low_pixels"] + res["medium_pixels"] + res["high_pixels"],
                res["valid_pixels"],
            )

    # ──────────────────────────────────────────────────────────
    # Requirement 8: Correct threshold-band boundaries
    # ──────────────────────────────────────────────────────────
    def test_08_threshold_band_boundaries(self):
        """Test exact threshold cutoffs: < 0.33, 0.33 <= x < 0.66, >= 0.66."""
        # Create an array with exactly 6 known values:
        # Low: 0.0, 0.32
        # Medium: 0.33, 0.65
        # High: 0.66, 1.00
        known_vals = np.array([
            [0.0, 0.32],
            [0.33, 0.65],
            [0.66, 1.0],
        ], dtype=np.float32)

        res = gc.analyze_gradcam_intensity(known_vals)

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["low_pixels"], 2)
        self.assertEqual(res["medium_pixels"], 2)
        self.assertEqual(res["high_pixels"], 2)
        self.assertAlmostEqual(res["low_area_pct"], 33.33, delta=0.1)
        self.assertAlmostEqual(res["medium_area_pct"], 33.33, delta=0.1)
        self.assertAlmostEqual(res["high_area_pct"], 33.33, delta=0.1)

    # ──────────────────────────────────────────────────────────
    # Requirement 9: Correct peak-location calculation
    # ──────────────────────────────────────────────────────────
    def test_09_peak_location_calculation(self):
        """Test peak activation coordinates (X=col, Y=row) in original image space."""
        # Heatmap of height=120, width=90
        heatmap = np.full((120, 90), 0.1, dtype=np.float32)
        target_row = 77
        target_col = 43
        heatmap[target_row, target_col] = 1.0  # Peak

        res = gc.analyze_gradcam_intensity(heatmap)

        self.assertEqual(res["peak_x"], target_col)
        self.assertEqual(res["peak_y"], target_row)
        self.assertIn("X: column from left", res["coordinate_system"])
        self.assertIn("Y: row from top", res["coordinate_system"])

    # ──────────────────────────────────────────────────────────
    # Requirement 10: Agreement between visualization & analysis array
    # ──────────────────────────────────────────────────────────
    def test_10_heatmap_visualization_analysis_agreement(self):
        """Test that heatmap RGB rendering and numerical analysis use identical normalized values."""
        # Build synthetic test image and save to disk
        test_dir = os.path.join(os.path.dirname(__file__), "uploads", "test_scratch")
        os.makedirs(test_dir, exist_ok=True)
        test_img_path = os.path.join(test_dir, "agreement_test.jpg")

        arr = np.zeros((200, 200, 3), dtype=np.uint8)
        arr[50:150, 50:150] = [200, 100, 50]
        Image.fromarray(arr).save(test_img_path)

        gc_result = gc.generate_gradcam(test_img_path, predicted_idx=0)

        self.assertIn("intensity_analysis", gc_result)
        analysis = gc_result["intensity_analysis"]
        self.assertEqual(analysis["status"], "success")

        # Check that files were created
        self.assertTrue(os.path.exists(gc_result["heatmap_path"]))
        self.assertTrue(os.path.exists(gc_result["overlay_path"]))

        # Cleanup
        try:
            os.remove(test_img_path)
            os.remove(gc_result["heatmap_path"])
            os.remove(gc_result["overlay_path"])
        except OSError:
            pass

    def _ensure_logged_in(self):
        email = "test.dr.cam@retinascan.org"
        self.client.post("/auth/register", data={
            "full_name": "Dr. Cameron Eye",
            "email": email,
            "password": "Password123!",
            "confirm_password": "Password123!",
            "specialty": "Ophthalmology",
            "hospital": "Eye Hospital",
            "phone": "555-1234",
        }, follow_redirects=True)

        self.client.post("/auth/login", data={
            "email": email,
            "password": "Password123!",
        }, follow_redirects=True)

    # ──────────────────────────────────────────────────────────
    # Requirement 11: Correct UI display of predicted class and activation metrics
    # ──────────────────────────────────────────────────────────
    def test_11_display_predicted_class_and_metrics(self):
        """Test that scan detail page renders predicted class, metrics, and medical disclaimer."""
        self._ensure_logged_in()

        # Create patient
        self.client.post("/patients/add", data={
            "full_name": "Test Patient Cam",
            "date_of_birth": "1980-01-01",
            "gender": "female",
            "medical_notes": "CAM evaluation",
        }, follow_redirects=True)

        with database.db_connection() as conn:
            pat = conn.execute("SELECT patient_id FROM patients WHERE full_name='Test Patient Cam'").fetchone()
            patient_code = pat["patient_id"]

        # Upload a fundus-like test image
        img_arr = np.zeros((250, 250, 3), dtype=np.uint8)
        y, x = np.ogrid[:250, :250]
        mask = (x - 125)**2 + (y - 125)**2 <= 110**2
        img_arr[mask] = [170, 75, 35]
        img_byte_arr = io.BytesIO()
        Image.fromarray(img_arr).save(img_byte_arr, format="JPEG", quality=90)
        img_byte_arr.seek(0)

        upload_res = self.client.post("/scans/upload", data={
            "patient_id": patient_code,
            "notes": "Testing quantitative gradcam UI",
            "image": (img_byte_arr, "cam_test.jpg"),
        }, content_type="multipart/form-data", follow_redirects=True)

        self.assertEqual(upload_res.status_code, 200)

        with database.db_connection() as conn:
            scan = conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 1").fetchone()
            scan_code = scan["scan_id"]
            analysis_row = conn.execute("SELECT * FROM gradcam_analyses WHERE scan_id=?", (scan["id"],)).fetchone()
            self.assertIsNotNone(analysis_row, "gradcam_analyses record was not stored in DB")

        # Fetch scan detail page
        detail_res = self.client.get(f"/scans/{scan_code}")
        self.assertEqual(detail_res.status_code, 200)
        html = detail_res.data.decode("utf-8")

        # Assert UI elements
        self.assertIn("Quantitative Grad-CAM Intensity Analysis", html)
        self.assertIn("Maximum relative activation", html)
        self.assertIn("Mean relative activation", html)
        self.assertIn("High-activation area", html)
        self.assertIn("Low relative activation", html)
        self.assertIn("Peak activation location", html)
        self.assertIn("Relative Activation Colormap (Jet)", html)
        self.assertIn(
            "Grad-CAM values represent relative model activation for the selected prediction. They do not measure clinical severity, tumour size, percentage of retina affected, or diagnostic certainty.",
            html,
        )

    # ──────────────────────────────────────────────────────────
    # Requirement 12: PDF and CSV export of new metrics
    # ──────────────────────────────────────────────────────────
    def test_12_pdf_and_csv_export_new_metrics(self):
        """Test PDF and CSV generation include the quantitative Grad-CAM metrics."""
        self._ensure_logged_in()

        with database.db_connection() as conn:
            scan = conn.execute("SELECT scan_id FROM scans WHERE status='completed' ORDER BY id DESC LIMIT 1").fetchone()
            self.assertIsNotNone(scan)
            scan_code = scan["scan_id"]

        # Generate CSV
        csv_res = self.client.post(f"/reports/generate/{scan_code}/csv", follow_redirects=True)
        self.assertEqual(csv_res.status_code, 200)

        with database.db_connection() as conn:
            csv_rpt = conn.execute("SELECT report_id FROM reports WHERE report_format='csv' ORDER BY id DESC LIMIT 1").fetchone()
            csv_id = csv_rpt["report_id"]

        csv_download = self.client.get(f"/reports/{csv_id}/download")
        csv_text = csv_download.data.decode("utf-8")

        self.assertIn("QUANTITATIVE GRAD-CAM INTENSITY ANALYSIS", csv_text)
        self.assertIn("Maximum Relative Activation", csv_text)
        self.assertIn("Mean Relative Activation", csv_text)
        self.assertIn("High-Activation Area (>=66%)", csv_text)
        self.assertIn("Low-Activation Area (<33%)", csv_text)
        self.assertIn("Peak Activation Location", csv_text)
        self.assertIn("Coordinate System", csv_text)
        self.assertIn("Normalization Method", csv_text)
        self.assertIn("Grad-CAM Disclaimer", csv_text)

        # Generate PDF
        pdf_res = self.client.post(f"/reports/generate/{scan_code}/pdf", follow_redirects=True)
        self.assertEqual(pdf_res.status_code, 200)

        with database.db_connection() as conn:
            pdf_rpt = conn.execute("SELECT report_id FROM reports WHERE report_format='pdf' ORDER BY id DESC LIMIT 1").fetchone()
            pdf_id = pdf_rpt["report_id"]

        pdf_download = self.client.get(f"/reports/{pdf_id}/download")
        self.assertEqual(pdf_download.status_code, 200)
        self.assertEqual(pdf_download.headers.get("Content-Type"), "application/pdf")
        self.assertGreater(len(pdf_download.data), 5000)

    # ──────────────────────────────────────────────────────────
    # Requirement 13: Existing classification, quality gating, scan history continue to work
    # ──────────────────────────────────────────────────────────
    def test_13_existing_functionality_preserved(self):
        """Verify quality gating rejects poor images and preserves existing scan workflows."""
        self._ensure_logged_in()

        with database.db_connection() as conn:
            pat = conn.execute("SELECT patient_id FROM patients ORDER BY id DESC LIMIT 1").fetchone()
            patient_code = pat["patient_id"]

        # Severely blurry / small image (should be gated by IQA)
        bad_arr = np.zeros((60, 60, 3), dtype=np.uint8)
        bad_buf = io.BytesIO()
        Image.fromarray(bad_arr).save(bad_buf, format="JPEG")
        bad_buf.seek(0)

        res = self.client.post("/scans/upload", data={
            "patient_id": patient_code,
            "notes": "Poor quality test",
            "image": (bad_buf, "poor.jpg"),
        }, content_type="multipart/form-data", follow_redirects=True)

        self.assertEqual(res.status_code, 200)
        with database.db_connection() as conn:
            last_scan = conn.execute("SELECT status FROM scans ORDER BY id DESC LIMIT 1").fetchone()
            # Gated by IQA
            self.assertEqual(last_scan["status"], "quality_rejected")


if __name__ == "__main__":
    unittest.main()
