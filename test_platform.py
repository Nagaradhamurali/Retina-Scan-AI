"""
Quick diagnostic script to verify database, model loading, and routes.
"""
import sys
import os

print(f"Python version: {sys.version}")

try:
    import database
    print("Imported database. Initializing tables...")
    database.init_db()
    print("Database tables initialized successfully!")
except Exception as e:
    print(f"Database init failed: {e}")

try:
    import auth
    print("Auth module imported successfully.")
except Exception as e:
    print(f"Auth import failed: {e}")

try:
    import patients
    print("Patients module imported successfully.")
except Exception as e:
    print(f"Patients import failed: {e}")

try:
    import scans
    print("Scans module imported successfully.")
except Exception as e:
    print(f"Scans import failed: {e}")

try:
    import reports
    print("Reports module imported successfully.")
except Exception as e:
    print(f"Reports import failed: {e}")

try:
    import quality
    print("Quality module imported successfully.")
except Exception as e:
    print(f"Quality import failed: {e}")

try:
    import inference
    print("Inference module imported successfully.")
except Exception as e:
    print(f"Inference import failed: {e}")

try:
    import gradcam
    print("Gradcam module imported successfully.")
except Exception as e:
    print(f"Gradcam import failed: {e}")

try:
    import app
    print("Flask app module imported successfully!")
    with app.app.test_client() as client:
        res = client.get('/health')
        print(f"GET /health status: {res.status_code}, data: {res.get_json()}")
        res_login = client.get('/auth/login')
        print(f"GET /auth/login status: {res_login.status_code}")
except Exception as e:
    print(f"Flask app test failed: {e}")
    import traceback
    traceback.print_exc()

print("ALL TESTS COMPLETE")
