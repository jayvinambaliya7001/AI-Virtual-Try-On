from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # AI-Virtual-Try-On/
PYTHON_BACKEND_DIR = BASE_DIR / "backend-python"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATABASE_DIR = BASE_DIR / "database"
LOGS_DIR = BASE_DIR / "logs"

load_dotenv(PYTHON_BACKEND_DIR / ".env")

for _dir in (MODELS_DIR, UPLOADS_DIR, OUTPUTS_DIR, DATABASE_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

NODE_BACKEND_URL = os.getenv("NODE_BACKEND_URL", "http://127.0.0.1:4000")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
if not WEBHOOK_SECRET:
    raise RuntimeError(
        "WEBHOOK_SECRET is required and missing. Configure it in backend-python/.env (never commit real secrets)."
    )
PYTHON_HOST = os.getenv("PYTHON_HOST", "127.0.0.1")
PYTHON_PORT = int(os.getenv("PYTHON_PORT", "8000"))

PIPELINE_STAGES = [
    "YOLOv8",
    "DWPose",
    "SCHP",
    "DensePose",
    "Leffa",
    "Real-ESRGAN",
    "GFPGAN",
    "OpenCV-Enhance",
    "Studio-Background",
]
