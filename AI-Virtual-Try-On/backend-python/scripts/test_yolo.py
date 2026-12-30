"""Phase 1 Verification Script: Test YOLOv8 person detection locally."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import OUTPUTS_DIR
from app.model_manager import get_device_info
from app.models.yolo import run_yolov8


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/test_yolo.py <path_to_person_image>")
        sys.exit(1)

    img_path = Path(sys.argv[1]).resolve()
    job_id = "TEST-YOLO-001"
    out_dir = OUTPUTS_DIR / job_id

    print("Device info:", get_device_info())
    result = run_yolov8(img_path, out_dir)
    print("YOLOv8 result:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
