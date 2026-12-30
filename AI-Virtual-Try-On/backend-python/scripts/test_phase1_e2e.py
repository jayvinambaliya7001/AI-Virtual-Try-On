"""Phase 1 Verification: Verify PyTorch CUDA + YOLOv8 inference on a real person image."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from ultralytics.utils import ASSETS

from app.config import OUTPUTS_DIR
from app.model_manager import get_device_info
from app.models.yolo import run_yolov8


def main():
    print("=== PyTorch & CUDA Check ===")
    print("torch version:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("device info:", get_device_info())

    sample_person = Path(ASSETS) / "zidane.jpg"
    if not sample_person.exists():
        sample_person = Path(ASSETS) / "bus.jpg"
    print("Sample image:", sample_person)

    out_dir = OUTPUTS_DIR / "TEST-YOLO-001"
    result = run_yolov8(sample_person, out_dir)
    print("\n=== YOLOv8 Result ===")
    print(json.dumps(result, indent=2))

    json_data = json.loads((out_dir / "01_yolo_detection.json").read_text(encoding="utf-8"))
    print("\n=== Saved JSON Summary ===")
    print(f"Persons detected: {json_data['person_count']}")
    print(f"Primary bbox: {json_data['primary_bbox']}")
    print(f"Device used: {json_data['device']}")
    print(f"Duration: {json_data['duration_seconds']}s")


if __name__ == "__main__":
    main()
