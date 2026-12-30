"""Phase 3 Verification: Test DWPose (YOLOX-L + DW-LL UCOCO 384) locally."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics.utils import ASSETS

from app.config import OUTPUTS_DIR
from app.models.dwpose import run_dwpose


def main():
    sample_person = Path(ASSETS) / "zidane.jpg"
    if not sample_person.exists():
        sample_person = Path(ASSETS) / "bus.jpg"

    out_dir = OUTPUTS_DIR / "TEST-DWPOSE-001"
    result = run_dwpose(sample_person, out_dir)
    print("=== DWPose Result ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
