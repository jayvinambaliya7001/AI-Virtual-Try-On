"""Phase 4 Verification: Test DensePose (Detectron2 R_50_FPN_s1x) locally on GTX 1650."""
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics.utils import ASSETS

from app.config import OUTPUTS_DIR
from app.models.densepose import run_densepose


def main():
    sample_person = Path(ASSETS) / "zidane.jpg"
    if not sample_person.exists():
        sample_person = Path(ASSETS) / "bus.jpg"

    out_dir = OUTPUTS_DIR / "TEST-DENSEPOSE-001"
    result = run_densepose(sample_person, out_dir)
    print("=== DensePose Result ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
