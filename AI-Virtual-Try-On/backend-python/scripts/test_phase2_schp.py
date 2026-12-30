"""Phase 2 Verification: Test SCHP (Self-Correction-Human-Parsing) locally on GTX 1650."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics.utils import ASSETS

from app.config import OUTPUTS_DIR
from app.models.schp import run_schp


def main():
    sample_person = Path(ASSETS) / "zidane.jpg"
    if not sample_person.exists():
        sample_person = Path(ASSETS) / "bus.jpg"

    out_dir = OUTPUTS_DIR / "TEST-SCHP-001"
    result = run_schp(sample_person, out_dir)
    print("=== SCHP Result ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
