import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidImageError(ValueError):
    """Raised when an uploaded or intermediate image is missing, unreadable, or invalid."""


class OutputValidationError(RuntimeError):
    """Raised when a model's output file is missing, empty, or corrupted."""


def validate_and_load_rgb(image_path: Path, max_side: int = 4096) -> Tuple[Image.Image, int, int]:
    """Validate an image file, normalize EXIF orientation, and return RGB PIL image + dimensions."""
    if not image_path.exists() or not image_path.is_file():
        raise InvalidImageError(f"Image file not found: {image_path}")
    if image_path.stat().st_size == 0:
        raise InvalidImageError(f"Image file is empty: {image_path}")

    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                if img.mode in ("RGBA", "LA", "PA"):
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    bg.paste(img, mask=img.split()[-1])
                    img = bg
                else:
                    img = img.convert("RGB")
            w, h = img.size
            if w < 32 or h < 32:
                raise InvalidImageError(f"Image dimensions too small ({w}x{h}) for {image_path.name}")
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                w, h = img.size
            return img.copy(), w, h
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Invalid or corrupted image '{image_path}': {exc}") from exc


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def verify_image_output(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise OutputValidationError(f"Expected image output missing or empty: {path}")
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as exc:
        raise OutputValidationError(f"Output image corrupted at {path}: {exc}") from exc


def verify_json_output(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        raise OutputValidationError(f"Expected JSON output missing or empty: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise OutputValidationError(f"Output JSON invalid at {path}: {exc}") from exc
