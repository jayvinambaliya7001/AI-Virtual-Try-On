"""Fast CPU-only garment category auto-detector (upper_body | lower_body | dresses).

Uses filename keyword hints + OpenCV foreground silhouette geometry (<30 ms, 0 MB VRAM).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

CATEGORY_LABELS = {
    "upper_body": "Upper Body (VITON-HD)",
    "lower_body": "Lower Body (DressCode)",
    "dresses": "Dresses (DressCode)",
}

_DRESS_KW = re.compile(
    r"\b(dress|dresses|gown|frock|maxi|midi|jumpsuit|romper|one[-_\s]?piece|kurti|anarkali|sundress|saree|sari|lehenga|kaftan|abayas?)\b",
    re.IGNORECASE,
)
_LOWER_KW = re.compile(
    r"\b(pant|pants|jean|jeans|trouser|trousers|short|shorts|skirt|skirts|legging|leggings|jogger|joggers|cargo|chino|chinos|denim|palazzo|salwar|pyjama|pajama|slack|slacks|bottom|bottoms|lower)\b",
    re.IGNORECASE,
)
_UPPER_KW = re.compile(
    r"\b(shirt|t[-_\s]?shirt|tee|top|tops|blouse|hoodie|jacket|coat|blazer|sweater|sweatshirt|pullover|cardigan|polo|kurta|vest|jersey|tunic|flannel|shacket|upper)\b",
    re.IGNORECASE,
)


def _foreground_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment garment foreground against estimated border background."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    border_pixels = np.concatenate(
        [
            lab[0:4, :, :].reshape(-1, 3),
            lab[max(0, h - 4) : h, :, :].reshape(-1, 3),
            lab[:, 0:4, :].reshape(-1, 3),
            lab[:, max(0, w - 4) : w, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_color, axis=2)
    dist_u8 = np.clip(dist * 2.5, 0, 255).astype(np.uint8)

    _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Also include anything distinctly far from background
    mask = np.where((dist > 14.0) | (mask > 0), 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    return mask


def _analyze_silhouette(mask: np.ndarray) -> Dict[str, float]:
    ys, xs = np.where(mask > 0)
    if len(xs) < 100:
        return {
            "aspect": 1.0,
            "top_width": 0.0,
            "mid_width": 0.0,
            "bot_width": 0.0,
            "leg_gap_ratio": 0.0,
            "fill_ratio": 0.0,
        }

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    crop = (mask[y0 : y1 + 1, x0 : x1 + 1] > 0).astype(np.float32)

    def _band_width(frac0: float, frac1: float) -> float:
        r0 = int(bh * frac0)
        r1 = max(r0 + 1, int(bh * frac1))
        band = crop[r0:r1, :]
        widths = []
        for row in band:
            idx = np.where(row > 0)[0]
            if len(idx) > 0:
                widths.append((idx[-1] - idx[0] + 1) / float(bw))
        return float(np.median(widths)) if widths else 0.0

    # Check bottom-center vertical split (pants/jeans/shorts have a clear gap between legs)
    lower = crop[int(bh * 0.52) : int(bh * 0.92), int(bw * 0.42) : max(int(bw * 0.42) + 1, int(bw * 0.58))]
    leg_gap_ratio = float(1.0 - lower.mean()) if lower.size > 0 else 0.0

    return {
        "aspect": bh / float(bw),
        "top_width": _band_width(0.08, 0.25),
        "mid_width": _band_width(0.42, 0.58),
        "bot_width": _band_width(0.78, 0.94),
        "leg_gap_ratio": leg_gap_ratio,
        "fill_ratio": float(crop.mean()),
    }


def detect_garment_category(
    image_path: Path,
    original_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify a garment image into upper_body, lower_body, or dresses."""
    name_hint = f"{original_filename or ''} {image_path.name}"

    if _DRESS_KW.search(name_hint):
        return {
            "category": "dresses",
            "label": CATEGORY_LABELS["dresses"],
            "confidence": 0.95,
            "reason": "filename_keyword",
        }
    if _LOWER_KW.search(name_hint):
        return {
            "category": "lower_body",
            "label": CATEGORY_LABELS["lower_body"],
            "confidence": 0.95,
            "reason": "filename_keyword",
        }
    if _UPPER_KW.search(name_hint):
        return {
            "category": "upper_body",
            "label": CATEGORY_LABELS["upper_body"],
            "confidence": 0.95,
            "reason": "filename_keyword",
        }

    # Silhouette geometry fallback (works on unnamed files like images.jpg / shopping.webp)
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((320, 320))
    rgb = np.array(img)
    mask = _foreground_mask(rgb)
    feats = _analyze_silhouette(mask)

    aspect = feats["aspect"]
    top_w = feats["top_width"]
    mid_w = feats["mid_width"]
    bot_w = feats["bot_width"]
    leg_gap = feats["leg_gap_ratio"]

    if aspect >= 1.65 and leg_gap < 0.30 and mid_w >= 0.40:
        cat, conf, reason = "dresses", 0.78, "tall_continuous_silhouette"
    elif leg_gap >= 0.45 and top_w < 0.82 and aspect >= 0.95:
        cat, conf, reason = "lower_body", 0.82, "split_leg_silhouette"
    elif bot_w > mid_w * 1.38 and top_w >= 0.35 and aspect >= 1.35:
        cat, conf, reason = "dresses", 0.72, "flared_bottom_silhouette"
    else:
        cat, conf, reason = "upper_body", 0.84, "upper_torso_silhouette"

    return {
        "category": cat,
        "label": CATEGORY_LABELS[cat],
        "confidence": conf,
        "reason": reason,
        "features": {k: round(v, 3) for k, v in feats.items()},
    }
