"""Leak-free final garment compositor for Leffa virtual try-on outputs.

Key guarantee:
  - alpha == 1.0 strictly INSIDE the garment replacement mask (ZERO original clothing bleed-back!)
  - alpha == 0.0 strictly OUTSIDE the feathered outer transition band (crisp face/hands/background!)
  - final = generated * alpha + original * (1 - alpha)
  - Never blurs the entire image and never overwrites raw Leffa output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def composite_garment_leak_free(
    generated_rgb: np.ndarray,
    original_rgb: np.ndarray,
    replacement_mask_u8: np.ndarray,
    feather_sigma: float = 3.0,
) -> np.ndarray:
    """Composite generated garment over original person with ZERO interior old-clothing leakage."""
    h, w = original_rgb.shape[:2]
    if generated_rgb.shape[:2] != (h, w):
        generated_rgb = cv2.resize(generated_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if replacement_mask_u8.shape[:2] != (h, w):
        replacement_mask_u8 = cv2.resize(replacement_mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    _, binary = cv2.threshold(replacement_mask_u8.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)

    # Build OUTWARD feathering alpha: interior stays strictly 1.0 so old clothing NEVER bleeds back in!
    sigma = max(1.0, float(feather_sigma))
    ksize = int(round(sigma * 4.0 + 1.0))
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(3, ksize)

    soft = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (ksize, ksize), sigma)
    # Re-pin every pixel strictly inside the binary replacement mask to 1.0
    alpha = np.where(binary > 0, 1.0, soft)
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]

    gen_f = generated_rgb.astype(np.float32)
    orig_f = original_rgb.astype(np.float32)
    final_np = gen_f * alpha + orig_f * (1.0 - alpha)
    return np.clip(final_np, 0, 255).astype(np.uint8)


def save_debug_comparison(
    original_person: Image.Image,
    raw_leffa: Image.Image,
    final_output: Image.Image,
    out_path: Path,
) -> Path:
    """Save side-by-side comparison PNG (Original | Raw Leffa | Final Composited)."""
    target_h = final_output.height
    def _fit(im: Image.Image) -> Image.Image:
        rgb = im.convert("RGB")
        if rgb.height == target_h:
            return rgb
        nw = max(1, int(round(rgb.width * (target_h / float(rgb.height)))))
        return rgb.resize((nw, target_h), Image.Resampling.LANCZOS)

    a, b, c = _fit(original_person), _fit(raw_leffa), _fit(final_output)
    canvas = Image.new("RGB", (a.width + b.width + c.width, target_h), (255, 255, 255))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width, 0))
    canvas.paste(c, (a.width + b.width, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG")
    return out_path


def measure_boundary_leakage_score(
    original_rgb: np.ndarray,
    final_rgb: np.ndarray,
    mask_u8: np.ndarray,
) -> dict:
    """Quantitative sanity check comparing color difference inside garment mask vs outside preservation."""
    _, binary = cv2.threshold(mask_u8.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
    inside = binary > 0
    outside = ~inside
    diff = np.abs(final_rgb.astype(np.float32) - original_rgb.astype(np.float32)).mean(axis=2)
    return {
        "mask_coverage_pct": round(float(inside.mean() * 100.0), 2),
        "mean_change_inside_mask": round(float(diff[inside].mean()), 2) if inside.any() else 0.0,
        "mean_drift_outside_mask": round(float(diff[outside].mean()), 2) if outside.any() else 0.0,
    }
