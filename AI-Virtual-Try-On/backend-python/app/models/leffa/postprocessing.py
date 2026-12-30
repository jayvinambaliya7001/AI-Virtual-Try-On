"""Postprocessing for Leffa virtual try-on outputs (leak-free outward feather compositing)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from app.services.garment_compositor import composite_garment_leak_free


def unpad_and_composite(
    generated_img: Image.Image,
    person_orig: Image.Image,
    mask_orig: Image.Image,
    crop_box: Tuple[int, int, int, int, int, int],
    feather_sigma: float = 3.0,
) -> Image.Image:
    """Unpad aspect-preserved Leffa output back to original dimensions with ZERO interior leakage."""
    if generated_img is None:
        raise RuntimeError("Leffa returned an empty image.")

    gen_rgb = generated_img.convert("RGB")
    arr = np.array(gen_rgb)
    if arr.size == 0 or arr.max() == 0:
        raise RuntimeError("Leffa generated an all-black image (check VAE precision/device).")
    if float(arr.std()) < 1.0:
        raise RuntimeError("Leffa generated a constant/blank image.")

    cw, ch, px, py, orig_w, orig_h = crop_box
    res_full = gen_rgb.resize((cw, ch), Image.Resampling.LANCZOS)
    res_crop = res_full.crop((px, py, px + orig_w, py + orig_h))

    orig_np = np.array(person_orig.convert("RGB"))
    gen_np = np.array(res_crop.convert("RGB"))
    mask_np = np.array(mask_orig.convert("L").resize((orig_w, orig_h), Image.Resampling.NEAREST))

    # Strict alpha=1.0 inside replacement mask so old clothing NEVER bleeds back through!
    blended = composite_garment_leak_free(
        generated_rgb=gen_np,
        original_rgb=orig_np,
        replacement_mask_u8=mask_np,
        feather_sigma=feather_sigma,
    )
    return Image.fromarray(blended, mode="RGB")


def save_tryon_image(img: Image.Image, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(str(output_path), format="PNG", optimize=False)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed saving Leffa output image to {output_path}")
    return output_path
