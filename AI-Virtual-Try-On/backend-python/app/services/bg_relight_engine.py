"""High-Performance Background Relighting Engine (Fast Mode: OpenCV/NumPy, 0 MB VRAM).

Flow:
  Image -> Content-Hash Mask Cache (reuses BiRefNet mask) -> Background-Only Lighting
  -> Smooth Alpha Compositing (foreground preserved bit-exact) -> PNG/JPG/WebP Export.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.services.studio_engine import get_or_create_birefnet_assets

MASK_CACHE_MAX_ENTRIES = 16
_MODEL_VERSION = "birefnet_lite_onnx_v1"
_mask_cache_lock = threading.Lock()
_mask_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_cache_stats = {"hits": 0, "misses": 0}

BG_RELIGHT_PRESETS: Dict[str, Dict[str, Any]] = {
    "studio": {"label": "Studio", "color": "#f4f6fa", "intensity": 35, "brightness": 8, "contrast": 6, "saturation": -5, "temperature": 0, "direction": "top"},
    "warm": {"label": "Warm", "color": "#ffcf8c", "intensity": 55, "brightness": 5, "contrast": 8, "saturation": 10, "temperature": 55, "direction": "left"},
    "cool": {"label": "Cool", "color": "#9ecaff", "intensity": 55, "brightness": 2, "contrast": 10, "saturation": 5, "temperature": -55, "direction": "right"},
    "neon": {"label": "Neon", "color": "#7c3aed", "intensity": 75, "brightness": -10, "contrast": 22, "saturation": 35, "temperature": -35, "direction": "radial"},
    "ambient": {"label": "Ambient", "color": "#cbd5e1", "intensity": 30, "brightness": -6, "contrast": -4, "saturation": -12, "temperature": -8, "direction": "center"},
    "sunset": {"label": "Sunset", "color": "#fb7185", "intensity": 65, "brightness": 0, "contrast": 14, "saturation": 25, "temperature": 45, "direction": "bottom"},
}


def get_mask_cache_stats() -> Dict[str, Any]:
    with _mask_cache_lock:
        total = _cache_stats["hits"] + _cache_stats["misses"]
        return {
            "modelVersion": _MODEL_VERSION,
            "entries": len(_mask_cache),
            "maxEntries": MASK_CACHE_MAX_ENTRIES,
            "hits": _cache_stats["hits"],
            "misses": _cache_stats["misses"],
            "hitRatePct": round((_cache_stats["hits"] / total) * 100.0, 1) if total > 0 else 0.0,
        }


def _hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    h = (hex_color or "#ffffff").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (255.0, 255.0, 255.0)
    try:
        return (float(int(h[0:2], 16)), float(int(h[2:4], 16)), float(int(h[4:6], 16)))
    except ValueError:
        return (255.0, 255.0, 255.0)


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"{h.hexdigest()[:24]}:{_MODEL_VERSION}"


def load_oriented_rgb(path: Path) -> np.ndarray:
    """Load RGB image honoring EXIF orientation."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def get_cached_alpha(
    person_path: Path,
    job_dir: Path,
    schp_seg_path: Optional[Path] = None,
) -> Tuple[np.ndarray, str, bool]:
    """Return (alpha_float32, mask_source, cache_hit) using bounded LRU + disk mask cache."""
    cache_key = _hash_file(person_path)
    with _mask_cache_lock:
        if cache_key in _mask_cache:
            _mask_cache.move_to_end(cache_key)
            _cache_stats["hits"] += 1
            return _mask_cache[cache_key], "lru_memory_cache", True

    _, alpha, _, mask_source, reused_disk = get_or_create_birefnet_assets(
        person_path=person_path,
        job_dir=job_dir,
        schp_seg_path=schp_seg_path,
        force_birefnet=False,
    )
    with _mask_cache_lock:
        _cache_stats["misses"] += 1
        _mask_cache[cache_key] = alpha
        if len(_mask_cache) > MASK_CACHE_MAX_ENTRIES:
            _mask_cache.popitem(last=False)

    return alpha, mask_source, reused_disk


def _direction_field(
    w: int,
    h: int,
    direction: str = "top",
    pos_x: float = 0.5,
    pos_y: float = 0.35,
) -> np.ndarray:
    """Compute smooth [0..1] directional or radial lighting falloff map."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1.0, float(w - 1))
    ny = yy / max(1.0, float(h - 1))
    d = (direction or "top").lower()

    if d == "left":
        field = 1.0 - nx
    elif d == "right":
        field = nx
    elif d == "top":
        field = 1.0 - ny
    elif d == "bottom":
        field = ny
    elif d == "linear":
        field = np.clip(0.5 * (1.0 - ny) + 0.5 * nx, 0.0, 1.0)
    else:  # center / radial
        cx = float(np.clip(pos_x, 0.0, 1.0))
        cy = float(np.clip(pos_y, 0.0, 1.0))
        dist = np.sqrt(((nx - cx) / 0.65) ** 2 + ((ny - cy) / 0.65) ** 2)
        field = np.clip(1.0 - dist * 0.72, 0.0, 1.0)

    return np.clip(field, 0.0, 1.0).astype(np.float32)


def apply_background_relight_fast(
    src_rgb: np.ndarray,
    alpha: np.ndarray,
    color_hex: str = "#f4f6fa",
    intensity: float = 50.0,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    temperature: float = 0.0,
    direction: str = "top",
    pos_x: float = 0.5,
    pos_y: float = 0.35,
    relight_subject: bool = False,
) -> np.ndarray:
    """Apply fast OpenCV/NumPy relighting strictly to the background (0 MB VRAM, bit-exact foreground)."""
    h, w = src_rgb.shape[:2]
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    if a.shape[:2] != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)

    bg = src_rgb.astype(np.float32)

    # 1. Brightness (-100..+100) & Contrast (-100..+100)
    b_shift = float(np.clip(brightness, -100.0, 100.0)) * 0.85
    c_gain = 1.0 + float(np.clip(contrast, -100.0, 100.0)) / 120.0
    bg = (bg - 127.5) * c_gain + 127.5 + b_shift

    # 2. Saturation (-100..+100) via HSV
    sat = float(np.clip(saturation, -100.0, 100.0))
    if abs(sat) > 0.5:
        hsv = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + sat / 100.0), 0.0, 255.0)
        bg = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    # 3. Color temperature (-100 Cool .. +100 Warm)
    temp = float(np.clip(temperature, -100.0, 100.0)) / 100.0
    if abs(temp) > 0.01:
        bg[:, :, 0] *= 1.0 + 0.16 * temp
        bg[:, :, 1] *= 1.0 + 0.03 * temp
        bg[:, :, 2] *= 1.0 - 0.16 * temp

    # 4. Directional / radial RGB light tint overlay
    light_str = float(np.clip(intensity, 0.0, 100.0)) / 100.0
    if light_str > 0.005:
        rgb_tint = np.array(_hex_to_rgb(color_hex), dtype=np.float32)[None, None, :]
        field = _direction_field(w, h, direction=direction, pos_x=pos_x, pos_y=pos_y)[:, :, None]
        blend = np.clip(field * light_str * 0.72, 0.0, 0.85)
        bg = bg * (1.0 - blend) + rgb_tint * blend

    bg = np.clip(bg, 0.0, 255.0)

    # 5. Composite: keep foreground subject bit-exact unless relight_subject is explicitly True
    if relight_subject:
        fg = src_rgb.astype(np.float32)
        tint = np.array(_hex_to_rgb(color_hex), dtype=np.float32)[None, None, :]
        fg = np.clip(fg * (1.0 - 0.08 * light_str) + tint * (0.08 * light_str), 0.0, 255.0)
    else:
        fg = src_rgb.astype(np.float32)

    a3 = a[:, :, None]
    out = np.clip(fg * a3 + bg * (1.0 - a3), 0.0, 255.0).astype(np.uint8)
    if not relight_subject:
        solid = a >= 0.995
        out[solid] = src_rgb[solid]
    return out


def render_bg_relight_job(
    person_path: Path,
    output_path: Path,
    schp_seg_path: Optional[Path] = None,
    preset: Optional[str] = None,
    color_hex: str = "#f4f6fa",
    intensity: float = 50.0,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    temperature: float = 0.0,
    direction: str = "top",
    pos_x: float = 0.5,
    pos_y: float = 0.35,
    relight_subject: bool = False,
    export_format: str = "png",
    quality: int = 92,
) -> Dict[str, Any]:
    """Execute Fast Mode background relighting and save PNG/JPG/WebP preserving exact resolution."""
    t0 = time.perf_counter()
    if preset and preset in BG_RELIGHT_PRESETS:
        pc = BG_RELIGHT_PRESETS[preset]
        color_hex = pc["color"]
        intensity = pc["intensity"]
        brightness = pc["brightness"]
        contrast = pc["contrast"]
        saturation = pc["saturation"]
        temperature = pc["temperature"]
        direction = pc["direction"]

    src_rgb = load_oriented_rgb(person_path)
    alpha, mask_source, cache_hit = get_cached_alpha(
        person_path=person_path,
        job_dir=output_path.parent,
        schp_seg_path=schp_seg_path,
    )

    comp = apply_background_relight_fast(
        src_rgb=src_rgb,
        alpha=alpha,
        color_hex=color_hex,
        intensity=intensity,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        temperature=temperature,
        direction=direction,
        pos_x=pos_x,
        pos_y=pos_y,
        relight_subject=relight_subject,
    )

    fmt = (export_format or "png").strip().lower()
    if fmt in ("jpg", "jpeg"):
        fmt_pil = "JPEG"
        ext = "jpg"
    elif fmt == "webp":
        fmt_pil = "WEBP"
        ext = "webp"
    else:
        fmt_pil = "PNG"
        ext = "png"

    final_path = output_path.with_suffix(f".{ext}")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: Dict[str, Any] = {}
    if fmt_pil in ("JPEG", "WEBP"):
        save_kwargs["quality"] = max(1, min(100, int(quality)))
    if fmt_pil == "WEBP":
        save_kwargs["method"] = 4
    Image.fromarray(comp, mode="RGB").save(str(final_path), format=fmt_pil, **save_kwargs)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    h, w = comp.shape[:2]
    return {
        "status": "success",
        "mode": "fast_opencv",
        "output_path": str(final_path),
        "format": ext,
        "resolution": f"{w}x{h}",
        "maskSource": mask_source,
        "maskCacheHit": cache_hit,
        "foregroundPreserved": not relight_subject,
        "latencyMs": elapsed_ms,
        "fileSizeKb": round(final_path.stat().st_size / 1024.0, 2),
    }
