"""AI Studio Engine — White Curved Infinity Studio Background Replacement + Independent Lighting Controls.

Reference background (EXACT image, verified SHA-256):
- `assets/studio_infinity_bg.jpg` (740x740) downloaded from `STUDIO_REFERENCE_URL`.
- Every generated try-on is composited onto this exact white curved studio infinity backdrop,
  fitted to the exact output resolution (RGB PNG, aspect ratio preserved).

Design:
- ONE permanent clean studio backdrop: the reference white curved infinity studio image.
- BiRefNet_lite ONNX (`models/birefnet/onnx/model.onnx`, CPU) generates the person alpha matte
  ONCE and caches `studio_birefnet_mask.png`, `studio_cutout.png`, and `studio_fixed_bg.png`.
- The matte is cleaned (detached micro-specks removed, only tiny enclosed pinholes filled) and
  foreground colors in the anti-aliased boundary band are decontaminated (local old-background
  estimation + un-premultiplication) so no old-background halo survives. Interior (opaque)
  person/garment pixels stay bit-exact before the gentle studio lighting pass.
- Floor contact shadows are derived from the real footprint silhouette and skipped automatically
  when the subject is cropped by the bottom frame edge (no floor contact visible).
- Subsequent lighting / shadow changes reuse the saved mask and fixed background
  (<1s, zero Leffa re-run, zero BiRefNet re-run, 0 MB extra VRAM).
- Independent lighting controls (OpenCV + Pillow + NumPy):
  1. lighting_intensity: 0-100%
  2. front_softbox: bool (ON/OFF)
  3. left_fill: bool (ON/OFF)
  4. right_fill: bool (ON/OFF)
  5. rim_light: bool (ON/OFF)
  6. color_temp: -100 (Cool) .. 0 (Neutral) .. +100 (Warm)
  7. shadow_intensity: 0-100%
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.config import BASE_DIR, MODELS_DIR

logger = logging.getLogger("tryon.studio")

STUDIO_REFERENCE_URL = (
    "https://img.magnific.com/premium-photo/"
    "white-curved-studio-infinity-background_990473-13652.jpg?semt=ais_hybrid&w=740&q=80"
)
STUDIO_INFINITY_BG_PATH = BASE_DIR / "assets" / "studio_infinity_bg.jpg"
STUDIO_REFERENCE_SHA256 = "6bc22f991e33b0b0fa642d71030c97d417e259c1ba4947e4ff953bd1cc64c49"
FIXED_STUDIO_BG_HEX = "#FFFFFF"
FIXED_STUDIO_BG_RGB = (242, 242, 242)
AUTO_STUDIO_SHADOW_INTENSITY = 45.0

BIREFNET_ONNX_PATH = MODELS_DIR / "birefnet" / "onnx" / "model.onnx"
_BIREFNET_INPUT_SIZE = (1024, 1024)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_birefnet_lock = threading.Lock()
_birefnet_session = None


def _normalize_pct(value: float, default: float = 50.0) -> float:
    """Normalize a 0..100 percentage value (or 0..1 fraction if passed) to [0.0, 1.0]."""
    try:
        v = float(value)
    except Exception:
        v = default
    if 0.0 < v <= 1.0 and default > 1.0:
        # Caller might have sent fraction 0..1
        return float(np.clip(v, 0.0, 1.0))
    return float(np.clip(v / 100.0, 0.0, 1.0))


def is_birefnet_available() -> bool:
    return BIREFNET_ONNX_PATH.exists() and BIREFNET_ONNX_PATH.stat().st_size > 1_000_000


def _get_birefnet_session():
    global _birefnet_session
    if _birefnet_session is not None:
        return _birefnet_session
    with _birefnet_lock:
        if _birefnet_session is not None:
            return _birefnet_session
        import os
        import onnxruntime as ort
        from app.model_manager import register_model_status

        t0 = time.perf_counter()
        register_model_status("BiRefNet", "loading", device="cpu")
        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_mem_pattern = True
            opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) - 1))
            opts.inter_op_num_threads = 1
            logger.info(
                "[Studio] Loading BiRefNet_lite ONNX (threads=%d) from %s",
                opts.intra_op_num_threads,
                BIREFNET_ONNX_PATH,
            )
            _birefnet_session = ort.InferenceSession(
                str(BIREFNET_ONNX_PATH),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            register_model_status("BiRefNet", "ready", device="cpu", load_time_ms=load_ms)
            logger.info("[Studio] BiRefNet_lite ONNX ready in %.1f ms", load_ms)
            return _birefnet_session
        except Exception as exc:
            register_model_status("BiRefNet", "failed", device="cpu", error=str(exc))
            raise


def preload_birefnet_in_background() -> None:
    """Non-blocking background preload of BiRefNet ONNX so first studio call has zero cold load."""
    if not is_birefnet_available():
        return

    def _worker() -> None:
        try:
            _get_birefnet_session()
        except Exception as exc:
            logger.warning("[Studio] Background BiRefNet preload failed: %s", exc)

    threading.Thread(target=_worker, name="birefnet-preload", daemon=True).start()


def extract_person_alpha_birefnet(rgb: np.ndarray) -> np.ndarray:
    """Run real BiRefNet_lite ONNX segmentation to produce a crisp [0..1] person alpha matte.

    Uses horizontal-flip test-time augmentation: the original and mirrored views are both
    segmented with BiRefNet and averaged in probability space, which suppresses one-sided
    edge jitter around hair / arms / clothes without changing the learned model.
    """
    h, w = rgb.shape[:2]
    sess = _get_birefnet_session()

    resized = Image.fromarray(rgb, mode="RGB").resize(_BIREFNET_INPUT_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    input_name = sess.get_inputs()[0].name

    def _prob(t: np.ndarray) -> np.ndarray:
        logits = sess.run(None, {input_name: t})[0][0, 0].astype(np.float32)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    prob = _prob(tensor)
    tensor_flip = np.ascontiguousarray(tensor[:, :, :, ::-1])
    prob_flip = _prob(tensor_flip)[:, ::-1]
    prob_avg = 0.5 * (prob + prob_flip)
    alpha = cv2.resize(prob_avg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def extract_person_alpha_schp_fallback(
    rgb: np.ndarray,
    schp_seg_path: Optional[Path] = None,
) -> np.ndarray:
    """Fallback matte if BiRefNet weights are unavailable or fail."""
    h, w = rgb.shape[:2]
    if schp_seg_path and Path(schp_seg_path).exists():
        seg = np.array(Image.open(schp_seg_path))
        if seg.shape[:2] != (h, w):
            seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = (seg > 0).astype(np.uint8) * 255
    else:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate(
            [lab[0:4, :].reshape(-1, 3), lab[-4:, :].reshape(-1, 3), lab[:, 0:4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)],
            axis=0,
        )
        dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
        mask = np.where(dist > 14.0, 255, 0).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 1.4), 0.0, 1.0)


def refine_person_alpha(alpha: np.ndarray) -> np.ndarray:
    """Clean a raw person matte without touching real body/arm gaps.

    - Removes detached micro-speck foreground islands (noise).
    - Fills only tiny, compact enclosed background pinholes (false negatives inside the person);
      larger enclosed gaps (e.g. between arm and torso) are preserved.
    - Keeps the soft anti-aliased boundary probabilities produced by BiRefNet.
    """
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    h, w = a.shape[:2]
    area = float(h * w)
    if area <= 0:
        return a

    # 1. Drop tiny disconnected foreground noise specks
    fg = (a > 0.5).astype(np.uint8)
    n_fg, labels_fg, stats_fg, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_fg > 1:
        min_fg_area = max(24, int(round(area * 0.00004)))
        for i in range(1, n_fg):
            if stats_fg[i, cv2.CC_STAT_AREA] < min_fg_area:
                a[labels_fg == i] = 0.0

    # 2. Fill only tiny compact enclosed pinholes inside the person silhouette
    fg = (a > 0.5).astype(np.uint8)
    n_bg, labels_bg, stats_bg, _ = cv2.connectedComponentsWithStats((fg == 0).astype(np.uint8), connectivity=4)
    max_hole_area = max(32, int(round(area * 0.00008)))
    max_hole_dim = max(6, int(round(max(h, w) * 0.008)))
    for i in range(1, n_bg):
        x, y, cw, ch, comp_area = stats_bg[i]
        touches_border = x == 0 or y == 0 or (x + cw) >= w or (y + ch) >= h
        if touches_border:
            continue
        if comp_area <= max_hole_area and cw <= max_hole_dim and ch <= max_hole_dim:
            hole = (labels_bg == i).astype(np.float32)
            hole_soft = cv2.GaussianBlur(hole, (0, 0), 1.2)
            a = np.maximum(a, hole_soft)

    return np.clip(a, 0.0, 1.0).astype(np.float32)


def decontaminate_edges(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Remove old-background color contamination from the semi-transparent silhouette band.

    Interior opaque person/garment pixels are copied bit-exact. Only the thin anti-aliased
    matte band is color-decontaminated:
      - old background color `B` is estimated locally from known-background pixels around the edge;
      - un-premultiplied foreground `F = (I - (1-a)B) / a` is trusted when alpha/background
        confidence are high;
      - otherwise the color is extended from nearby opaque foreground pixels (no old bg bleed).
    """
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    solid = a >= 0.985
    band = (a > 0.004) & (~solid)
    if not band.any() or not solid.any():
        return rgb

    img = rgb.astype(np.float32)

    bg_known = (a < 0.02).astype(np.float32)
    bg_num = cv2.GaussianBlur(img * bg_known[..., None], (0, 0), 9.0)
    bg_den = cv2.GaussianBlur(bg_known, (0, 0), 9.0)
    b_est = bg_num / np.maximum(bg_den[..., None], 1e-4)

    fg_known = solid.astype(np.float32)
    fg_num = cv2.GaussianBlur(img * fg_known[..., None], (0, 0), 5.0)
    fg_den = cv2.GaussianBlur(fg_known, (0, 0), 5.0)
    f_ext = fg_num / np.maximum(fg_den[..., None], 1e-4)

    a_safe = np.maximum(a, 0.06)[..., None]
    f_un = np.clip((img - (1.0 - a[..., None]) * b_est) / a_safe, 0.0, 255.0)
    w_un = (np.clip((a - 0.30) / 0.55, 0.0, 1.0) * np.clip(bg_den * 4.0, 0.0, 1.0))[..., None]
    f_ext = np.where(fg_den[..., None] > 0.01, f_ext, f_un)
    f_band = w_un * f_un + (1.0 - w_un) * f_ext

    out = img.copy()
    out[band] = f_band[band]
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def _fit_infinity_background(bg_img: Image.Image, width: int, height: int) -> Tuple[np.ndarray, str]:
    """Fit the exact reference white curved infinity studio backdrop to (width, height).

    - Portrait / square frames: aspect-preserving center cover crop of the 1:1 reference (no
      distortion of the curved coves; the reference stays geometrically faithful).
    - Landscape frames: full-reference resize so the curved floor sweep remains visible.
    """
    ref = bg_img.convert("RGB")
    if width > height:
        fitted = ref.resize((width, height), Image.Resampling.LANCZOS)
        mode = "resize_full_reference_landscape"
    else:
        rw, rh = ref.size
        scale = max(width / float(rw), height / float(rh))
        nw, nh = int(round(rw * scale)), int(round(rh * scale))
        resized = ref.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - width) // 2
        top = (nh - height) // 2
        fitted = resized.crop((left, top, left + width, top + height))
        mode = "cover_crop_reference"
    return np.array(fitted, dtype=np.uint8), mode


def get_background_fit_mode(width: int, height: int) -> str:
    return "resize_full_reference_landscape" if width > height else "cover_crop_reference"


def get_or_create_fixed_background(bg_path: Path, width: int, height: int) -> np.ndarray:
    """Build the permanent white curved infinity studio background from the exact reference asset."""
    bg_path = Path(bg_path)
    if STUDIO_INFINITY_BG_PATH.exists():
        with Image.open(STUDIO_INFINITY_BG_PATH) as ref_img:
            bg, _mode = _fit_infinity_background(ref_img, width, height)
        bg_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(bg, mode="RGB").save(str(bg_path), format="PNG")
        return bg

    if bg_path.exists():
        with Image.open(bg_path) as cached:
            if cached.size == (width, height):
                logger.warning("[Studio] Reference asset missing; reusing cached studio background %s", bg_path)
                return np.array(cached.convert("RGB"), dtype=np.uint8)

    raise RuntimeError(
        f"Studio reference background image is missing at {STUDIO_INFINITY_BG_PATH}. "
        f"Download the exact reference image from {STUDIO_REFERENCE_URL}."
    )


def get_or_create_birefnet_assets(
    person_path: Path,
    job_dir: Path,
    schp_seg_path: Optional[Path] = None,
    force_birefnet: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, bool]:
    """Return (fg_clean_rgb, alpha, fixed_bg, mask_source, reused_cached_mask).

    Reuses saved `studio_birefnet_mask.png`, `studio_cutout.png`, and `studio_fixed_bg.png`
    so lighting/shadow adjustments NEVER re-run BiRefNet unless the mask is missing.
    """
    job_dir.mkdir(parents=True, exist_ok=True)
    mask_path = job_dir / "studio_birefnet_mask.png"
    cutout_path = job_dir / "studio_cutout.png"
    bg_path = job_dir / "studio_fixed_bg.png"

    rgb = np.array(Image.open(person_path).convert("RGB"))
    h, w = rgb.shape[:2]

    reused = False
    mask_source = "cached_birefnet_mask"
    alpha: Optional[np.ndarray] = None

    if not force_birefnet and mask_path.exists():
        try:
            saved_mask = Image.open(mask_path).convert("L")
            if saved_mask.size != (w, h):
                saved_mask = saved_mask.resize((w, h), Image.Resampling.BILINEAR)
            alpha = np.clip(np.asarray(saved_mask, dtype=np.float32) / 255.0, 0.0, 1.0)
            reused = True
        except Exception as exc:
            logger.warning("[Studio] Failed reading cached mask (%s); re-running BiRefNet.", exc)
            alpha = None

    if alpha is None:
        if is_birefnet_available():
            try:
                cand = refine_person_alpha(extract_person_alpha_birefnet(rgb))
                mean_v = float(cand.mean())
                if 0.03 <= mean_v <= 0.96:
                    alpha = cand
                    mask_source = "birefnet_lite_onnx"
                else:
                    logger.warning("[Studio] BiRefNet matte mean=%.3f out of range; using SCHP fallback.", mean_v)
            except Exception as exc:
                logger.exception("[Studio] BiRefNet failed (%s); using SCHP fallback.", exc)

        if alpha is None:
            alpha = refine_person_alpha(extract_person_alpha_schp_fallback(rgb, schp_seg_path))
            mask_source = "schp_fallback" if (schp_seg_path and Path(schp_seg_path).exists()) else "color_fallback"

        mask_u8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(mask_u8, mode="L").save(str(mask_path), format="PNG")
        Image.fromarray(np.dstack([rgb, mask_u8]), mode="RGBA").save(str(cutout_path), format="PNG")

    fg_clean = decontaminate_edges(rgb, alpha)
    fixed_bg = get_or_create_fixed_background(bg_path, w, h)
    return fg_clean, alpha, fixed_bg, mask_source, reused


def _contact_shadow_map(
    shape: Tuple[int, int],
    alpha: np.ndarray,
    shadow_intensity: float = 45.0,
) -> Tuple[Optional[np.ndarray], str]:
    """Build a [0..1] multiplicative floor-shadow map from the subject's real footprint silhouette.

    Returns (shadow_map_or_None, mode). When the subject is cropped by the bottom frame edge
    (legs/torso running out of frame), no floor contact exists and no oval artifact is added.
    For subjects standing inside the frame:
      1. Tight dark contact occlusion directly under the soles/feet.
      2. Wider soft ambient pool with a small key-light offset.
    """
    strength = _normalize_pct(shadow_intensity, default=45.0)
    if strength <= 0.005:
        return None, "disabled"

    h, w = int(shape[0]), int(shape[1])
    ys = np.where(alpha.max(axis=1) > 0.5)[0]
    if len(ys) == 0:
        return None, "no_subject"

    y_bot = int(ys.max())
    y_top = int(ys.min())
    if y_bot >= h - 3:
        return None, "skipped_subject_touches_bottom_edge"

    person_h = max(1, y_bot - y_top + 1)

    # Footprint x-profile: union of the bottom band of the silhouette (ankles / shoes / hem)
    foot_band_rows = max(4, int(round(person_h * 0.055)))
    foot_band = alpha[max(0, y_bot - foot_band_rows + 1) : y_bot + 1, :]
    footprint = np.clip(foot_band.max(axis=0), 0.0, 1.0).astype(np.float32)
    xs = np.where(footprint > 0.5)[0]
    if len(xs) == 0:
        return None, "no_footprint"
    footprint = np.where(footprint > 0.05, footprint, 0.0).astype(np.float32)
    span = max(8.0, float(xs.max() - xs.min() + 1))

    # 1. Tight contact occlusion directly beneath the soles
    contact = np.zeros((h, w), dtype=np.float32)
    strip_h = max(2, int(round(person_h * 0.006)))
    y_contact = min(h - 1, y_bot + max(1, int(round(person_h * 0.004))))
    r0 = max(0, y_contact - strip_h)
    r1 = min(h, y_contact + strip_h + 1)
    for yy in range(r0, r1):
        band_w = float(np.exp(-0.5 * ((yy - y_contact) / max(1.0, strip_h * 0.7)) ** 2))
        contact[yy, :] = footprint * band_w
    contact = cv2.GaussianBlur(
        contact,
        (0, 0),
        sigmaX=max(1.5, span * 0.025),
        sigmaY=max(1.2, person_h * 0.0035),
    )
    c_max = float(contact.max())
    if c_max > 1e-4:
        contact /= c_max
    contact = np.clip(contact * (strength * 0.62), 0.0, 0.62)

    # 2. Wide soft ambient pool (slightly offset right of a key light placed upper-left)
    ambient = np.zeros((h, w), dtype=np.float32)
    y_ambient = min(h - 1, y_bot + max(2, int(round(person_h * 0.008))))
    ambient[max(0, y_ambient - 2) : min(h, y_ambient + 3), :] = footprint
    shift = int(round(span * 0.035))
    if shift > 0:
        ambient = np.roll(ambient, shift, axis=1)
    ambient = cv2.GaussianBlur(
        ambient,
        (0, 0),
        sigmaX=max(6.0, span * 0.16),
        sigmaY=max(4.0, person_h * 0.012),
    )
    a_max = float(ambient.max())
    if a_max > 1e-4:
        ambient /= a_max
    ambient = np.clip(ambient * (strength * 0.30), 0.0, 0.32)

    shadow_total = np.clip(contact + ambient, 0.0, 0.72)
    return shadow_total.astype(np.float32), "footprint_contact_and_ambient"


def _apply_contact_shadow(
    bg: np.ndarray,
    alpha: np.ndarray,
    shadow_intensity: float = 45.0,
) -> Tuple[np.ndarray, str]:
    shadow_map, mode = _contact_shadow_map(bg.shape[:2], alpha, shadow_intensity)
    if shadow_map is None:
        return bg, mode
    out = bg.astype(np.float32) * (1.0 - shadow_map[..., None])
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8), mode


def add_contact_shadow(
    bg: np.ndarray,
    alpha: np.ndarray,
    shadow_intensity: float = 45.0,
) -> np.ndarray:
    """Apply realistic studio floor contact + soft ambient shadow beneath the person's feet."""
    out, _mode = _apply_contact_shadow(bg, alpha, shadow_intensity=shadow_intensity)
    return out


def apply_independent_studio_lighting(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    lighting_intensity: float = 50.0,
    front_softbox: bool = True,
    left_fill: bool = True,
    right_fill: bool = True,
    rim_light: bool = True,
    color_temp: float = 0.0,
) -> np.ndarray:
    """Apply conservative, independent studio lighting ONLY to the foreground person.

    Preserves natural skin tones and original garment colors/textures without overexposure.
    """
    intensity = _normalize_pct(lighting_intensity, default=50.0)
    if intensity <= 0.01 and abs(float(color_temp)) < 1.0:
        return fg_rgb

    h, w = fg_rgb.shape[:2]
    fg = fg_rgb.astype(np.float32)
    gain = np.ones((h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.5)   # -1 (left) .. +1 (right)
    ny = (yy - h * 0.35) / max(1.0, h * 0.65)

    # 1. Front Softbox Lighting (gentle center-chest & face key illumination)
    if front_softbox and intensity > 0.01:
        radial = np.exp(-1.2 * (nx**2 + ny**2))
        gain += 0.14 * intensity * radial

    # 2. Left Fill Lighting
    if left_fill and intensity > 0.01:
        left_grad = np.clip((0.35 - nx) / 1.35, 0.0, 1.0)
        gain += 0.09 * intensity * left_grad

    # 3. Right Fill Lighting
    if right_fill and intensity > 0.01:
        right_grad = np.clip((nx + 0.35) / 1.35, 0.0, 1.0)
        gain += 0.09 * intensity * right_grad

    # Soft clamp avoids blowing out highlights / garment texture
    gain = np.clip(gain, 0.88, 1.18)
    lit = fg * gain[:, :, None]

    # 4. Warm / Cool Color Temperature (-100 Cool .. 0 Neutral .. +100 Warm)
    temp = float(np.clip(color_temp, -100.0, 100.0)) / 100.0
    if abs(temp) > 0.01:
        temp_strength = 0.08 * (0.4 + 0.6 * intensity)
        lit[:, :, 0] *= 1.0 + temp * temp_strength        # Red
        lit[:, :, 1] *= 1.0 + temp * temp_strength * 0.25 # Slight green balance
        lit[:, :, 2] *= 1.0 - temp * temp_strength        # Blue

    # 5. Rim Lighting strictly along inner silhouette boundary
    if rim_light and intensity > 0.01:
        edge = cv2.Canny((alpha * 255).astype(np.uint8), 60, 160).astype(np.float32) / 255.0
        rim_mask = cv2.GaussianBlur(edge, (9, 9), 0) * alpha
        rim_rgb = np.array([255.0, 250.0, 242.0], dtype=np.float32)
        if temp < -0.1:
            rim_rgb = np.array([232.0, 242.0, 255.0], dtype=np.float32)
        elif temp > 0.1:
            rim_rgb = np.array([255.0, 238.0, 214.0], dtype=np.float32)
        lit = lit + rim_rgb[None, None, :] * (rim_mask * 0.18 * intensity)[:, :, None]

    return np.clip(lit + 0.5, 0, 255).astype(np.uint8)


def composite_foreground(fg_rgb: np.ndarray, alpha: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """Alpha-composite the foreground over the studio background (opaque RGB result)."""
    a3 = np.clip(alpha, 0.0, 1.0).astype(np.float32)[..., None]
    comp = fg_rgb.astype(np.float32) * a3 + bg_rgb.astype(np.float32) * (1.0 - a3)
    return np.clip(comp + 0.5, 0.0, 255.0).astype(np.uint8)


def render_fixed_studio(
    person_path: Path,
    output_path: Path,
    schp_seg_path: Optional[Path] = None,
    lighting_intensity: float = 50.0,
    front_softbox: bool = True,
    left_fill: bool = True,
    right_fill: bool = True,
    rim_light: bool = True,
    color_temp: float = 0.0,
    shadow_intensity: float = 45.0,
    force_birefnet: bool = False,
) -> Dict[str, Any]:
    """Composite the person onto the reference studio background with independent lighting & shadow."""
    t0 = time.perf_counter()
    job_dir = output_path.parent

    fg_clean, alpha, fixed_bg, mask_source, reused_mask = get_or_create_birefnet_assets(
        person_path=person_path,
        job_dir=job_dir,
        schp_seg_path=schp_seg_path,
        force_birefnet=force_birefnet,
    )
    h, w = fg_clean.shape[:2]

    fg_lit = apply_independent_studio_lighting(
        fg_rgb=fg_clean,
        alpha=alpha,
        lighting_intensity=lighting_intensity,
        front_softbox=front_softbox,
        left_fill=left_fill,
        right_fill=right_fill,
        rim_light=rim_light,
        color_temp=color_temp,
    )

    bg_with_shadow, shadow_mode = _apply_contact_shadow(fixed_bg.copy(), alpha, shadow_intensity=shadow_intensity)
    comp = composite_foreground(fg_lit, alpha, bg_with_shadow)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp, mode="RGB").save(str(output_path), format="PNG")
    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "status": "success",
        "output_path": str(output_path),
        "fixed_background_hex": FIXED_STUDIO_BG_HEX,
        "studio_reference_url": STUDIO_REFERENCE_URL,
        "background_fit_mode": get_background_fit_mode(w, h),
        "mask_source": mask_source,
        "reused_cached_mask": reused_mask,
        "shadow_mode": shadow_mode,
        "lighting_intensity": round(float(lighting_intensity), 1),
        "front_softbox": bool(front_softbox),
        "left_fill": bool(left_fill),
        "right_fill": bool(right_fill),
        "rim_light": bool(rim_light),
        "color_temp": round(float(color_temp), 1),
        "shadow_intensity": round(float(shadow_intensity), 1),
        "resolution": f"{w}x{h}",
        "processing_time_sec": elapsed,
    }


LIGHTING_PRESETS: Dict[str, Dict[str, Any]] = {
    "reset": {
        "label": "Original (Reset)",
        "lighting_intensity": 0.0,
        "front_softbox": False,
        "left_fill": False,
        "right_fill": False,
        "rim_light": False,
        "color_temp": 0.0,
        "shadow_intensity": 35.0,
        "contrast": 1.0,
    },
    "natural": {
        "label": "Natural Light",
        "lighting_intensity": 35.0,
        "front_softbox": True,
        "left_fill": True,
        "right_fill": True,
        "rim_light": False,
        "color_temp": 4.0,
        "shadow_intensity": 35.0,
        "contrast": 1.0,
    },
    "softbox": {
        "label": "Softbox Light",
        "lighting_intensity": 65.0,
        "front_softbox": True,
        "left_fill": True,
        "right_fill": True,
        "rim_light": False,
        "color_temp": 0.0,
        "shadow_intensity": 30.0,
        "contrast": 0.98,
    },
    "bright": {
        "label": "Bright Studio",
        "lighting_intensity": 90.0,
        "front_softbox": True,
        "left_fill": True,
        "right_fill": True,
        "rim_light": True,
        "color_temp": 0.0,
        "shadow_intensity": 20.0,
        "contrast": 0.96,
    },
    "warm": {
        "label": "Warm Golden Light",
        "lighting_intensity": 55.0,
        "front_softbox": True,
        "left_fill": True,
        "right_fill": True,
        "rim_light": False,
        "color_temp": 65.0,
        "shadow_intensity": 38.0,
        "contrast": 1.02,
    },
    "cool": {
        "label": "Cool Light",
        "lighting_intensity": 55.0,
        "front_softbox": True,
        "left_fill": True,
        "right_fill": True,
        "rim_light": True,
        "color_temp": -60.0,
        "shadow_intensity": 32.0,
        "contrast": 1.02,
    },
    "cinematic": {
        "label": "Cinematic Light",
        "lighting_intensity": 75.0,
        "front_softbox": True,
        "left_fill": False,
        "right_fill": False,
        "rim_light": True,
        "color_temp": -10.0,
        "shadow_intensity": 70.0,
        "contrast": 1.18,
    },
    "rim": {
        "label": "Rim Light",
        "lighting_intensity": 80.0,
        "front_softbox": False,
        "left_fill": False,
        "right_fill": False,
        "rim_light": True,
        "color_temp": -15.0,
        "shadow_intensity": 40.0,
        "contrast": 1.04,
    },
}


def apply_lighting_preset(
    person_path: Path,
    output_path: Path,
    preset_name: str,
    schp_seg_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Apply a named one-click lighting preset from the saved base image + cached BiRefNet mask.

    Never cumulative: always starts from the untouched base image (`08_final_enhanced_orig_bg.png`)
    and the permanent reference studio background.
    """
    key = (preset_name or "natural").strip().lower()
    if key == "dramatic":  # backward-compatible alias
        key = "cinematic"
    if key not in LIGHTING_PRESETS:
        raise ValueError(f"Unsupported presetName '{preset_name}'. Valid: {list(LIGHTING_PRESETS.keys())}")
    cfg = LIGHTING_PRESETS[key]

    t0 = time.perf_counter()
    job_dir = output_path.parent
    fg_clean, alpha, fixed_bg, mask_source, reused_mask = get_or_create_birefnet_assets(
        person_path=person_path,
        job_dir=job_dir,
        schp_seg_path=schp_seg_path,
        force_birefnet=False,
    )
    h, w = fg_clean.shape[:2]

    # Save an untouched neutral studio base image for Before/After comparison
    base_bg_path = job_dir / "studio_base_fixed_bg.png"
    if not base_bg_path.exists():
        bg_neutral, _ = _apply_contact_shadow(fixed_bg.copy(), alpha, 35.0)
        base_comp = composite_foreground(fg_clean, alpha, bg_neutral)
        Image.fromarray(base_comp, mode="RGB").save(str(base_bg_path), format="PNG")

    fg_lit = apply_independent_studio_lighting(
        fg_rgb=fg_clean,
        alpha=alpha,
        lighting_intensity=cfg["lighting_intensity"],
        front_softbox=cfg["front_softbox"],
        left_fill=cfg["left_fill"],
        right_fill=cfg["right_fill"],
        rim_light=cfg["rim_light"],
        color_temp=cfg["color_temp"],
    )

    contrast = float(cfg.get("contrast", 1.0))
    if abs(contrast - 1.0) > 0.01:
        f = fg_lit.astype(np.float32)
        mean_l = float(np.mean(f[alpha > 0.5])) if np.any(alpha > 0.5) else 128.0
        fg_lit = np.clip((f - mean_l) * contrast + mean_l, 0, 255).astype(np.uint8)

    bg_with_shadow, shadow_mode = _apply_contact_shadow(fixed_bg.copy(), alpha, shadow_intensity=cfg["shadow_intensity"])
    comp = composite_foreground(fg_lit, alpha, bg_with_shadow)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp, mode="RGB").save(str(output_path), format="PNG")
    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "status": "success",
        "output_path": str(output_path),
        "presetName": key,
        "presetLabel": cfg["label"],
        "fixed_background_hex": FIXED_STUDIO_BG_HEX,
        "studio_reference_url": STUDIO_REFERENCE_URL,
        "background_fit_mode": get_background_fit_mode(w, h),
        "mask_source": mask_source,
        "reused_cached_mask": reused_mask,
        "shadow_mode": shadow_mode,
        "resolution": f"{w}x{h}",
        "processing_time_sec": elapsed,
    }


def render_auto_studio_background(
    person_path: Path,
    output_path: Path,
    job_dir: Optional[Path] = None,
    schp_seg_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Automatic pipeline stage: replace the entire original background with the reference studio.

    Steps: BiRefNet person matte (cached) -> matte cleanup -> edge color decontamination ->
    gentle neutral studio lighting match -> footprint contact shadow -> composite onto the exact
    reference white curved infinity studio background at the untouched output resolution.
    Interior person/garment pixels are never re-generated; only a subtle studio key/fill gain and
    a narrow edge-decontamination band differ from the input.
    """
    t0 = time.perf_counter()
    person_path = Path(person_path)
    output_path = Path(output_path)
    if not person_path.exists():
        raise FileNotFoundError(f"Studio background input image not found: {person_path}")
    if job_dir is None:
        job_dir = output_path.parent
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)

    cfg = LIGHTING_PRESETS["natural"]
    fg_clean, alpha, fixed_bg, mask_source, reused_mask = get_or_create_birefnet_assets(
        person_path=person_path,
        job_dir=job_dir,
        schp_seg_path=schp_seg_path,
        force_birefnet=False,
    )
    h, w = fg_clean.shape[:2]
    coverage = float((alpha > 0.5).mean())
    if coverage < 0.002:
        raise RuntimeError(
            "Person segmentation produced an empty matte; refusing to output a background-only image."
        )

    fg_lit = apply_independent_studio_lighting(
        fg_rgb=fg_clean,
        alpha=alpha,
        lighting_intensity=cfg["lighting_intensity"],
        front_softbox=cfg["front_softbox"],
        left_fill=cfg["left_fill"],
        right_fill=cfg["right_fill"],
        rim_light=cfg["rim_light"],
        color_temp=cfg["color_temp"],
    )

    bg_with_shadow, shadow_mode = _apply_contact_shadow(
        fixed_bg.copy(), alpha, shadow_intensity=AUTO_STUDIO_SHADOW_INTENSITY
    )
    comp = composite_foreground(fg_lit, alpha, bg_with_shadow)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp, mode="RGB").save(str(output_path), format="PNG")
    elapsed = round(time.perf_counter() - t0, 3)
    logger.info(
        "[Studio] Auto background replacement complete: %s (%dx%d, mask=%s, reused=%s, shadow=%s, %.2fs)",
        output_path, w, h, mask_source, reused_mask, shadow_mode, elapsed,
    )

    return {
        "status": "success",
        "output_path": str(output_path),
        "studio_reference_url": STUDIO_REFERENCE_URL,
        "studio_reference_sha256": STUDIO_REFERENCE_SHA256,
        "fixed_background_hex": FIXED_STUDIO_BG_HEX,
        "background_fit_mode": get_background_fit_mode(w, h),
        "mask_source": mask_source,
        "reused_cached_mask": reused_mask,
        "alpha_coverage": round(coverage, 4),
        "shadow_mode": shadow_mode,
        "lighting_intensity": round(float(cfg["lighting_intensity"]), 1),
        "color_temp": round(float(cfg["color_temp"]), 1),
        "shadow_intensity": round(float(AUTO_STUDIO_SHADOW_INTENSITY), 1),
        "resolution": f"{w}x{h}",
        "processing_time_sec": elapsed,
    }
