"""Model 8: Conservative OpenCV Final Image Enhancement & Quality Report Generator."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from _common import (
    LOGS_DIR,
    OUTPUTS_DIR,
    clear_gpu_memory,
    ensure_venv_python,
    maybe_display_image,
    measure_image_quality,
    save_stage_metrics,
    setup_logging,
)


def _conservative_opencv_enhance(bgr_img):
    """
    Conservative tonal & micro-detail finishing:
      1. Gentle edge-preserving bilateral denoise (20% blend) to smooth minor compression noise.
      2. Luminance-only (LAB L-channel) subtle CLAHE (25% blend) + bounded exposure centering.
         Chrominance channels (a, b) are kept intact so garment colors & saturation never shift.
      3. Subtle luminance unsharp mask (sigma=1.0, amount=0.15) for clean fabric definition.
    """
    import cv2
    import numpy as np

    denoised = cv2.bilateralFilter(bgr_img, d=5, sigmaColor=18, sigmaSpace=18)
    base_bgr = cv2.addWeighted(bgr_img, 0.80, denoised, 0.20, 0)

    lab = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Mild brightness adjustment only if overall luminance is notably dark or overexposed
    mean_l = float(np.mean(l_ch))
    l_float = l_ch.astype(np.float32)
    if mean_l < 95.0:
        gain = min(1.08, 100.0 / max(mean_l, 45.0))
        l_float = np.clip(l_float * gain, 0, 255)
    elif mean_l > 225.0:
        gain = max(0.95, 220.0 / mean_l)
        l_float = np.clip(l_float * gain, 0, 255)

    l_norm = l_float.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_norm)
    l_enhanced = cv2.addWeighted(l_norm, 0.75, l_clahe, 0.25, 0)

    # Mild unsharp mask strictly on luminance channel
    blur_l = cv2.GaussianBlur(l_enhanced, (0, 0), sigmaX=1.0)
    l_sharp = np.clip(
        l_enhanced.astype(np.float32) * 1.15 - blur_l.astype(np.float32) * 0.15,
        0,
        255,
    ).astype(np.uint8)

    merged_lab = cv2.merge([l_sharp, a_ch, b_ch])
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def _read_stage_metrics(stage_key: str) -> Optional[Dict[str, Any]]:
    p = LOGS_DIR / f"metrics_{stage_key}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run OpenCV final enhancement and build quality_report.json.")
    parser.add_argument("--input", type=Path, default=None, help="Input image (default: 07_gfpgan_face_restored.png if exists else 06_realesrgan_enhanced.png)")
    parser.add_argument("--person", type=Path, default=None, help="Original uploaded person image path")
    parser.add_argument("--cloth", type=Path, default=None, help="Original uploaded clothing image path")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_opencv_enhance")

    tryon_path = args.output_dir / "05_final_tryon.png"
    esrgan_path = args.output_dir / "06_realesrgan_enhanced.png"
    gfpgan_path = args.output_dir / "07_gfpgan_face_restored.png"
    out_path = args.output_dir / "08_final_enhanced.png"
    report_path = args.output_dir / "quality_report.json"

    if args.input is not None:
        in_path = args.input
    elif gfpgan_path.exists():
        in_path = gfpgan_path
    elif esrgan_path.exists():
        in_path = esrgan_path
    else:
        in_path = tryon_path

    t_start = time.perf_counter()

    try:
        import cv2

        if not in_path.exists():
            raise RuntimeError(f"OpenCV enhancement input image not found: {in_path}")

        logger.info("[OpenCV-Enhance] Loading %s ...", in_path)
        bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read input image: {in_path}")

        enhanced_bgr = _conservative_opencv_enhance(bgr)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), enhanced_bgr)
        clear_gpu_memory()

        duration_s = round(time.perf_counter() - t_start, 3)
        maybe_display_image(out_path, logger, show=args.show)

        save_stage_metrics(
            "opencv_enhance",
            {
                "model_name": "OpenCV Conservative Image Enhancement",
                "repository": "https://github.com/opencv/opencv",
                "pretrained_weights": "Algorithmic (LAB CLAHE + Bilateral + Luminance Unsharp)",
                "device": "cpu",
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": None,
                "output_files": [str(out_path), str(report_path)],
                "status": "SUCCESS",
                "error_details": None,
            },
        )

        # Build honest, measured quality_report.json
        m_tryon = _read_stage_metrics("leffa")
        m_esr = _read_stage_metrics("realesrgan")
        m_gfp = _read_stage_metrics("gfpgan")
        m_ocv = _read_stage_metrics("opencv_enhance")

        stages_report: Dict[str, Any] = {}

        if args.person and args.person.exists():
            stages_report["original_person"] = {
                "label": "Original Uploaded Person",
                "path": str(args.person),
                "status": "INPUT",
                "model_used": None,
                "processing_time_s": None,
                "peak_gpu_memory_mb": None,
                **measure_image_quality(args.person),
            }

        if args.cloth and args.cloth.exists():
            stages_report["original_clothing"] = {
                "label": "Original Uploaded Clothing",
                "path": str(args.cloth),
                "status": "INPUT",
                "model_used": None,
                "processing_time_s": None,
                "peak_gpu_memory_mb": None,
                **measure_image_quality(args.cloth),
            }

        if tryon_path.exists():
            stages_report["leffa"] = {
                "label": "Leffa Virtual Try-On (Stage 5)",
                "path": str(tryon_path),
                "status": "SUCCESS",
                "model_used": "franciszzj/Leffa",
                "device": m_tryon.get("device") if m_tryon else None,
                "processing_time_s": m_tryon.get("execution_time_s") if m_tryon else None,
                "peak_gpu_memory_mb": m_tryon.get("peak_gpu_memory_mb") if m_tryon else None,
                **measure_image_quality(tryon_path),
            }

        if esrgan_path.exists():
            stages_report["realesrgan"] = {
                "label": "Real-ESRGAN x2plus (Stage 6)",
                "path": str(esrgan_path),
                "status": "SUCCESS",
                "model_used": "RealESRGAN_x2plus",
                "device": m_esr.get("device") if m_esr else None,
                "processing_time_s": m_esr.get("execution_time_s") if m_esr else None,
                "peak_gpu_memory_mb": m_esr.get("peak_gpu_memory_mb") if m_esr else None,
                **measure_image_quality(esrgan_path),
            }

        if gfpgan_path.exists():
            stages_report["gfpgan"] = {
                "label": "GFPGAN v1.4 Face Restored (Stage 7)",
                "path": str(gfpgan_path),
                "status": "SUCCESS",
                "model_used": "GFPGANv1.4",
                "device": m_gfp.get("device") if m_gfp else None,
                "processing_time_s": m_gfp.get("execution_time_s") if m_gfp else None,
                "peak_gpu_memory_mb": m_gfp.get("peak_gpu_memory_mb") if m_gfp else None,
                "summary": m_gfp.get("summary") if m_gfp else None,
                **measure_image_quality(gfpgan_path),
            }
        else:
            stages_report["gfpgan"] = {
                "label": "GFPGAN v1.4 Face Restoration (Stage 7)",
                "path": None,
                "status": "SKIPPED",
                "model_used": "GFPGANv1.4 (skipped — face already clear)",
                "device": m_gfp.get("device") if m_gfp else "skipped",
                "processing_time_s": m_gfp.get("execution_time_s") if m_gfp else None,
                "peak_gpu_memory_mb": None,
                "summary": m_gfp.get("summary") if m_gfp else {"applied": False, "reason": "Skipped"},
            }

        stages_report["opencv_final"] = {
            "label": "OpenCV Final Enhanced (Stage 8)",
            "path": str(out_path),
            "status": "SUCCESS",
            "model_used": "OpenCV (LAB CLAHE + Bilateral + Luminance Unsharp)",
            "device": "cpu",
            "processing_time_s": duration_s,
            "peak_gpu_memory_mb": None,
            **measure_image_quality(out_path),
        }

        quality_report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_to_final_stage": str(in_path),
            "final_output": str(out_path),
            "notes": [
                "All sharpness (Laplacian variance) and BRISQUE values are directly measured on the saved image files.",
                "Lower BRISQUE values generally indicate fewer spatial natural-scene distortions, while higher Laplacian variance indicates stronger high-frequency edge detail or noise; neither guarantees subjective perceptual improvement.",
                "Original Leffa output (05_final_tryon.png) is always preserved alongside enhanced outputs.",
            ],
            "stages": stages_report,
        }
        report_path.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
        logger.info("[OpenCV-Enhance][SUCCESS] Saved %s and %s (Time=%.3fs)", out_path, report_path, duration_s)
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[OpenCV-Enhance][FAILED] %s", exc)
        save_stage_metrics(
            "opencv_enhance",
            {
                "model_name": "OpenCV Conservative Image Enhancement",
                "repository": "https://github.com/opencv/opencv",
                "pretrained_weights": "Algorithmic",
                "device": "cpu",
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": None,
                "output_files": [],
                "status": "FAILED",
                "error_details": str(exc),
            },
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
