"""Model 9: Automatic Studio Background Replacement (BiRefNet matte -> exact white curved infinity studio).

Flow (isolated stage process, tracked by the pipeline + signed webhooks):
  `08_final_enhanced.png` (OpenCV-Enhance output, original background)
    -> BiRefNet_lite ONNX person matte (flip-TTA averaged, cached in job dir)
    -> matte cleanup + edge color decontamination (no old-background halo)
    -> subtle neutral studio lighting match
    -> footprint floor contact + ambient shadow (skipped when subject is cropped at frame bottom)
    -> composite onto the EXACT reference white curved infinity studio background at the same WxH
    -> `09_studio_final.png` (tracked final stage output, reported as the job result)
       + `studio_final.png` (mirror used by one-click lighting presets)
       + `08_final_enhanced_orig_bg.png` (untouched pre-studio copy for before/after comparisons)

The generated outfit/person pixels are never regenerated; only the background is replaced.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from _common import (
    OUTPUTS_DIR,
    ensure_backend_sys_path,
    ensure_venv_python,
    maybe_display_image,
    save_stage_metrics,
    setup_logging,
    validate_image_file,
)

MODEL_NAME = "BiRefNet_lite ONNX (flip-TTA) + Local Studio Compositor"


def main() -> int:
    ensure_venv_python()
    ensure_backend_sys_path()

    parser = argparse.ArgumentParser(
        description="Replace the generated try-on background with the white curved infinity studio."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input person image (default: output-dir/08_final_enhanced.png)",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Job output directory")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_studio_background")

    out_dir = args.output_dir
    in_path = args.input or (out_dir / "08_final_enhanced.png")
    final_path = out_dir / "09_studio_final.png"
    studio_path = out_dir / "studio_final.png"
    orig_bg_path = out_dir / "08_final_enhanced_orig_bg.png"

    t_start = time.perf_counter()
    try:
        if not in_path.exists():
            raise RuntimeError(f"Studio-Background input image not found: {in_path}")
        in_w, in_h, _in_mode = validate_image_file(in_path)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Preserve the untouched pre-studio enhanced image for before/after & independent lighting presets.
        if in_path.resolve() != orig_bg_path.resolve():
            shutil.copy2(str(in_path), str(orig_bg_path))

        schp_path = out_dir / "02_schp_segmentation.png"
        logger.info(
            "[Studio-Background] Input=%s (%dx%d) | schp_fallback=%s | job_dir=%s",
            in_path,
            in_w,
            in_h,
            schp_path.exists(),
            out_dir,
        )

        from app.services.studio_engine import render_auto_studio_background

        meta = render_auto_studio_background(
            person_path=in_path,
            output_path=final_path,
            job_dir=out_dir,
            schp_seg_path=schp_path if schp_path.exists() else None,
        )

        if not final_path.exists():
            raise RuntimeError(f"Studio-Background produced no output at {final_path}")
        out_w, out_h, out_mode = validate_image_file(final_path)
        if (out_w, out_h) != (in_w, in_h):
            raise RuntimeError(
                f"Studio-Background changed output resolution: {in_w}x{in_h} -> {out_w}x{out_h}"
            )
        if out_mode != "RGB":
            raise RuntimeError(f"Studio-Background output must be opaque RGB, got mode={out_mode}")

        shutil.copy2(str(final_path), str(studio_path))
        validate_image_file(studio_path)

        duration_s = round(time.perf_counter() - t_start, 3)
        maybe_display_image(final_path, logger, show=args.show)

        size_kb = round(final_path.stat().st_size / 1024.0, 2)
        logger.info(
            "[Studio-Background][SUCCESS] %s (%dx%d, %.2f KB) | mask=%s reused=%s coverage=%.4f | "
            "fit=%s shadow=%s | Time=%.3fs",
            final_path,
            out_w,
            out_h,
            size_kb,
            meta.get("mask_source"),
            meta.get("reused_cached_mask"),
            float(meta.get("alpha_coverage") or 0.0),
            meta.get("background_fit_mode"),
            meta.get("shadow_mode"),
            duration_s,
        )

        save_stage_metrics(
            "studio_background",
            {
                "model_name": MODEL_NAME,
                "repository": "Local ONNX (models/birefnet/onnx/model.onnx) + assets/studio_infinity_bg.jpg",
                "pretrained_weights": "BiRefNet_lite ONNX",
                "device": "cpu (ONNX Runtime CPUExecutionProvider)",
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": None,
                "output_files": [str(final_path), str(studio_path), str(orig_bg_path)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "resolution": f"{out_w}x{out_h}",
                    "mask_source": meta.get("mask_source"),
                    "reused_cached_mask": meta.get("reused_cached_mask"),
                    "alpha_coverage": meta.get("alpha_coverage"),
                    "background_fit_mode": meta.get("background_fit_mode"),
                    "shadow_mode": meta.get("shadow_mode"),
                    "shadow_intensity": meta.get("shadow_intensity"),
                    "lighting_intensity": meta.get("lighting_intensity"),
                    "color_temp": meta.get("color_temp"),
                    "studio_reference_url": meta.get("studio_reference_url"),
                    "studio_reference_sha256": meta.get("studio_reference_sha256"),
                    "fixed_background_hex": meta.get("fixed_background_hex"),
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[Studio-Background][FAILED] %s", exc)
        save_stage_metrics(
            "studio_background",
            {
                "model_name": MODEL_NAME,
                "repository": "Local ONNX (models/birefnet/onnx/model.onnx) + assets/studio_infinity_bg.jpg",
                "pretrained_weights": "BiRefNet_lite ONNX",
                "device": "cpu (ONNX Runtime CPUExecutionProvider)",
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
