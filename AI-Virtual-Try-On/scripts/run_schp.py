"""Model 2: SCHP (Self-Correction Human Parsing) Sequential Local Execution."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from _common import (
    DEFAULT_PERSON_IMAGE,
    MODELS_DIR,
    OUTPUTS_DIR,
    REPOS_DIR,
    check_and_ensure_dependencies,
    check_or_clone_repo,
    clear_gpu_memory,
    ensure_backend_sys_path,
    ensure_venv_python,
    get_gpu_memory_snapshot,
    is_cuda_oom,
    maybe_display_image,
    reset_gpu_stats,
    save_stage_metrics,
    setup_logging,
)


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run SCHP human parsing locally.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PERSON_IMAGE, help="Path to person image")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_schp")
    ensure_backend_sys_path()

    repo_url = "https://github.com/GoGoDuck912/Self-Correction-Human-Parsing"
    repo_dir = REPOS_DIR / "schp"
    weights_path = MODELS_DIR / "schp" / "exp-schp-201908261155-lip.pth"
    out_seg = args.output_dir / "02_schp_segmentation.png"

    t_start = time.perf_counter()
    device_used = "unknown"
    peak_gpu_mb = None

    try:
        # STEP 1: Check repository
        logger.info("[SCHP][STEP 1] Checking SCHP repository...")
        check_or_clone_repo(repo_dir, f"{repo_url}.git", logger)

        # STEP 3 & 4: Check Python dependencies
        logger.info("[SCHP][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "torchvision": "torchvision",
                "cv2": "opencv-python",
                "numpy": "numpy",
                "PIL": "pillow",
                "httpx": "httpx",
            },
            logger,
        )

        import numpy as np
        import torch
        from PIL import Image
        from app.models.schp import (
            LIP_LABELS,
            _get_palette,
            _run_schp_inference,
            ensure_schp_weights,
        )
        from app.services.image_processing import pil_to_bgr, validate_and_load_rgb

        # STEP 2 & 5: Check/download pretrained weights
        logger.info("[SCHP][STEP 2 & 5] Checking pretrained weights at %s ...", weights_path)
        weights_path = ensure_schp_weights()
        logger.info("[SCHP] Pretrained weights ready: %s (%.2f MB)", weights_path, weights_path.stat().st_size / (1024 * 1024))

        pil_img, width, height = validate_and_load_rgb(args.input)
        bgr_img = pil_to_bgr(pil_img)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        # STEP 6 & 7: Load model and run inference with OOM -> CPU fallback
        clear_gpu_memory()
        reset_gpu_stats()
        before_mem = get_gpu_memory_snapshot()
        logger.info("[SCHP][STEP 6] Memory before load: %s", before_mem)

        device_used = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            try:
                logger.info("[SCHP][STEP 6-7] Running SCHP LIP inference on %s ...", device_used)
                parsing_mask = _run_schp_inference(weights_path, bgr_img, device=device_used)
            except Exception as exc:
                if device_used != "cpu" and is_cuda_oom(exc):
                    logger.warning("[SCHP] CUDA OOM (%s); falling back to CPU.", exc)
                    clear_gpu_memory()
                    device_used = "cpu"
                    parsing_mask = _run_schp_inference(weights_path, bgr_img, device="cpu")
                else:
                    raise

            after_infer_mem = get_gpu_memory_snapshot()
            if after_infer_mem["cuda_available"] and device_used.startswith("cuda"):
                peak_gpu_mb = after_infer_mem["peak_reserved_mb"]
            logger.info("[SCHP][STEP 10] Memory after inference: %s", after_infer_mem)
        finally:
            # STEP 11: Clear GPU memory
            clear_gpu_memory()
            logger.info("[SCHP][STEP 11] Memory after unload: %s", get_gpu_memory_snapshot())

        # STEP 8: Save indexed palette PNG (preserves exact LIP class IDs 0..19 + visible colors)
        palette = _get_palette(len(LIP_LABELS))
        seg_img = Image.fromarray(parsing_mask, mode="P")
        seg_img.putpalette(palette)
        seg_img.save(str(out_seg))

        duration_s = round(time.perf_counter() - t_start, 3)

        # STEP 9: Validate & display output
        maybe_display_image(out_seg, logger, show=args.show)
        unique_ids = np.unique(parsing_mask).tolist()
        detected_parts = [LIP_LABELS[i] for i in unique_ids if 0 <= i < len(LIP_LABELS)]
        non_bg = [p for p in detected_parts if p != "Background"]
        if not non_bg:
            raise RuntimeError("SCHP produced an all-background segmentation mask.")

        logger.info(
            "[SCHP][SUCCESS] Detected %d semantic parts: %s | Time=%.3fs | Peak VRAM=%s MB",
            len(non_bg),
            non_bg,
            duration_s,
            peak_gpu_mb,
        )

        save_stage_metrics(
            "schp",
            {
                "model_name": "SCHP (Self-Correction Human Parsing - LIP)",
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_seg)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "image_size": {"width": width, "height": height},
                    "detected_parts": detected_parts,
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[SCHP][FAILED] %s", exc)
        save_stage_metrics(
            "schp",
            {
                "model_name": "SCHP (Self-Correction Human Parsing - LIP)",
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_seg)],
                "status": "FAILED",
                "error_details": str(exc),
            },
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
