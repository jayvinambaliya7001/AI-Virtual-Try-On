"""Model 4: DensePose Human Surface Mapping (Sequential Local Execution)."""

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

    parser = argparse.ArgumentParser(description="Run DensePose human surface mapping locally.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PERSON_IMAGE, help="Path to person image")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--score-thresh", type=float, default=0.8, help="Detection score threshold")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_densepose")
    ensure_backend_sys_path()

    repo_url = "https://github.com/facebookresearch/detectron2 (projects/DensePose)"
    repo_dir = REPOS_DIR / "detectron2"
    weights_path = MODELS_DIR / "densepose" / "model_final_162be9.pkl"
    out_map = args.output_dir / "04_densepose_map.png"

    t_start = time.perf_counter()
    device_used = "unknown"
    peak_gpu_mb = None

    try:
        # STEP 1: Check repository
        logger.info("[DensePose][STEP 1] Checking Detectron2 / DensePose repository...")
        check_or_clone_repo(repo_dir, "https://github.com/facebookresearch/detectron2.git", logger)

        # STEP 3 & 4: Check Python dependencies
        logger.info("[DensePose][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "detectron2": "detectron2",
                "fvcore": "fvcore",
                "iopath": "iopath",
                "omegaconf": "omegaconf",
                "yacs": "yacs",
                "av": "av",
                "pycocotools": "pycocotools",
                "cv2": "opencv-python",
                "numpy": "numpy",
                "PIL": "pillow",
                "httpx": "httpx",
            },
            logger,
        )

        import cv2
        import torch
        from app.models.densepose import _run_densepose_inference, ensure_densepose_weights
        from app.services.image_processing import pil_to_bgr, validate_and_load_rgb

        # STEP 2 & 5: Check/download pretrained weights
        logger.info("[DensePose][STEP 2 & 5] Checking pretrained weights at %s ...", weights_path)
        weights_path = ensure_densepose_weights()
        logger.info(
            "[DensePose] Pretrained weights ready: %s (%.2f MB)",
            weights_path,
            weights_path.stat().st_size / (1024 * 1024),
        )

        pil_img, width, height = validate_and_load_rgb(args.input)
        bgr_img = pil_to_bgr(pil_img)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        # STEP 6 & 7: Load model and run inference with OOM -> CPU fallback
        clear_gpu_memory()
        reset_gpu_stats()
        before_mem = get_gpu_memory_snapshot()
        logger.info("[DensePose][STEP 6] Memory before load: %s", before_mem)

        out_seg_black = args.output_dir / "04_densepose_seg_black.png"
        device_used = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            try:
                logger.info("[DensePose][STEP 6-7] Running DensePose R_50_FPN_s1x on %s ...", device_used)
                vis_bgr, num_instances = _run_densepose_inference(
                    weights_path,
                    bgr_img,
                    device_str=device_used,
                    score_thresh=args.score_thresh,
                    save_black_seg_path=out_seg_black,
                )
            except Exception as exc:
                if device_used != "cpu" and is_cuda_oom(exc):
                    logger.warning("[DensePose] CUDA OOM (%s); falling back to CPU.", exc)
                    clear_gpu_memory()
                    device_used = "cpu"
                    vis_bgr, num_instances = _run_densepose_inference(
                        weights_path,
                        bgr_img,
                        device_str="cpu",
                        score_thresh=args.score_thresh,
                        save_black_seg_path=out_seg_black,
                    )
                else:
                    raise

            after_infer_mem = get_gpu_memory_snapshot()
            if after_infer_mem["cuda_available"] and device_used.startswith("cuda"):
                peak_gpu_mb = after_infer_mem["peak_reserved_mb"]
            logger.info("[DensePose][STEP 10] Memory after inference: %s", after_infer_mem)
        finally:
            # STEP 11: Unload & clear CUDA cache
            clear_gpu_memory()
            logger.info("[DensePose][STEP 11] Memory after unload: %s", get_gpu_memory_snapshot())

        if num_instances < 1:
            raise RuntimeError(f"DensePose detected 0 person instances in {args.input}")

        # STEP 8: Save visualization
        cv2.imwrite(str(out_map), vis_bgr)
        duration_s = round(time.perf_counter() - t_start, 3)

        # STEP 9: Validate & display output
        maybe_display_image(out_map, logger, show=args.show)

        logger.info(
            "[DensePose][SUCCESS] Detected %d instance(s) | Time=%.3fs | Peak VRAM=%s MB",
            num_instances,
            duration_s,
            peak_gpu_mb,
        )

        save_stage_metrics(
            "densepose",
            {
                "model_name": "DensePose (R_50_FPN_s1x)",
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_map)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "instances_detected": num_instances,
                    "image_size": {"width": width, "height": height},
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[DensePose][FAILED] %s", exc)
        save_stage_metrics(
            "densepose",
            {
                "model_name": "DensePose (R_50_FPN_s1x)",
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_map)],
                "status": "FAILED",
                "error_details": str(exc),
            },
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
