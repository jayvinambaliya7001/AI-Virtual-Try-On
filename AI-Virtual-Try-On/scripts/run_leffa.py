"""Model 5: Leffa Virtual Try-On (Sequential Low-VRAM Local Execution — replaces IDM-VTON)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from _common import (
    DEFAULT_CLOTHES_IMAGE,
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
    maybe_display_image,
    save_stage_metrics,
    setup_logging,
)


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run official Leffa virtual try-on locally.")
    parser.add_argument("--person", type=Path, default=DEFAULT_PERSON_IMAGE, help="Path to person image")
    parser.add_argument("--cloth", type=Path, default=DEFAULT_CLOTHES_IMAGE, help="Path to garment image")
    parser.add_argument("--category", type=str, default="upper_body", help="Garment category: upper_body | lower_body | dresses")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--output-file", type=Path, default=None, help="Explicit output PNG path (default: output-dir/05_final_tryon.png)")
    parser.add_argument("--width", type=int, default=576, help="Inference width")
    parser.add_argument("--height", type=int, default=768, help="Inference height")
    parser.add_argument("--steps", type=int, default=30, help="DDPM denoising steps (30 = official Leffa accuracy)")
    parser.add_argument("--guidance-scale", type=float, default=2.5, help="Guidance scale (2.5 = official Leffa default)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-ref-accel", action="store_true", default=True, help="Disable reference UNet caching acceleration for better fabric accuracy")
    parser.add_argument("--disable-mask-refinement", action="store_true", help="Disable OpenCV mask refinement")
    parser.add_argument("--repaint", action="store_true", help="Enable Leffa internal repaint blending")
    parser.add_argument("--schp-seg", type=Path, default=None, help="Explicit Stage 4 SCHP segmentation PNG path")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_leffa")
    ensure_backend_sys_path()

    repo_url = "https://github.com/franciszzj/Leffa"
    repo_dir = REPOS_DIR / "leffa"
    out_tryon = args.output_file or (args.output_dir / "05_final_tryon.png")

    schp_seg_path = args.schp_seg if args.schp_seg is not None else (args.output_dir / "02_schp_segmentation.png")
    dwpose_json_path = args.output_dir / "03_dwpose_keypoints.json"
    dp_black_path = args.output_dir / "04_densepose_seg_black.png"
    dp_map_path = args.output_dir / "04_densepose_map.png"

    t_start = time.perf_counter()
    device_used = "unknown"
    peak_gpu_mb = None

    try:
        logger.info("[Leffa][STEP 1] Checking official Leffa repository...")
        check_or_clone_repo(repo_dir, f"{repo_url}.git", logger)

        logger.info("[Leffa][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "torchvision": "torchvision",
                "diffusers": "diffusers",
                "transformers": "transformers",
                "accelerate": "accelerate",
                "huggingface_hub": "huggingface_hub",
                "einops": "einops",
                "PIL": "pillow",
                "numpy": "numpy",
                "cv2": "opencv-python",
            },
            logger,
        )

        from app.models.leffa import run_leffa_tryon
        from app.models.leffa.config import CATEGORY_TO_MODEL_TYPE, LEFFA_CHECKPOINTS, normalize_category

        category = normalize_category(args.category)
        model_type = CATEGORY_TO_MODEL_TYPE[category]
        weights_path = LEFFA_CHECKPOINTS[model_type]

        clear_gpu_memory()
        logger.info("[Leffa][STEP 6] Memory before load: %s", get_gpu_memory_snapshot())

        res = run_leffa_tryon(
            person_image_path=args.person,
            garment_image_path=args.cloth,
            output_path=out_tryon,
            garment_category=category,
            schp_seg_path=schp_seg_path if schp_seg_path.exists() else None,
            dwpose_json_path=dwpose_json_path if dwpose_json_path.exists() else None,
            densepose_seg_black_path=dp_black_path if dp_black_path.exists() else None,
            densepose_map_path=dp_map_path if dp_map_path.exists() else None,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            ref_acceleration=not args.no_ref_accel,
            repaint=bool(args.repaint),
            enable_mask_refinement=not args.disable_mask_refinement,
            device=args.device,
            unload_after=True,
        )

        device_used = res["device"]
        peak_gpu_mb = res["peak_gpu_memory_mb"]
        duration_s = round(time.perf_counter() - t_start, 3)

        maybe_display_image(out_tryon, logger, show=args.show)
        logger.info("[Leffa][STEP 11] Memory after unload: %s", get_gpu_memory_snapshot())
        logger.info(
            "[Leffa][SUCCESS] %s (%s) %dx%d | Device=%s | Time=%.3fs | Peak VRAM=%s MB",
            res["model_name"],
            category,
            res["width"],
            res["height"],
            device_used,
            duration_s,
            peak_gpu_mb,
        )

        save_stage_metrics(
            "leffa",
            {
                "model_name": res["model_name"],
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_tryon)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": res,
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[Leffa][FAILED] %s", exc)
        save_stage_metrics(
            "leffa",
            {
                "model_name": "Leffa Virtual Try-On",
                "repository": repo_url,
                "pretrained_weights": str(MODELS_DIR / "leffa"),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [],
                "status": "FAILED",
                "error_details": str(exc),
            },
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
