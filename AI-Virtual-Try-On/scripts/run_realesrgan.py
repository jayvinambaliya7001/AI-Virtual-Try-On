"""Model 6: Real-ESRGAN Super-Resolution & Detail Enhancement (Sequential Local Execution)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from _common import (
    MODELS_DIR,
    OUTPUTS_DIR,
    REPOS_DIR,
    check_and_ensure_dependencies,
    check_or_clone_repo,
    clear_gpu_memory,
    download_file_verified,
    ensure_torchvision_functional_tensor_shim,
    ensure_venv_python,
    get_gpu_memory_snapshot,
    is_cuda_oom,
    maybe_display_image,
    reset_gpu_stats,
    save_stage_metrics,
    setup_logging,
)

REALESRGAN_REPO_URL = "https://github.com/xinntao/Real-ESRGAN"
REALESRGAN_X2_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"


def _compute_target_outscale(width: int, height: int, requested_scale: float) -> float:
    """Avoid upscaling images that are already high resolution or exceeding 2048px long edge."""
    max_dim = max(width, height)
    if max_dim >= 1536:
        return 1.0
    if max_dim * requested_scale > 2048:
        return max(1.0, round(2048.0 / float(max_dim), 3))
    return requested_scale


def _run_upscale(
    weights_path: Path,
    bgr_img,
    outscale: float,
    tile: int,
    use_gpu: bool,
):
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
    half = bool(use_gpu and torch.cuda.is_available())
    gpu_id = 0 if half else None
    upsampler = RealESRGANer(
        scale=2,
        model_path=str(weights_path),
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=half,
        gpu_id=gpu_id,
    )
    try:
        output, _ = upsampler.enhance(bgr_img, outscale=outscale)
        return output
    finally:
        del upsampler, model
        clear_gpu_memory()


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run Real-ESRGAN enhancement locally.")
    parser.add_argument("--input", type=Path, default=None, help="Input try-on image (default: output-dir/05_final_tryon.png)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--scale", type=float, default=2.0, help="Target upscale factor (x2 recommended for 4GB VRAM)")
    parser.add_argument("--tile", type=int, default=256, help="Tile size for safe GTX 1650 low-VRAM inference")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_realesrgan")

    repo_dir = REPOS_DIR / "realesrgan"
    weights_path = MODELS_DIR / "realesrgan" / "RealESRGAN_x2plus.pth"
    in_path = args.input or (args.output_dir / "05_final_tryon.png")
    out_path = args.output_dir / "06_realesrgan_enhanced.png"

    t_start = time.perf_counter()
    device_used = "unknown"
    peak_gpu_mb = None

    try:
        logger.info("[Real-ESRGAN][STEP 1] Checking Real-ESRGAN repository...")
        check_or_clone_repo(repo_dir, f"{REALESRGAN_REPO_URL}.git", logger)

        logger.info("[Real-ESRGAN][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "torchvision": "torchvision",
                "basicsr": "basicsr",
                "realesrgan": "realesrgan",
                "cv2": "opencv-python",
                "numpy": "numpy",
                "httpx": "httpx",
            },
            logger,
        )
        ensure_torchvision_functional_tensor_shim()

        import cv2
        import torch

        if not in_path.exists():
            raise RuntimeError(f"Real-ESRGAN input image not found: {in_path}")

        logger.info("[Real-ESRGAN][STEP 2 & 5] Checking pretrained weights at %s ...", weights_path)
        download_file_verified(REALESRGAN_X2_URL, weights_path, min_bytes=50_000_000, logger=logger)
        logger.info(
            "[Real-ESRGAN] Pretrained weights ready: %s (%.2f MB)",
            weights_path,
            weights_path.stat().st_size / (1024 * 1024),
        )

        bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read input image: {in_path}")
        in_h, in_w = bgr.shape[:2]
        outscale = _compute_target_outscale(in_w, in_h, args.scale)
        logger.info(
            "[Real-ESRGAN] Input=%dx%d | Effective outscale=%.2fx | Tile=%d",
            in_w,
            in_h,
            outscale,
            args.tile,
        )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        clear_gpu_memory()
        reset_gpu_stats()
        logger.info("[Real-ESRGAN][STEP 6] Memory before load: %s", get_gpu_memory_snapshot())

        use_gpu = torch.cuda.is_available()
        device_used = f"cuda:0 (fp16, tile={args.tile})" if use_gpu else "cpu (fp32)"

        try:
            try:
                enhanced_bgr = _run_upscale(
                    weights_path=weights_path,
                    bgr_img=bgr,
                    outscale=outscale,
                    tile=args.tile,
                    use_gpu=use_gpu,
                )
            except Exception as exc:
                if use_gpu and is_cuda_oom(exc):
                    logger.warning("[Real-ESRGAN] CUDA OOM at tile=%d (%s); retrying with tile=128...", args.tile, exc)
                    clear_gpu_memory()
                    try:
                        device_used = "cuda:0 (fp16, tile=128 fallback)"
                        enhanced_bgr = _run_upscale(
                            weights_path=weights_path,
                            bgr_img=bgr,
                            outscale=outscale,
                            tile=128,
                            use_gpu=True,
                        )
                    except Exception as exc2:
                        if is_cuda_oom(exc2):
                            logger.warning("[Real-ESRGAN] CUDA OOM at tile=128 (%s); falling back to CPU...", exc2)
                            clear_gpu_memory()
                            device_used = "cpu (oom_fallback)"
                            enhanced_bgr = _run_upscale(
                                weights_path=weights_path,
                                bgr_img=bgr,
                                outscale=outscale,
                                tile=192,
                                use_gpu=False,
                            )
                        else:
                            raise
                else:
                    raise

            after_mem = get_gpu_memory_snapshot()
            if after_mem["cuda_available"] and device_used.startswith("cuda"):
                peak_gpu_mb = after_mem["peak_reserved_mb"]
            logger.info("[Real-ESRGAN][STEP 10] Memory after inference: %s", after_mem)
        finally:
            clear_gpu_memory()
            logger.info("[Real-ESRGAN][STEP 11] Memory after unload: %s", get_gpu_memory_snapshot())

        if outscale == 1.0 and enhanced_bgr.shape[:2] != (in_h, in_w):
            enhanced_bgr = cv2.resize(enhanced_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(out_path), enhanced_bgr)
        duration_s = round(time.perf_counter() - t_start, 3)
        maybe_display_image(out_path, logger, show=args.show)

        out_h, out_w = enhanced_bgr.shape[:2]
        logger.info(
            "[Real-ESRGAN][SUCCESS] %dx%d -> %dx%d | Device=%s | Time=%.3fs | Peak VRAM=%s MB",
            in_w,
            in_h,
            out_w,
            out_h,
            device_used,
            duration_s,
            peak_gpu_mb,
        )

        save_stage_metrics(
            "realesrgan",
            {
                "model_name": "Real-ESRGAN (RealESRGAN_x2plus)",
                "repository": REALESRGAN_REPO_URL,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_path)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "input_size": f"{in_w}x{in_h}",
                    "output_size": f"{out_w}x{out_h}",
                    "outscale_applied": outscale,
                    "tile_size": args.tile,
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[Real-ESRGAN][FAILED] %s", exc)
        save_stage_metrics(
            "realesrgan",
            {
                "model_name": "Real-ESRGAN (RealESRGAN_x2plus)",
                "repository": REALESRGAN_REPO_URL,
                "pretrained_weights": str(weights_path),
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
