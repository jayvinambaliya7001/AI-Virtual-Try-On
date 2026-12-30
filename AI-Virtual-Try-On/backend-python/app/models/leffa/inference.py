"""Inference runner for official Leffa virtual try-on (with 4GB VRAM optimization & CPU fallback)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from app.model_manager import clear_gpu_memory, is_cuda_oom
from app.models.leffa.config import (
    CATEGORY_TO_MODEL_TYPE,
    DEFAULT_LEFFA_CONFIG,
    normalize_category,
)
from app.models.leffa.loader import load_leffa_model, set_leffa_status, unload_leffa_model
from app.models.leffa.postprocessing import save_tryon_image, unpad_and_composite
from app.models.leffa.preprocessing import prepare_leffa_inputs
from app.services.garment_compositor import (
    measure_boundary_leakage_score,
    save_debug_comparison,
)

logger = logging.getLogger("tryon.models.leffa.inference")


def _reset_cuda_peak() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass


def _peak_vram_mb() -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    try:
        return round(torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def run_leffa_tryon(
    person_image_path: Path,
    garment_image_path: Path,
    output_path: Path,
    garment_category: str = "upper_body",
    schp_seg_path: Optional[Path] = None,
    dwpose_json_path: Optional[Path] = None,
    densepose_seg_black_path: Optional[Path] = None,
    densepose_map_path: Optional[Path] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    seed: Optional[int] = None,
    ref_acceleration: Optional[bool] = None,
    repaint: Optional[bool] = None,
    enable_mask_refinement: bool = True,
    device: Optional[str] = None,
    unload_after: bool = False,
) -> Dict[str, Any]:
    """Execute official Leffa virtual try-on end-to-end and return verified metadata."""
    category = normalize_category(garment_category)
    model_type = CATEGORY_TO_MODEL_TYPE[category]

    inf_w = int(width or DEFAULT_LEFFA_CONFIG.width)
    inf_h = int(height or DEFAULT_LEFFA_CONFIG.height)
    inf_steps = int(steps or DEFAULT_LEFFA_CONFIG.steps)
    inf_gs = float(guidance_scale if guidance_scale is not None else DEFAULT_LEFFA_CONFIG.guidance_scale)
    inf_seed = int(seed if seed is not None else DEFAULT_LEFFA_CONFIG.seed)
    inf_ref_acc = DEFAULT_LEFFA_CONFIG.ref_acceleration if ref_acceleration is None else bool(ref_acceleration)
    inf_repaint = DEFAULT_LEFFA_CONFIG.repaint if repaint is None else bool(repaint)

    t0 = time.perf_counter()
    peak_gpu_mb: Optional[float] = None
    exec_device = "unknown"

    try:
        set_leffa_status("Processing", error=None, model_type=model_type)
        infer = load_leffa_model(model_type=model_type, device=device, width=inf_w, height=inf_h)
        exec_device = str(infer.device)

        debug_dir = output_path.parent / "debug"
        results_dir = output_path.parent / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        prep = prepare_leffa_inputs(
            person_image_path=person_image_path,
            garment_image_path=garment_image_path,
            category=category,
            model_type=model_type,
            width=inf_w,
            height=inf_h,
            schp_seg_path=schp_seg_path,
            dwpose_json_path=dwpose_json_path,
            densepose_seg_black_path=densepose_seg_black_path,
            densepose_map_path=densepose_map_path,
            enable_mask_refinement=enable_mask_refinement,
            debug_dir=debug_dir,
        )

        if exec_device.startswith("cuda"):
            _reset_cuda_peak()

        try:
            with torch.no_grad():
                output = infer(
                    prep["batch"],
                    ref_acceleration=inf_ref_acc,
                    num_inference_steps=inf_steps,
                    guidance_scale=inf_gs,
                    seed=inf_seed,
                    repaint=inf_repaint,
                )
        except Exception as exc:
            if exec_device.startswith("cuda") and is_cuda_oom(exc):
                logger.warning("Leffa CUDA OOM at %dx%d (%s); retrying at 384x512...", inf_w, inf_h, exc)
                clear_gpu_memory()
                try:
                    inf_w, inf_h = 384, 512
                    prep = prepare_leffa_inputs(
                        person_image_path=person_image_path,
                        garment_image_path=garment_image_path,
                        category=category,
                        model_type=model_type,
                        width=inf_w,
                        height=inf_h,
                        schp_seg_path=schp_seg_path,
                        dwpose_json_path=dwpose_json_path,
                        densepose_seg_black_path=densepose_seg_black_path,
                        densepose_map_path=densepose_map_path,
                    )
                    with torch.no_grad():
                        output = infer(
                            prep["batch"],
                            ref_acceleration=True,
                            num_inference_steps=inf_steps,
                            guidance_scale=inf_gs,
                            seed=inf_seed,
                            repaint=inf_repaint,
                        )
                except Exception as exc2:
                    if is_cuda_oom(exc2):
                        logger.warning("Leffa CUDA OOM at 384x512 (%s); falling back to CPU.", exc2)
                        unload_leffa_model()
                        infer = load_leffa_model(model_type=model_type, device="cpu", width=inf_w, height=inf_h)
                        exec_device = "cpu"
                        with torch.no_grad():
                            output = infer(
                                prep["batch"],
                                ref_acceleration=True,
                                num_inference_steps=inf_steps,
                                guidance_scale=inf_gs,
                                seed=inf_seed,
                                repaint=inf_repaint,
                            )
                    else:
                        raise
            else:
                raise

        if exec_device.startswith("cuda"):
            peak_gpu_mb = _peak_vram_mb()

        gen_raw = output["generated_image"][0]
        raw_out_path = results_dir / "raw_leffa_output.png"
        save_tryon_image(gen_raw, raw_out_path)

        final_img = unpad_and_composite(gen_raw, prep["person_orig"], prep["mask_orig"], prep["crop_box"])
        saved_path = save_tryon_image(final_img, output_path)
        save_tryon_image(final_img, results_dir / "final_tryon_output.png")
        save_debug_comparison(
            prep["person_orig"],
            gen_raw,
            final_img,
            results_dir / "comparison.png",
        )
        import numpy as _np
        leakage_stats = measure_boundary_leakage_score(
            _np.array(prep["person_orig"].convert("RGB")),
            _np.array(final_img.convert("RGB")),
            _np.array(prep["mask_orig"].convert("L")),
        )
        elapsed_s = round(time.perf_counter() - t0, 3)

        set_leffa_status("Completed", error=None, model_type=model_type, device=exec_device)
        return {
            "success": True,
            "model_name": f"Leffa ({model_type})",
            "model_type": model_type,
            "garment_category": category,
            "output_path": str(saved_path),
            "raw_output_path": str(raw_out_path),
            "debug_dir": str(debug_dir),
            "leakage_stats": leakage_stats,
            "enable_mask_refinement": enable_mask_refinement,
            "repaint": inf_repaint,
            "device": exec_device,
            "width": final_img.width,
            "height": final_img.height,
            "inference_size": f"{inf_w}x{inf_h}",
            "steps": inf_steps,
            "guidance_scale": inf_gs,
            "ref_acceleration": inf_ref_acc,
            "processing_time_s": elapsed_s,
            "peak_gpu_memory_mb": peak_gpu_mb,
        }
    except Exception as exc:
        set_leffa_status("Failed", error=str(exc), model_type=model_type, device=exec_device)
        raise
    finally:
        if unload_after:
            unload_leffa_model()
        else:
            clear_gpu_memory()
