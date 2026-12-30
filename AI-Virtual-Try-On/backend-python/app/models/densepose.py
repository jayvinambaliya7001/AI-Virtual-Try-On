import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import httpx
import numpy as np
import torch

from app.config import MODELS_DIR, PYTHON_BACKEND_DIR
from app.model_manager import (
    acquire_model_lock,
    clear_gpu_memory,
    format_oom_error,
    get_preferred_device,
    is_cuda_oom,
    log_memory_state,
)
from app.services.image_processing import (
    pil_to_bgr,
    validate_and_load_rgb,
    verify_image_output,
)

logger = logging.getLogger("tryon.models.densepose")

DENSEPOSE_PROJECT_DIR = PYTHON_BACKEND_DIR / "repos" / "detectron2" / "projects" / "DensePose"
DENSEPOSE_CFG_PATH = DENSEPOSE_PROJECT_DIR / "configs" / "densepose_rcnn_R_50_FPN_s1x.yaml"
DENSEPOSE_MODELS_DIR = MODELS_DIR / "densepose"
DENSEPOSE_WEIGHTS_PATH = DENSEPOSE_MODELS_DIR / "model_final_162be9.pkl"

DENSEPOSE_WEIGHT_URLS = [
    "https://huggingface.co/yisol/IDM-VTON/resolve/main/densepose/model_final_162be9.pkl",
    "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl",
]


def ensure_densepose_weights() -> Path:
    DENSEPOSE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if DENSEPOSE_WEIGHTS_PATH.exists() and DENSEPOSE_WEIGHTS_PATH.stat().st_size > 100_000_000:
        return DENSEPOSE_WEIGHTS_PATH

    last_err = None
    tmp_path = DENSEPOSE_WEIGHTS_PATH.with_suffix(".pkl.part")
    for url in DENSEPOSE_WEIGHT_URLS:
        try:
            logger.info("Downloading official DensePose weights from %s ...", url)
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(300.0, connect=15.0)) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
            if tmp_path.stat().st_size > 100_000_000:
                tmp_path.replace(DENSEPOSE_WEIGHTS_PATH)
                return DENSEPOSE_WEIGHTS_PATH
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading DensePose weights from %s: %s", url, exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Could not download DensePose weights: {last_err}")


def _run_densepose_inference(
    weights_path: Path,
    bgr_img: np.ndarray,
    device_str: str,
    score_thresh: float = 0.8,
    save_black_seg_path: Optional[Path] = None,
) -> tuple[np.ndarray, int]:
    if not DENSEPOSE_PROJECT_DIR.exists():
        raise RuntimeError(f"DensePose project directory not found at {DENSEPOSE_PROJECT_DIR}")

    dp_str = str(DENSEPOSE_PROJECT_DIR)
    if dp_str not in sys.path:
        sys.path.insert(0, dp_str)

    from detectron2.config import get_cfg
    from detectron2.engine.defaults import DefaultPredictor
    from densepose import add_densepose_config
    from densepose.vis.densepose_results import DensePoseResultsFineSegmentationVisualizer
    from densepose.vis.extractor import create_extractor

    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(str(DENSEPOSE_CFG_PATH))
    cfg.MODEL.WEIGHTS = str(weights_path)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    cfg.MODEL.DEVICE = "cuda" if device_str.startswith("cuda") else "cpu"
    cfg.freeze()

    predictor = DefaultPredictor(cfg)
    try:
        with torch.no_grad():
            outputs = predictor(bgr_img)["instances"]

        visualizer = DensePoseResultsFineSegmentationVisualizer(cfg=cfg)
        extractor = create_extractor(visualizer)
        extracted = extractor(outputs)

        # Human-readable visualization (grayscale backdrop + colored segmentation)
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        canvas = np.tile(gray[:, :, np.newaxis], [1, 1, 3])
        vis_bgr = visualizer.visualize(canvas, extracted)

        # Exact black-background DensePose segmentation required by Leffa viton_hd
        if save_black_seg_path is not None:
            black_canvas = np.zeros_like(bgr_img)
            seg_black_bgr = visualizer.visualize(black_canvas, extracted)
            save_black_seg_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_black_seg_path), seg_black_bgr)

        num_instances = len(outputs) if outputs is not None else 0
        return vis_bgr, int(num_instances)
    finally:
        del predictor
        clear_gpu_memory()


def run_densepose(person_image_path: Path, job_output_dir: Path) -> Dict[str, Any]:
    """
    Phase 4: Run DensePose (R_50_FPN_s1x) and save:
      - 04_densepose_map.png
    """
    job_output_dir.mkdir(parents=True, exist_ok=True)
    out_map_path = job_output_dir / "04_densepose_map.png"
    out_black_seg_path = job_output_dir / "04_densepose_seg_black.png"

    pil_img, width, height = validate_and_load_rgb(person_image_path)
    bgr_img = pil_to_bgr(pil_img)
    weights_path = ensure_densepose_weights()

    device = get_preferred_device(allow_gpu=True)
    start_t = time.perf_counter()

    with acquire_model_lock():
        log_memory_state("DensePose", "before_load")
        try:
            try:
                vis_bgr, num_instances = _run_densepose_inference(
                    weights_path,
                    bgr_img,
                    device_str=device,
                    save_black_seg_path=out_black_seg_path,
                )
            except Exception as exc:
                if device != "cpu" and is_cuda_oom(exc):
                    logger.warning(
                        "%s — falling back to CPU for DensePose.",
                        format_oom_error("DensePose", exc),
                    )
                    clear_gpu_memory()
                    device = "cpu"
                    vis_bgr, num_instances = _run_densepose_inference(
                        weights_path,
                        bgr_img,
                        device_str="cpu",
                        save_black_seg_path=out_black_seg_path,
                    )
                else:
                    raise
        finally:
            clear_gpu_memory()
            log_memory_state("DensePose", "after_unload")

    duration = round(time.perf_counter() - start_t, 3)

    cv2.imwrite(str(out_map_path), vis_bgr)
    verify_image_output(out_map_path)

    return {
        "output_map": str(out_map_path),
        "instances_detected": num_instances,
        "image_size": {"width": width, "height": height},
        "device": device,
        "duration": duration,
    }
