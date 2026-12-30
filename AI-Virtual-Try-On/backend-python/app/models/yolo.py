import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import torch

from app.config import MODELS_DIR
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
    verify_json_output,
)

logger = logging.getLogger("tryon.models.yolo")

YOLO_DIR = MODELS_DIR / "yolo"
YOLO_WEIGHTS_PATH = YOLO_DIR / "yolov8n.pt"


class PersonNotDetectedError(RuntimeError):
    """Raised when YOLOv8 detects no person in the uploaded image."""


def ensure_yolo_weights() -> Path:
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    if YOLO_WEIGHTS_PATH.exists() and YOLO_WEIGHTS_PATH.stat().st_size > 0:
        return YOLO_WEIGHTS_PATH

    try:
        from ultralytics.utils.downloads import attempt_download_asset
    except ImportError as exc:
        raise RuntimeError(
            "Missing 'ultralytics' dependency for YOLOv8. Install ultralytics in backend-python."
        ) from exc

    logger.info("Downloading official YOLOv8n weights to %s ...", YOLO_WEIGHTS_PATH)
    downloaded = Path(attempt_download_asset(str(YOLO_WEIGHTS_PATH)))
    if not downloaded.exists() or downloaded.stat().st_size == 0:
        raise RuntimeError(f"Failed to download YOLOv8 weights to {YOLO_WEIGHTS_PATH}")
    return downloaded


def _run_yolo_inference(weights_path: Path, person_image_path: Path, device: str, conf: float = 0.25):
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    try:
        results = model.predict(
            source=str(person_image_path),
            classes=[0],  # COCO class 0 = person
            conf=conf,
            device=device,
            verbose=False,
        )
        return results
    finally:
        del model
        clear_gpu_memory()


def run_yolov8(person_image_path: Path, job_output_dir: Path, conf: float = 0.25) -> Dict[str, Any]:
    """
    Phase 1: Detect person(s) with YOLOv8 and save:
      - 01_yolo_detection.jpg
      - 01_yolo_detection.json
    """
    job_output_dir.mkdir(parents=True, exist_ok=True)
    out_img_path = job_output_dir / "01_yolo_detection.jpg"
    out_json_path = job_output_dir / "01_yolo_detection.json"

    pil_img, width, height = validate_and_load_rgb(person_image_path)
    weights_path = ensure_yolo_weights()

    device = get_preferred_device(allow_gpu=True)
    start_t = time.perf_counter()

    with acquire_model_lock():
        log_memory_state("YOLOv8", "before_load")
        try:
            try:
                results = _run_yolo_inference(weights_path, person_image_path, device=device, conf=conf)
            except Exception as exc:
                if device != "cpu" and is_cuda_oom(exc):
                    logger.warning("%s — falling back to CPU for YOLOv8.", format_oom_error("YOLOv8", exc))
                    clear_gpu_memory()
                    device = "cpu"
                    results = _run_yolo_inference(weights_path, person_image_path, device="cpu", conf=conf)
                else:
                    raise
        finally:
            clear_gpu_memory()
            log_memory_state("YOLOv8", "after_unload")

    duration = round(time.perf_counter() - start_t, 3)

    detections: List[Dict[str, Any]] = []
    if results and len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for idx, (xyxy, score, cls_id) in enumerate(zip(xyxy_list, conf_list, cls_list)):
            x1, y1, x2, y2 = [round(float(v), 2) for v in xyxy]
            area = max(0.0, (x2 - x1) * (y2 - y1))
            detections.append(
                {
                    "index": idx,
                    "class_id": int(cls_id),
                    "class_name": "person",
                    "confidence": round(float(score), 4),
                    "bbox": [x1, y1, x2, y2],
                    "width": round(x2 - x1, 2),
                    "height": round(y2 - y1, 2),
                    "area_ratio": round(area / float(width * height), 4),
                }
            )

    if not detections:
        raise PersonNotDetectedError(
            "YOLOv8 could not detect any person in the uploaded image. "
            "Please upload a clear photo showing a person."
        )

    # Primary person = largest area weighted by confidence
    primary_idx = max(
        range(len(detections)),
        key=lambda i: detections[i]["area_ratio"] * detections[i]["confidence"],
    )

    annotated_bgr = pil_to_bgr(pil_img)
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        color = (255, 110, 20) if idx == primary_idx else (160, 160, 160)
        thickness = 3 if idx == primary_idx else 2
        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, thickness)
        label = f"person {det['confidence']:.2f}" + (" [primary]" if idx == primary_idx else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated_bgr, (x1, ly1), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated_bgr,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_img_path), annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    payload = {
        "model": "YOLOv8",
        "weights": str(weights_path),
        "device": device,
        "duration_seconds": duration,
        "image_size": {"width": width, "height": height},
        "person_count": len(detections),
        "primary_person_index": primary_idx,
        "primary_bbox": detections[primary_idx]["bbox"],
        "detections": detections,
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    verify_image_output(out_img_path)
    verify_json_output(out_json_path)

    return {
        "output_image": str(out_img_path),
        "output_json": str(out_json_path),
        "primary_bbox": detections[primary_idx]["bbox"],
        "person_count": len(detections),
        "device": device,
        "duration": duration,
    }
