"""Model 1: YOLOv8 Person Detection (Sequential Local Execution)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

from _common import (
    DEFAULT_PERSON_IMAGE,
    MODELS_DIR,
    OUTPUTS_DIR,
    check_and_ensure_dependencies,
    clear_gpu_memory,
    ensure_backend_sys_path,
    ensure_venv_python,
    get_gpu_memory_snapshot,
    is_cuda_oom,
    maybe_display_image,
    reset_gpu_stats,
    save_stage_metrics,
    setup_logging,
    validate_json_file,
)


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run YOLOv8 person detection locally.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PERSON_IMAGE, help="Path to person image")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_yolo")
    ensure_backend_sys_path()

    repo_url = "https://github.com/ultralytics/ultralytics (AGPL-3.0 / pip package ultralytics)"
    weights_path = MODELS_DIR / "yolo" / "yolov8n.pt"
    out_img = args.output_dir / "01_yolo_detection.jpg"
    out_json = args.output_dir / "01_yolo_detection.json"

    t_start = time.perf_counter()
    device_used = "unknown"
    peak_gpu_mb = None

    try:
        # STEP 1: Check repository/package availability
        logger.info("[YOLOv8][STEP 1] Verifying Ultralytics YOLOv8 implementation...")
        # STEP 3 & 4: Check Python dependencies & install only if missing
        logger.info("[YOLOv8][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "ultralytics": "ultralytics==8.3.75",
                "cv2": "opencv-python",
                "PIL": "pillow",
            },
            logger,
        )

        import torch
        from ultralytics import YOLO
        from app.models.yolo import ensure_yolo_weights
        from app.services.image_processing import pil_to_bgr, validate_and_load_rgb

        # STEP 2 & 5: Check/download official pretrained weights
        logger.info("[YOLOv8][STEP 2 & 5] Checking pretrained weights at %s ...", weights_path)
        weights_path = ensure_yolo_weights()
        logger.info("[YOLOv8] Pretrained weights ready: %s (%.2f MB)", weights_path, weights_path.stat().st_size / (1024 * 1024))

        pil_img, width, height = validate_and_load_rgb(args.input)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        # STEP 6 & 7: Load model and run real inference with OOM fallback
        clear_gpu_memory()
        reset_gpu_stats()
        before_mem = get_gpu_memory_snapshot()
        logger.info("[YOLOv8][STEP 6] Memory before load: %s", before_mem)

        device_used = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = None
        results = None
        try:
            try:
                logger.info("[YOLOv8][STEP 6-7] Loading YOLOv8n on %s and running inference on %s ...", device_used, args.input)
                model = YOLO(str(weights_path))
                results = model.predict(
                    source=str(args.input),
                    classes=[0],
                    conf=args.conf,
                    device=device_used,
                    verbose=False,
                )
            except Exception as exc:
                if device_used != "cpu" and is_cuda_oom(exc):
                    logger.warning("[YOLOv8] CUDA OOM encountered (%s); falling back to CPU.", exc)
                    del model
                    model = None
                    clear_gpu_memory()
                    device_used = "cpu"
                    model = YOLO(str(weights_path))
                    results = model.predict(
                        source=str(args.input),
                        classes=[0],
                        conf=args.conf,
                        device="cpu",
                        verbose=False,
                    )
                else:
                    raise

            after_infer_mem = get_gpu_memory_snapshot()
            if after_infer_mem["cuda_available"] and device_used.startswith("cuda"):
                peak_gpu_mb = after_infer_mem["peak_reserved_mb"]
            logger.info("[YOLOv8][STEP 10] Memory after inference: %s", after_infer_mem)
        finally:
            # STEP 11: Unload model and clear GPU memory
            if model is not None:
                del model
            clear_gpu_memory()
            after_unload_mem = get_gpu_memory_snapshot()
            logger.info("[YOLOv8][STEP 11] Memory after unload: %s", after_unload_mem)

        # STEP 8: Parse detections, annotate image, save JSON & JPG
        import cv2

        detections = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for idx, (xyxy, score, cls_id) in enumerate(
                zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())
            ):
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
            raise RuntimeError(f"YOLOv8 detected 0 people in {args.input}")

        primary_idx = max(range(len(detections)), key=lambda i: detections[i]["area_ratio"] * detections[i]["confidence"])
        annotated = pil_to_bgr(pil_img)
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            color = (255, 110, 20) if idx == primary_idx else (160, 160, 160)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if idx == primary_idx else 2)
            label = f"person {det['confidence']:.2f}" + (" [primary]" if idx == primary_idx else "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imwrite(str(out_img), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        duration_s = round(time.perf_counter() - t_start, 3)

        payload: Dict[str, Any] = {
            "model": "YOLOv8",
            "weights": str(weights_path),
            "device": device_used,
            "duration_seconds": duration_s,
            "peak_gpu_memory_mb": peak_gpu_mb,
            "image_size": {"width": width, "height": height},
            "person_count": len(detections),
            "primary_person_index": primary_idx,
            "primary_bbox": detections[primary_idx]["bbox"],
            "detections": detections,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # STEP 9: Validate & display output results
        maybe_display_image(out_img, logger, show=args.show)
        parsed = validate_json_file(out_json)
        assert parsed["person_count"] >= 1, "Person detection validation failed"

        logger.info(
            "[YOLOv8][SUCCESS] Detected %d person(s). Primary bbox=%s conf=%.4f | Time=%.3fs | Peak VRAM=%s MB",
            parsed["person_count"],
            parsed["primary_bbox"],
            detections[primary_idx]["confidence"],
            duration_s,
            peak_gpu_mb,
        )

        save_stage_metrics(
            "yolo",
            {
                "model_name": "YOLOv8",
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_img), str(out_json)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "person_count": parsed["person_count"],
                    "primary_bbox": parsed["primary_bbox"],
                    "confidence": detections[primary_idx]["confidence"],
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[YOLOv8][FAILED] %s", exc)
        save_stage_metrics(
            "yolo",
            {
                "model_name": "YOLOv8",
                "repository": repo_url,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_img), str(out_json)],
                "status": "FAILED",
                "error_details": str(exc),
            },
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
