import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import httpx
import numpy as np
import onnxruntime as ort

from app.config import MODELS_DIR, PYTHON_BACKEND_DIR
from app.model_manager import acquire_model_lock, clear_gpu_memory, log_memory_state
from app.services.image_processing import (
    pil_to_bgr,
    validate_and_load_rgb,
    verify_image_output,
    verify_json_output,
)

logger = logging.getLogger("tryon.models.dwpose")

DWPOSE_REPO_SUBDIR = (
    PYTHON_BACKEND_DIR
    / "repos"
    / "dwpose"
    / "ControlNet-v1-1-nightly"
    / "annotator"
    / "dwpose"
)
DWPOSE_MODELS_DIR = MODELS_DIR / "dwpose"
YOLOX_ONNX_PATH = DWPOSE_MODELS_DIR / "yolox_l.onnx"
DWPOSE_ONNX_PATH = DWPOSE_MODELS_DIR / "dw-ll_ucoco_384.onnx"

YOLOX_URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/yolox_l.onnx"
DWPOSE_URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx"

OPENPOSE_BODY_NAMES = [
    "Nose",
    "Neck",
    "RShoulder",
    "RElbow",
    "RWrist",
    "LShoulder",
    "LElbow",
    "LWrist",
    "RHip",
    "RKnee",
    "RAnkle",
    "LHip",
    "LKnee",
    "LAnkle",
    "REye",
    "LEye",
    "REar",
    "LEar",
]


def _download_file(url: str, dest: Path, min_bytes: int) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s ...", url, dest)
    with httpx.Client(follow_redirects=True, timeout=300.0) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest} unexpectedly small ({tmp.stat().st_size} bytes)")
    tmp.replace(dest)
    return dest


def ensure_dwpose_weights() -> tuple[Path, Path]:
    yolox = _download_file(YOLOX_URL, YOLOX_ONNX_PATH, min_bytes=50_000_000)
    pose = _download_file(DWPOSE_URL, DWPOSE_ONNX_PATH, min_bytes=50_000_000)
    return yolox, pose


def _register_torch_cuda_dlls() -> None:
    """Expose PyTorch's bundled CUDA/cuDNN DLLs to onnxruntime-gpu on Windows."""
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
    except Exception:
        pass


def _create_ort_session(onnx_path: Path) -> tuple[ort.InferenceSession, str]:
    _register_torch_cuda_dlls()
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        try:
            sess = ort.InferenceSession(
                str(onnx_path),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            active = sess.get_providers()[0]
            return sess, active
        except Exception as exc:
            logger.warning(
                "CUDAExecutionProvider failed for %s (%s); falling back to CPUExecutionProvider.",
                onnx_path.name,
                exc,
            )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return sess, "CPUExecutionProvider"


def _load_dwpose_helpers():
    if not DWPOSE_REPO_SUBDIR.exists():
        raise RuntimeError(f"DWPose repo files missing at {DWPOSE_REPO_SUBDIR}")
    parent_annotator = str(DWPOSE_REPO_SUBDIR.parent)
    if parent_annotator not in sys.path:
        sys.path.insert(0, parent_annotator)

    from dwpose import util
    from dwpose.onnxdet import inference_detector
    from dwpose.onnxpose import inference_pose

    return inference_detector, inference_pose, util


def run_dwpose(person_image_path: Path, job_output_dir: Path) -> Dict[str, Any]:
    """
    Phase 3: Run DWPose (YOLOX-L + DW-LL UCOCO 384 ONNX) and save:
      - 03_dwpose_keypoints.json
      - 03_dwpose_skeleton.jpg
    """
    job_output_dir.mkdir(parents=True, exist_ok=True)
    out_json_path = job_output_dir / "03_dwpose_keypoints.json"
    out_img_path = job_output_dir / "03_dwpose_skeleton.jpg"

    pil_img, width, height = validate_and_load_rgb(person_image_path)
    bgr_img = pil_to_bgr(pil_img)

    yolox_path, pose_path = ensure_dwpose_weights()
    inference_detector, inference_pose, util = _load_dwpose_helpers()

    start_t = time.perf_counter()
    det_provider = "unknown"
    pose_provider = "unknown"

    with acquire_model_lock():
        log_memory_state("DWPose", "before_load")
        try:
            # Stage 3A: Person detector (YOLOX-L ONNX)
            sess_det, det_provider = _create_ort_session(yolox_path)
            try:
                det_result = inference_detector(sess_det, bgr_img)
            finally:
                del sess_det
                clear_gpu_memory()

            # Stage 3B: WholeBody pose estimator (DW-LL UCOCO 384 ONNX)
            sess_pose, pose_provider = _create_ort_session(pose_path)
            try:
                keypoints_raw, scores_raw = inference_pose(sess_pose, det_result, bgr_img)
            finally:
                del sess_pose
                clear_gpu_memory()
        finally:
            clear_gpu_memory()
            log_memory_state("DWPose", "after_unload")

    duration = round(time.perf_counter() - start_t, 3)

    # Convert MMPose 133 keypoints to OpenPose 134 (with Neck at index 1)
    keypoints_info = np.concatenate((keypoints_raw, scores_raw[..., None]), axis=-1)
    neck = np.mean(keypoints_info[:, [5, 6]], axis=1)
    neck[:, 2:4] = np.logical_and(
        keypoints_info[:, 5, 2:4] > 0.3,
        keypoints_info[:, 6, 2:4] > 0.3,
    ).astype(int)
    new_keypoints_info = np.insert(keypoints_info, 17, neck, axis=1)

    mmpose_idx = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    openpose_idx = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    new_keypoints_info[:, openpose_idx] = new_keypoints_info[:, mmpose_idx]

    keypoints_px = new_keypoints_info[..., :2].copy()
    scores = new_keypoints_info[..., 2].copy()

    # Build JSON payload in pixel coordinates before normalizing for drawing
    people_json: List[Dict[str, Any]] = []
    num_people = keypoints_px.shape[0]
    for p_idx in range(num_people):
        body_pts = []
        for j_idx in range(18):
            x, y = keypoints_px[p_idx, j_idx]
            sc = float(scores[p_idx, j_idx])
            body_pts.append(
                {
                    "name": OPENPOSE_BODY_NAMES[j_idx],
                    "x": round(float(x), 2),
                    "y": round(float(y), 2),
                    "score": round(sc, 4),
                    "visible": sc > 0.3,
                }
            )
        people_json.append(
            {
                "person_index": p_idx,
                "body_keypoints_18": body_pts,
                "foot_keypoints_6": [
                    [round(float(keypoints_px[p_idx, k, 0]), 2), round(float(keypoints_px[p_idx, k, 1]), 2), round(float(scores[p_idx, k]), 4)]
                    for k in range(18, 24)
                ],
                "face_keypoints_count": 68,
                "left_hand_keypoints_count": 21,
                "right_hand_keypoints_count": 21,
            }
        )

    # Render DWPose skeleton using official util drawing functions
    candidate = keypoints_px.copy()
    subset = scores.copy()
    nums, _, locs = candidate.shape
    candidate[..., 0] /= float(width)
    candidate[..., 1] /= float(height)

    body = candidate[:, :18].copy().reshape(nums * 18, locs)
    body_subset = subset[:, :18].copy()
    for i in range(len(body_subset)):
        for j in range(len(body_subset[i])):
            if body_subset[i][j] > 0.3:
                body_subset[i][j] = int(18 * i + j)
            else:
                body_subset[i][j] = -1

    candidate[subset < 0.3] = -1
    faces = candidate[:, 24:92]
    hands = np.vstack([candidate[:, 92:113], candidate[:, 113:]])

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas = util.draw_bodypose(canvas, body, body_subset)
    canvas = util.draw_handpose(canvas, hands)
    canvas = util.draw_facepose(canvas, faces)

    # `util.draw_*` uses RGB palette conventions when converting HSV->RGB; save BGR for OpenCV
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_img_path), canvas_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    payload = {
        "model": "DWPose",
        "detector_onnx": str(yolox_path),
        "pose_onnx": str(pose_path),
        "providers": {"detector": det_provider, "pose": pose_provider},
        "duration_seconds": duration,
        "image_size": {"width": width, "height": height},
        "person_count": int(num_people),
        "people": people_json,
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    verify_image_output(out_img_path)
    verify_json_output(out_json_path)

    return {
        "output_keypoints_json": str(out_json_path),
        "output_skeleton": str(out_img_path),
        "person_count": int(num_people),
        "providers": {"detector": det_provider, "pose": pose_provider},
        "duration": duration,
    }
