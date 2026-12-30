"""Model 3: DWPose Human Pose Estimation (Sequential Local Execution)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    save_stage_metrics,
    setup_logging,
    maybe_display_image,
    validate_json_file,
)


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run DWPose pose estimation locally.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PERSON_IMAGE, help="Path to person image")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_dwpose")
    ensure_backend_sys_path()

    repo_url = "https://github.com/IDEA-Research/DWPose"
    repo_dir = REPOS_DIR / "dwpose"
    yolox_path = MODELS_DIR / "dwpose" / "yolox_l.onnx"
    pose_path = MODELS_DIR / "dwpose" / "dw-ll_ucoco_384.onnx"
    out_img = args.output_dir / "03_dwpose_skeleton.jpg"
    out_json = args.output_dir / "03_dwpose_keypoints.json"

    t_start = time.perf_counter()
    device_used = "unknown"
    peak_gpu_mb = None

    try:
        # STEP 1: Check repository
        logger.info("[DWPose][STEP 1] Checking DWPose repository...")
        check_or_clone_repo(repo_dir, f"{repo_url}.git", logger)

        # STEP 3 & 4: Check Python dependencies
        logger.info("[DWPose][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "onnxruntime": "onnxruntime-gpu==1.20.2",
                "cv2": "opencv-python",
                "numpy": "numpy",
                "PIL": "pillow",
                "httpx": "httpx",
            },
            logger,
        )

        import cv2
        import numpy as np
        from app.models.dwpose import (
            OPENPOSE_BODY_NAMES,
            _create_ort_session,
            _load_dwpose_helpers,
            ensure_dwpose_weights,
        )
        from app.services.image_processing import pil_to_bgr, validate_and_load_rgb

        # STEP 2 & 5: Check/download ONNX weights
        logger.info("[DWPose][STEP 2 & 5] Checking pretrained ONNX weights...")
        yolox_path, pose_path = ensure_dwpose_weights()
        logger.info(
            "[DWPose] Pretrained weights ready: %s (%.2f MB), %s (%.2f MB)",
            yolox_path,
            yolox_path.stat().st_size / (1024 * 1024),
            pose_path,
            pose_path.stat().st_size / (1024 * 1024),
        )

        pil_img, width, height = validate_and_load_rgb(args.input)
        bgr_img = pil_to_bgr(pil_img)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        inference_detector, inference_pose, util = _load_dwpose_helpers()

        # STEP 6 & 7: Sequential ONNX Runtime inference (Detector then Pose)
        clear_gpu_memory()
        baseline_mem = get_gpu_memory_snapshot()
        baseline_free = baseline_mem["free_vram_mb"]
        min_free = baseline_free
        logger.info("[DWPose][STEP 6] Memory before load: %s", baseline_mem)

        det_provider = "unknown"
        pose_provider = "unknown"

        sess_det = None
        sess_pose = None
        try:
            sess_det, det_provider = _create_ort_session(yolox_path)
            logger.info("[DWPose][STEP 6-7] Running YOLOX-L detector (%s)...", det_provider)
            det_result = inference_detector(sess_det, bgr_img)
            snap1 = get_gpu_memory_snapshot()
            if snap1["cuda_available"]:
                min_free = min(min_free, snap1["free_vram_mb"])
        finally:
            if sess_det is not None:
                del sess_det
            clear_gpu_memory()

        try:
            sess_pose, pose_provider = _create_ort_session(pose_path)
            logger.info("[DWPose][STEP 6-7] Running DW-LL UCOCO 384 pose (%s)...", pose_provider)
            keypoints_raw, scores_raw = inference_pose(sess_pose, det_result, bgr_img)
            snap2 = get_gpu_memory_snapshot()
            if snap2["cuda_available"]:
                min_free = min(min_free, snap2["free_vram_mb"])
        finally:
            if sess_pose is not None:
                del sess_pose
            clear_gpu_memory()

        after_unload = get_gpu_memory_snapshot()
        logger.info("[DWPose][STEP 11] Memory after unload: %s", after_unload)

        if baseline_mem["cuda_available"] and ("CUDA" in det_provider or "CUDA" in pose_provider):
            device_used = f"cuda:0 ({det_provider} / {pose_provider})"
            delta_mb = round(max(0.0, baseline_free - min_free), 2)
            peak_gpu_mb = delta_mb
        else:
            device_used = f"cpu ({det_provider} / {pose_provider})"

        # STEP 8: Convert keypoints to OpenPose 134, render skeleton, save JPG & JSON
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

        candidate = keypoints_px.copy()
        subset = scores.copy()
        nums, _, locs = candidate.shape
        candidate[..., 0] /= float(width)
        candidate[..., 1] /= float(height)

        body = candidate[:, :18].copy().reshape(nums * 18, locs)
        body_subset = subset[:, :18].copy()
        for i in range(len(body_subset)):
            for j in range(len(body_subset[i])):
                body_subset[i][j] = int(18 * i + j) if body_subset[i][j] > 0.3 else -1

        candidate[subset < 0.3] = -1
        faces = candidate[:, 24:92]
        hands = np.vstack([candidate[:, 92:113], candidate[:, 113:]])

        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas = util.draw_bodypose(canvas, body, body_subset)
        canvas = util.draw_handpose(canvas, hands)
        canvas = util.draw_facepose(canvas, faces)

        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_img), canvas_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        duration_s = round(time.perf_counter() - t_start, 3)

        payload = {
            "model": "DWPose",
            "detector_onnx": str(yolox_path),
            "pose_onnx": str(pose_path),
            "providers": {"detector": det_provider, "pose": pose_provider},
            "duration_seconds": duration_s,
            "peak_gpu_memory_delta_mb": peak_gpu_mb,
            "image_size": {"width": width, "height": height},
            "person_count": int(num_people),
            "people": people_json,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # STEP 9: Validate & display outputs
        maybe_display_image(out_img, logger, show=args.show)
        parsed = validate_json_file(out_json)
        if parsed["person_count"] < 1:
            raise RuntimeError("DWPose detected 0 people.")
        visible_joints = sum(1 for kp in parsed["people"][0]["body_keypoints_18"] if kp["visible"])
        if visible_joints < 5:
            raise RuntimeError(f"DWPose detected too few visible body joints ({visible_joints}).")

        logger.info(
            "[DWPose][SUCCESS] Detected %d person(s), %d/18 visible body joints | Time=%.3fs | VRAM delta=%s MB",
            parsed["person_count"],
            visible_joints,
            duration_s,
            peak_gpu_mb,
        )

        save_stage_metrics(
            "dwpose",
            {
                "model_name": "DWPose (YOLOX-L + DW-LL UCOCO 384)",
                "repository": repo_url,
                "pretrained_weights": f"{yolox_path}; {pose_path}",
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_img), str(out_json)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "person_count": parsed["person_count"],
                    "visible_body_joints": visible_joints,
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[DWPose][FAILED] %s", exc)
        save_stage_metrics(
            "dwpose",
            {
                "model_name": "DWPose (YOLOX-L + DW-LL UCOCO 384)",
                "repository": repo_url,
                "pretrained_weights": f"{yolox_path}; {pose_path}",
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
