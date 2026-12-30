"""Model 7: Conditional GFPGAN Face Restoration (Sequential Local Execution)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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

GFPGAN_REPO_URL = "https://github.com/TencentARC/GFPGAN"
GFPGAN_V14_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"


def _detect_face_box(
    bgr_img,
    dwpose_json_path: Optional[Path],
) -> Optional[Tuple[int, int, int, int]]:
    """Locate primary person face bounding box using DWPose landmarks or OpenCV Haar cascade."""
    import cv2

    h, w = bgr_img.shape[:2]
    if dwpose_json_path and dwpose_json_path.exists():
        try:
            pose = json.loads(dwpose_json_path.read_text(encoding="utf-8"))
            pw = float(pose.get("image_size", {}).get("width", w))
            ph = float(pose.get("image_size", {}).get("height", h))
            people = pose.get("people", [])
            if people:
                kps = {kp["name"]: kp for kp in people[0].get("body_keypoints_18", [])}
                pts = []
                for name in ("Nose", "LEye", "REye", "LEar", "REar"):
                    kp = kps.get(name)
                    if kp and kp.get("visible"):
                        pts.append((float(kp["x"]) * (w / pw), float(kp["y"]) * (h / ph)))
                if len(pts) >= 2:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    span = max(max(xs) - min(xs), (max(ys) - min(ys)) * 1.4, w * 0.06)
                    cx = sum(xs) / len(xs)
                    cy = sum(ys) / len(ys)
                    half = span * 0.85
                    x1 = max(0, int(round(cx - half)))
                    y1 = max(0, int(round(cy - half * 1.1)))
                    x2 = min(w, int(round(cx + half)))
                    y2 = min(h, int(round(cy + half * 1.05)))
                    if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                        return (x1, y1, x2, y2)
        except Exception:
            pass

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda r: int(r[2]) * int(r[3]))
        return (int(x), int(y), int(x + fw), int(y + fh))
    return None


def _evaluate_face_need(
    enhanced_bgr,
    person_path: Optional[Path],
    dwpose_json_path: Optional[Path],
    force: bool,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Decide conservatively whether GFPGAN should run.
    Returns (should_run, diagnostics_dict).
    Never triggers on faces that are already sharp and faithful to the input person image.
    """
    import cv2
    import numpy as np

    h, w = enhanced_bgr.shape[:2]
    box = _detect_face_box(enhanced_bgr, dwpose_json_path)
    if box is None:
        return (
            bool(force),
            {
                "face_detected": False,
                "face_box": None,
                "reason": "Forced via --force" if force else "No clear face ROI detected; skipping GFPGAN to avoid spurious edits.",
            },
        )

    x1, y1, x2, y2 = box
    crop = enhanced_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Normalize crop size to 160px on longer edge so Laplacian variance threshold is scale-invariant
    ch, cw = gray.shape[:2]
    norm_s = 160.0 / float(max(ch, cw))
    gray_norm = cv2.resize(
        gray,
        (max(16, int(round(cw * norm_s))), max(16, int(round(ch * norm_s)))),
        interpolation=cv2.INTER_AREA if norm_s < 1.0 else cv2.INTER_CUBIC,
    )
    face_lap = round(float(cv2.Laplacian(gray_norm, cv2.CV_64F).var()), 3)

    orig_lap: Optional[float] = None
    face_diff_l1: Optional[float] = None
    if person_path and person_path.exists():
        orig_bgr = cv2.imread(str(person_path), cv2.IMREAD_COLOR)
        if orig_bgr is not None:
            orig_resized = cv2.resize(orig_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
            orig_crop = orig_resized[y1:y2, x1:x2]
            orig_gray = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2GRAY)
            orig_gray_norm = cv2.resize(orig_gray, (gray_norm.shape[1], gray_norm.shape[0]), interpolation=cv2.INTER_AREA)
            orig_lap = round(float(cv2.Laplacian(orig_gray_norm, cv2.CV_64F).var()), 3)
            face_diff_l1 = round(float(np.mean(np.abs(crop.astype(np.float32) - orig_crop.astype(np.float32)))), 3)

    should_run = bool(force)
    reason = "Forced via --force." if force else ""
    if not force:
        if face_lap < 55.0:
            should_run = True
            reason = f"Face region sharpness is low (laplacian_var={face_lap} < 55.0); applying conservative GFPGAN restoration."
        elif orig_lap is not None and face_diff_l1 is not None and face_diff_l1 > 12.0 and face_lap < (orig_lap * 0.85):
            should_run = True
            reason = (
                f"Face region degraded vs original (diff_l1={face_diff_l1}, "
                f"laplacian {face_lap} < 85% of {orig_lap}); applying conservative GFPGAN restoration."
            )
        else:
            should_run = False
            reason = (
                f"Face region is already clear and accurate (laplacian_var={face_lap}, "
                f"orig_diff_l1={face_diff_l1}); skipping GFPGAN to preserve natural identity."
            )

    return should_run, {
        "face_detected": True,
        "face_box": [int(x1), int(y1), int(x2), int(y2)],
        "face_size": f"{x2 - x1}x{y2 - y1}",
        "face_laplacian_var": face_lap,
        "orig_face_laplacian_var": orig_lap,
        "face_diff_l1": face_diff_l1,
        "reason": reason,
    }


def _run_gfpgan_restore(weights_path: Path, facexlib_dir: Path, bgr_img, use_gpu: bool):
    import cv2
    import numpy as np
    import torch
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
    from torchvision.transforms.functional import normalize
    from basicsr.utils import img2tensor, tensor2img

    device = torch.device("cuda:0" if use_gpu and torch.cuda.is_available() else "cpu")
    facexlib_dir.mkdir(parents=True, exist_ok=True)

    net = GFPGANv1Clean(
        out_size=512,
        num_style_feat=512,
        channel_multiplier=2,
        decoder_load_path=None,
        fix_decoder=False,
        num_mlp=8,
        input_is_latent=True,
        different_w=True,
        narrow=1,
        sft_half=True,
    )
    loadnet = torch.load(str(weights_path), map_location="cpu")
    keyname = "params_ema" if "params_ema" in loadnet else "params"
    net.load_state_dict(loadnet[keyname], strict=True)
    del loadnet
    net.eval()
    net = net.to(device)

    face_helper = FaceRestoreHelper(
        upscale_factor=1,
        face_size=512,
        crop_ratio=(1, 1),
        det_model="retinaface_resnet50",
        save_ext="png",
        use_parse=True,
        device=device,
        model_rootpath=str(facexlib_dir),
    )

    try:
        face_helper.clean_all()
        face_helper.read_image(bgr_img)
        face_helper.get_face_landmarks_5(only_center_face=True, eye_dist_threshold=5)
        face_helper.align_warp_face()

        num_faces = len(face_helper.cropped_faces)
        if num_faces == 0:
            return None, 0

        for cropped_face in face_helper.cropped_faces:
            cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            cropped_face_t = cropped_face_t.unsqueeze(0).to(device)
            with torch.no_grad():
                output = net(cropped_face_t, return_rgb=False, randomize_noise=False)[0]
                restored_face = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(-1, 1)).astype("uint8")
            # Blend 65% restored + 35% input aligned face to prevent plastic look or identity drift
            blended_face = cv2.addWeighted(restored_face, 0.65, cropped_face.astype("uint8"), 0.35, 0)
            face_helper.add_restored_face(blended_face)

        face_helper.get_inverse_affine(None)
        restored_img = face_helper.paste_faces_to_input_image(upsample_img=None)
        return restored_img, int(num_faces)
    finally:
        face_helper.clean_all()
        del face_helper, net
        clear_gpu_memory()


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run conditional GFPGAN face restoration locally.")
    parser.add_argument("--input", type=Path, default=None, help="Input image (default: output-dir/06_realesrgan_enhanced.png)")
    parser.add_argument("--person", type=Path, default=None, help="Original uploaded person image for identity/sharpness comparison")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--force", action="store_true", help="Force GFPGAN execution even when face is sharp")
    parser.add_argument("--show", action="store_true", help="Open output image preview window")
    args = parser.parse_args()

    logger = setup_logging("run_gfpgan")

    repo_dir = REPOS_DIR / "gfpgan"
    weights_path = MODELS_DIR / "gfpgan" / "GFPGANv1.4.pth"
    facexlib_dir = MODELS_DIR / "gfpgan" / "facexlib"

    in_path = args.input or (args.output_dir / "06_realesrgan_enhanced.png")
    if not in_path.exists() and (args.output_dir / "05_final_tryon.png").exists():
        in_path = args.output_dir / "05_final_tryon.png"
    out_path = args.output_dir / "07_gfpgan_face_restored.png"
    dwpose_json_path = args.output_dir / "03_dwpose_keypoints.json"

    t_start = time.perf_counter()
    device_used = "skipped"
    peak_gpu_mb = None

    try:
        logger.info("[GFPGAN][STEP 1] Checking GFPGAN repository...")
        check_or_clone_repo(repo_dir, f"{GFPGAN_REPO_URL}.git", logger)

        logger.info("[GFPGAN][STEP 3-4] Checking Python dependencies...")
        check_and_ensure_dependencies(
            {
                "torch": "torch",
                "torchvision": "torchvision",
                "basicsr": "basicsr",
                "facexlib": "facexlib",
                "gfpgan": "gfpgan",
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
            raise RuntimeError(f"GFPGAN input image not found: {in_path}")

        logger.info("[GFPGAN][STEP 2 & 5] Checking pretrained weights at %s ...", weights_path)
        download_file_verified(GFPGAN_V14_URL, weights_path, min_bytes=250_000_000, logger=logger)

        bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read input image: {in_path}")

        should_run, face_diag = _evaluate_face_need(
            enhanced_bgr=bgr,
            person_path=args.person,
            dwpose_json_path=dwpose_json_path,
            force=args.force,
        )
        logger.info("[GFPGAN] Face quality gate: should_run=%s | %s", should_run, face_diag.get("reason"))

        if not should_run:
            out_path.unlink(missing_ok=True)
            duration_s = round(time.perf_counter() - t_start, 3)
            save_stage_metrics(
                "gfpgan",
                {
                    "model_name": "GFPGAN (v1.4 Conditional)",
                    "repository": GFPGAN_REPO_URL,
                    "pretrained_weights": str(weights_path),
                    "device": "skipped",
                    "execution_time_s": duration_s,
                    "peak_gpu_memory_mb": None,
                    "output_files": [],
                    "status": "SKIPPED",
                    "error_details": None,
                    "summary": {
                        "applied": False,
                        **face_diag,
                    },
                },
            )
            logger.info("[GFPGAN][SKIPPED] %s (Time=%.3fs)", face_diag.get("reason"), duration_s)
            return 0

        args.output_dir.mkdir(parents=True, exist_ok=True)
        clear_gpu_memory()
        reset_gpu_stats()
        logger.info("[GFPGAN][STEP 6] Memory before load: %s", get_gpu_memory_snapshot())

        use_gpu = torch.cuda.is_available()
        device_used = "cuda:0 (fp32 face crop, 0.65 blend)" if use_gpu else "cpu"

        try:
            try:
                restored_bgr, faces_restored = _run_gfpgan_restore(
                    weights_path=weights_path,
                    facexlib_dir=facexlib_dir,
                    bgr_img=bgr,
                    use_gpu=use_gpu,
                )
            except Exception as exc:
                if use_gpu and is_cuda_oom(exc):
                    logger.warning("[GFPGAN] CUDA OOM (%s); falling back to CPU.", exc)
                    clear_gpu_memory()
                    device_used = "cpu (oom_fallback)"
                    restored_bgr, faces_restored = _run_gfpgan_restore(
                        weights_path=weights_path,
                        facexlib_dir=facexlib_dir,
                        bgr_img=bgr,
                        use_gpu=False,
                    )
                else:
                    raise

            after_mem = get_gpu_memory_snapshot()
            if after_mem["cuda_available"] and device_used.startswith("cuda"):
                peak_gpu_mb = after_mem["peak_reserved_mb"]
            logger.info("[GFPGAN][STEP 10] Memory after inference: %s", after_mem)
        finally:
            clear_gpu_memory()
            logger.info("[GFPGAN][STEP 11] Memory after unload: %s", get_gpu_memory_snapshot())

        if restored_bgr is None or faces_restored == 0:
            out_path.unlink(missing_ok=True)
            duration_s = round(time.perf_counter() - t_start, 3)
            save_stage_metrics(
                "gfpgan",
                {
                    "model_name": "GFPGAN (v1.4 Conditional)",
                    "repository": GFPGAN_REPO_URL,
                    "pretrained_weights": str(weights_path),
                    "device": device_used,
                    "execution_time_s": duration_s,
                    "peak_gpu_memory_mb": peak_gpu_mb,
                    "output_files": [],
                    "status": "SKIPPED",
                    "error_details": None,
                    "summary": {
                        "applied": False,
                        **face_diag,
                        "reason": "RetinaFace found 0 aligned faces above eye_dist_threshold; skipped safely.",
                    },
                },
            )
            logger.info("[GFPGAN][SKIPPED] RetinaFace found 0 aligned faces; skipped safely.")
            return 0

        cv2.imwrite(str(out_path), restored_bgr)
        duration_s = round(time.perf_counter() - t_start, 3)
        maybe_display_image(out_path, logger, show=args.show)

        logger.info(
            "[GFPGAN][SUCCESS] Restored %d face(s) | Device=%s | Time=%.3fs | Peak VRAM=%s MB",
            faces_restored,
            device_used,
            duration_s,
            peak_gpu_mb,
        )
        save_stage_metrics(
            "gfpgan",
            {
                "model_name": "GFPGAN (v1.4 Conditional)",
                "repository": GFPGAN_REPO_URL,
                "pretrained_weights": str(weights_path),
                "device": device_used,
                "execution_time_s": duration_s,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "output_files": [str(out_path)],
                "status": "SUCCESS",
                "error_details": None,
                "summary": {
                    "applied": True,
                    "faces_restored": faces_restored,
                    **face_diag,
                },
            },
        )
        return 0
    except Exception as exc:
        duration_s = round(time.perf_counter() - t_start, 3)
        logger.exception("[GFPGAN][FAILED] %s", exc)
        save_stage_metrics(
            "gfpgan",
            {
                "model_name": "GFPGAN (v1.4 Conditional)",
                "repository": GFPGAN_REPO_URL,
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
