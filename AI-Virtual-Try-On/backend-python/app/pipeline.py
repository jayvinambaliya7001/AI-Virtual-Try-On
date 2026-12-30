import json
import logging
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import BASE_DIR, LOGS_DIR, OUTPUTS_DIR, PIPELINE_STAGES
from app.model_manager import acquire_model_lock, clear_gpu_memory
from app.services.image_processing import validate_and_load_rgb, verify_image_output, verify_json_output
from app.services.webhook_service import WebhookService

logger = logging.getLogger("tryon.pipeline")
SCRIPTS_DIR = BASE_DIR / "scripts"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class PipelineJobRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def get_active_job(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            for job in self._jobs.values():
                if job.get("status") == "running":
                    return {
                        **job,
                        "stages": {k: dict(v) for k, v in job["stages"].items()},
                    }
            return None

    def init_job(self, job_id: str, person_image: str, clothing_image: str) -> Dict[str, Any]:
        with self._lock:
            job = {
                "jobId": job_id,
                "status": "running",
                "personImage": person_image,
                "clothingImage": clothing_image,
                "startedAt": utc_now_iso(),
                "completedAt": None,
                "currentStage": None,
                "errorMessage": None,
                "stages": {
                    name: {
                        "model": name,
                        "status": "waiting",
                        "startedAt": None,
                        "completedAt": None,
                        "duration": None,
                        "outputPath": None,
                        "errorMessage": None,
                    }
                    for name in PIPELINE_STAGES
                },
            }
            self._jobs[job_id] = job
            return job

    def update_stage(self, job_id: str, stage: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["currentStage"] = stage
            job["stages"][stage].update(fields)

    def finish_job(self, job_id: str, status: str, error_message: Optional[str] = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["status"] = status
            job["completedAt"] = utc_now_iso()
            job["errorMessage"] = error_message

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return {
                **job,
                "stages": {k: dict(v) for k, v in job["stages"].items()},
            }


job_registry = PipelineJobRegistry()


def _run_isolated_stage_script(
    stage_key: str,
    stage_name: str,
    script_name: str,
    script_args: List[str],
    expected_images: List[Path],
    expected_jsons: List[Path],
) -> Dict[str, Any]:
    """Run a single AI model in its own subprocess inside the global GPU lock."""
    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        raise RuntimeError(f"Model script not found: {script_path}")

    metrics_file = LOGS_DIR / f"metrics_{stage_key}.json"
    if metrics_file.exists():
        metrics_file.unlink(missing_ok=True)

    cmd = [sys.executable, "-X", "faulthandler", "-u", str(script_path), *script_args]
    logger.info("[%s] Launching isolated process: %s", stage_name, " ".join(cmd))

    with acquire_model_lock():
        proc = subprocess.run(cmd, cwd=str(BASE_DIR))
        clear_gpu_memory()

    metrics: Dict[str, Any] = {}
    if metrics_file.exists():
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    if proc.returncode != 0 or metrics.get("status") not in ("SUCCESS", "SKIPPED"):
        err = metrics.get("error_details") or f"{stage_name} process exited with code {proc.returncode}"
        raise RuntimeError(err)

    if metrics.get("status") == "SUCCESS":
        for img_path in expected_images:
            verify_image_output(img_path)
        for json_path in expected_jsons:
            verify_json_output(json_path)

    return metrics


def execute_pipeline(
    job_id: str,
    person_image_path: Path,
    clothing_image_path: Path,
    webhook_service: Optional[WebhookService] = None,
    notify_webhook: bool = True,
    garment_category: str = "upper_body",
) -> Dict[str, Any]:
    """Execute all 9 AI stages strictly sequentially (1 process at a time): YOLOv8 -> DWPose -> SCHP -> DensePose -> Leffa -> Real-ESRGAN -> GFPGAN -> OpenCV-Enhance -> Studio-Background."""
    webhook = webhook_service or WebhookService()
    job_output_dir = OUTPUTS_DIR / job_id
    job_output_dir.mkdir(parents=True, exist_ok=True)

    job_log_path = LOGS_DIR / f"{job_id}.log"
    file_handler = logging.FileHandler(job_log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(file_handler)

    job_registry.init_job(job_id, str(person_image_path), str(clothing_image_path))

    try:
        validate_and_load_rgb(person_image_path)
        validate_and_load_rgb(clothing_image_path)

        # Resolve 'auto' garment category safely on the backend so Leffa never receives 'auto'
        if not garment_category or garment_category.strip().lower() == "auto":
            try:
                from app.services.garment_detector import detect_garment_category

                det = detect_garment_category(clothing_image_path, original_filename=clothing_image_path.name)
                garment_category = det.get("category") or "upper_body"
                logger.info("[Pipeline] Auto-resolved garment_category='%s' for %s", garment_category, job_id)
            except Exception as det_exc:
                logger.warning("[Pipeline] Auto garment detection failed (%s); defaulting to upper_body.", det_exc)
                garment_category = "upper_body"

        schp_output_path = job_output_dir / "02_schp_segmentation.png"

        stage_specs = [
            (
                "YOLOv8",
                "yolo",
                "run_yolo.py",
                ["--input", str(person_image_path), "--output-dir", str(job_output_dir)],
                [job_output_dir / "01_yolo_detection.jpg"],
                [job_output_dir / "01_yolo_detection.json"],
                "01_yolo_detection.jpg",
            ),
            (
                "DWPose",
                "dwpose",
                "run_dwpose.py",
                ["--input", str(person_image_path), "--output-dir", str(job_output_dir)],
                [job_output_dir / "03_dwpose_skeleton.jpg"],
                [job_output_dir / "03_dwpose_keypoints.json"],
                "03_dwpose_skeleton.jpg",
            ),
            (
                "SCHP",
                "schp",
                "run_schp.py",
                ["--input", str(person_image_path), "--output-dir", str(job_output_dir)],
                [schp_output_path],
                [],
                "02_schp_segmentation.png",
            ),
            (
                "DensePose",
                "densepose",
                "run_densepose.py",
                ["--input", str(person_image_path), "--output-dir", str(job_output_dir)],
                [job_output_dir / "04_densepose_map.png"],
                [],
                "04_densepose_map.png",
            ),
            (
                "Leffa",
                "leffa",
                "run_leffa.py",
                [
                    "--person",
                    str(person_image_path),
                    "--cloth",
                    str(clothing_image_path),
                    "--category",
                    garment_category,
                    "--schp-seg",
                    str(schp_output_path),
                    "--output-dir",
                    str(job_output_dir),
                    "--steps",
                    "25",
                    "--guidance-scale",
                    "2.5",
                ],
                [job_output_dir / "05_final_tryon.png"],
                [],
                "05_final_tryon.png",
            ),
            (
                "Real-ESRGAN",
                "realesrgan",
                "run_realesrgan.py",
                [
                    "--input",
                    str(job_output_dir / "05_final_tryon.png"),
                    "--output-dir",
                    str(job_output_dir),
                ],
                [job_output_dir / "06_realesrgan_enhanced.png"],
                [],
                "06_realesrgan_enhanced.png",
            ),
            (
                "GFPGAN",
                "gfpgan",
                "run_gfpgan.py",
                [
                    "--input",
                    str(job_output_dir / "06_realesrgan_enhanced.png"),
                    "--person",
                    str(person_image_path),
                    "--output-dir",
                    str(job_output_dir),
                ],
                [job_output_dir / "07_gfpgan_face_restored.png"],
                [],
                "07_gfpgan_face_restored.png",
            ),
            (
                "OpenCV-Enhance",
                "opencv_enhance",
                "run_opencv_enhance.py",
                [
                    "--person",
                    str(person_image_path),
                    "--cloth",
                    str(clothing_image_path),
                    "--output-dir",
                    str(job_output_dir),
                ],
                [job_output_dir / "08_final_enhanced.png"],
                [job_output_dir / "quality_report.json"],
                "08_final_enhanced.png",
            ),
            (
                "Studio-Background",
                "studio_background",
                "run_studio_background.py",
                [
                    "--input",
                    str(job_output_dir / "08_final_enhanced.png"),
                    "--output-dir",
                    str(job_output_dir),
                ],
                [job_output_dir / "09_studio_final.png", job_output_dir / "studio_final.png"],
                [],
                "09_studio_final.png",
            ),
        ]

        for idx, (stage_name, stage_key, script_name, script_args, exp_imgs, exp_jsons, expected_output_name) in enumerate(stage_specs):
            started_at = utc_now_iso()
            t0 = time.perf_counter()
            job_registry.update_stage(
                job_id,
                stage_name,
                status="running",
                startedAt=started_at,
                errorMessage=None,
            )
            if notify_webhook:
                webhook.send_stage_update(
                    job_id=job_id,
                    model=stage_name,
                    status="running",
                    started_at=started_at,
                )

            try:
                stage_metrics = _run_isolated_stage_script(
                    stage_key=stage_key,
                    stage_name=stage_name,
                    script_name=script_name,
                    script_args=script_args,
                    expected_images=exp_imgs,
                    expected_jsons=exp_jsons,
                )
                duration = round(time.perf_counter() - t0, 3)
                completed_at = utc_now_iso()
                stage_status = "skipped" if stage_metrics.get("status") == "SKIPPED" else "completed"
                out_file = job_output_dir / expected_output_name
                rel_output = to_relative_path(out_file) if (stage_status == "completed" and out_file.exists()) else None
                skip_note = None
                if stage_status == "skipped":
                    skip_note = (stage_metrics.get("summary") or {}).get("reason") or "Skipped conditionally."

                job_registry.update_stage(
                    job_id,
                    stage_name,
                    status=stage_status,
                    completedAt=completed_at,
                    duration=duration,
                    outputPath=rel_output,
                    errorMessage=skip_note,
                )
                if notify_webhook:
                    webhook.send_stage_update(
                        job_id=job_id,
                        model=stage_name,
                        status=stage_status,
                        output_path=rel_output,
                        started_at=started_at,
                        completed_at=completed_at,
                        duration=duration,
                        error_message=skip_note,
                    )
            except Exception as exc:
                duration = round(time.perf_counter() - t0, 3)
                completed_at = utc_now_iso()
                err_msg = str(exc)
                logger.exception("Stage %s failed for job %s: %s", stage_name, job_id, err_msg)

                job_registry.update_stage(
                    job_id,
                    stage_name,
                    status="failed",
                    completedAt=completed_at,
                    duration=duration,
                    errorMessage=err_msg,
                )
                if notify_webhook:
                    webhook.send_stage_update(
                        job_id=job_id,
                        model=stage_name,
                        status="failed",
                        started_at=started_at,
                        completed_at=completed_at,
                        duration=duration,
                        error_message=err_msg,
                    )

                for rem_name, *_ in stage_specs[idx + 1 :]:
                    job_registry.update_stage(job_id, rem_name, status="skipped")
                    if notify_webhook:
                        webhook.send_stage_update(job_id=job_id, model=rem_name, status="skipped")

                job_registry.finish_job(job_id, "failed", err_msg)
                if notify_webhook:
                    webhook.send_job_failed(job_id, stage_name, err_msg, completed_at)
                clear_gpu_memory()
                return job_registry.get_job(job_id) or {}

        final_rel = to_relative_path(job_output_dir / "09_studio_final.png")

        completed_at = utc_now_iso()
        job_registry.finish_job(job_id, "completed")
        if notify_webhook:
            webhook.send_job_completed(job_id, final_rel, completed_at)
        return job_registry.get_job(job_id) or {}

    except Exception as exc:
        err_msg = str(exc)
        completed_at = utc_now_iso()
        logger.exception("Pipeline failed before stage loop for job %s: %s", job_id, err_msg)
        job_registry.finish_job(job_id, "failed", err_msg)
        if notify_webhook:
            webhook.send_job_failed(job_id, "PipelineInit", err_msg, completed_at)
        clear_gpu_memory()
        return job_registry.get_job(job_id) or {}
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()
