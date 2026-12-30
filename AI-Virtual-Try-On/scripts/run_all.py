"""Sequential Local AI Pipeline Runner: YOLOv8 -> DWPose -> SCHP -> DensePose -> Leffa -> Real-ESRGAN -> GFPGAN -> OpenCV."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from _common import (
    DEFAULT_CLOTHES_IMAGE,
    DEFAULT_PERSON_IMAGE,
    EXECUTION_LOG_PATH,
    LOGS_DIR,
    OUTPUTS_DIR,
    REPORT_PATH,
    VENV_PYTHON,
    ensure_venv_python,
    format_report_entry,
    setup_logging,
    validate_image_file,
    validate_json_file,
)


def _write_execution_report(
    stages_results: List[Dict[str, Any]],
    overall_status: str,
    total_duration_s: float,
    person_path: Path,
    cloth_path: Path,
) -> Path:
    lines = [
        "========================================================================",
        "AI VIRTUAL TRY-ON — SEQUENTIAL LOCAL EXECUTION REPORT",
        "========================================================================",
        f"Generated At (UTC) : {datetime.now(timezone.utc).isoformat()}",
        f"Person Input       : {person_path}",
        f"Clothing Input     : {cloth_path}",
        f"Overall Status     : {overall_status}",
        f"Total Duration     : {round(total_duration_s, 3)} s",
        f"Execution Log      : {EXECUTION_LOG_PATH}",
        "",
    ]
    for idx, entry in enumerate(stages_results, start=1):
        lines.append(f"--- STAGE {idx}: {entry.get('model_name', 'Unknown')} ---")
        lines.append(format_report_entry(entry))
        lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_PATH


def main() -> int:
    ensure_venv_python()

    parser = argparse.ArgumentParser(description="Execute all AI models sequentially on local PC (including enhancement).")
    parser.add_argument("--person", type=Path, default=DEFAULT_PERSON_IMAGE, help="Path to person image")
    parser.add_argument("--cloth", type=Path, default=DEFAULT_CLOTHES_IMAGE, help="Path to clothing image")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Output directory")
    parser.add_argument("--category", type=str, default="upper_body", help="Garment category: upper_body | lower_body | dresses")
    parser.add_argument("--leffa-steps", type=int, default=25, help="Leffa denoising steps")
    parser.add_argument("--leffa-width", type=int, default=576, help="Leffa inference width")
    parser.add_argument("--leffa-height", type=int, default=768, help="Leffa inference height")
    parser.add_argument("--show", action="store_true", help="Open image preview window after each stage")
    args = parser.parse_args()

    logger = setup_logging("run_all")
    scripts_dir = Path(__file__).resolve().parent
    py_exe = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))

    if not args.person.exists():
        logger.error("Person input image not found: %s", args.person)
        return 1
    if not args.cloth.exists():
        logger.error("Clothing input image not found: %s", args.cloth)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    show_flag = ["--show"] if args.show else []
    schp_output_path = args.output_dir / "02_schp_segmentation.png"
    pipeline_stages = [
        {
            "key": "yolo",
            "name": "YOLOv8",
            "script": scripts_dir / "run_yolo.py",
            "args": ["--input", str(args.person), "--output-dir", str(args.output_dir), *show_flag],
            "expected_images": [args.output_dir / "01_yolo_detection.jpg"],
            "expected_jsons": [args.output_dir / "01_yolo_detection.json"],
        },
        {
            "key": "dwpose",
            "name": "DWPose",
            "script": scripts_dir / "run_dwpose.py",
            "args": ["--input", str(args.person), "--output-dir", str(args.output_dir), *show_flag],
            "expected_images": [args.output_dir / "03_dwpose_skeleton.jpg"],
            "expected_jsons": [args.output_dir / "03_dwpose_keypoints.json"],
        },
        {
            "key": "schp",
            "name": "SCHP",
            "script": scripts_dir / "run_schp.py",
            "args": ["--input", str(args.person), "--output-dir", str(args.output_dir), *show_flag],
            "expected_images": [schp_output_path],
            "expected_jsons": [],
        },
        {
            "key": "densepose",
            "name": "DensePose",
            "script": scripts_dir / "run_densepose.py",
            "args": ["--input", str(args.person), "--output-dir", str(args.output_dir), *show_flag],
            "expected_images": [args.output_dir / "04_densepose_map.png"],
            "expected_jsons": [],
        },
        {
            "key": "leffa",
            "name": "Leffa",
            "script": scripts_dir / "run_leffa.py",
            "args": [
                "--person",
                str(args.person),
                "--cloth",
                str(args.cloth),
                "--category",
                args.category,
                "--schp-seg",
                str(schp_output_path),
                "--output-dir",
                str(args.output_dir),
                "--steps",
                str(args.leffa_steps),
                "--width",
                str(args.leffa_width),
                "--height",
                str(args.leffa_height),
                *show_flag,
            ],
            "expected_images": [args.output_dir / "05_final_tryon.png"],
            "expected_jsons": [],
        },
        {
            "key": "realesrgan",
            "name": "Real-ESRGAN",
            "script": scripts_dir / "run_realesrgan.py",
            "args": ["--input", str(args.output_dir / "05_final_tryon.png"), "--output-dir", str(args.output_dir), *show_flag],
            "expected_images": [args.output_dir / "06_realesrgan_enhanced.png"],
            "expected_jsons": [],
        },
        {
            "key": "gfpgan",
            "name": "GFPGAN",
            "script": scripts_dir / "run_gfpgan.py",
            "args": [
                "--input",
                str(args.output_dir / "06_realesrgan_enhanced.png"),
                "--person",
                str(args.person),
                "--output-dir",
                str(args.output_dir),
                *show_flag,
            ],
            "expected_images": [args.output_dir / "07_gfpgan_face_restored.png"],
            "expected_jsons": [],
            "allow_skip": True,
        },
        {
            "key": "opencv_enhance",
            "name": "OpenCV-Enhance",
            "script": scripts_dir / "run_opencv_enhance.py",
            "args": [
                "--person",
                str(args.person),
                "--cloth",
                str(args.cloth),
                "--output-dir",
                str(args.output_dir),
                *show_flag,
            ],
            "expected_images": [args.output_dir / "08_final_enhanced.png"],
            "expected_jsons": [args.output_dir / "quality_report.json"],
        },
    ]

    total_stages = len(pipeline_stages)
    logger.info("========================================================")
    logger.info("STARTING SEQUENTIAL %d-MODEL PIPELINE (LOW-VRAM MODE)", total_stages)
    logger.info("Python: %s", py_exe)
    logger.info("Person: %s | Cloth: %s", args.person, args.cloth)
    logger.info("========================================================")

    pipeline_t0 = time.perf_counter()
    collected_results: List[Dict[str, Any]] = []
    overall_status = "SUCCESS"

    for idx, stage in enumerate(pipeline_stages, start=1):
        key = stage["key"]
        metrics_file = LOGS_DIR / f"metrics_{key}.json"
        if metrics_file.exists():
            metrics_file.unlink()

        logger.info(">>> STAGE %d/%d: Starting %s ...", idx, total_stages, stage["name"])
        cmd = [py_exe, "-u", str(stage["script"]), *stage["args"]]
        stage_t0 = time.perf_counter()
        proc = subprocess.run(cmd)
        wall_s = round(time.perf_counter() - stage_t0, 3)

        metrics: Dict[str, Any] = {}
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

        allowed_statuses = ("SUCCESS", "SKIPPED") if stage.get("allow_skip") else ("SUCCESS",)
        if proc.returncode != 0 or metrics.get("status") not in allowed_statuses:
            err_msg = metrics.get("error_details") or f"{stage['name']} exited with code {proc.returncode}"
            logger.error("<<< STAGE %d/%d FAILED (%s): %s", idx, total_stages, stage["name"], err_msg)
            if not metrics:
                metrics = {
                    "model_name": stage["name"],
                    "status": "FAILED",
                    "execution_time_s": wall_s,
                    "error_details": err_msg,
                }
            collected_results.append(metrics)
            overall_status = f"FAILED at Stage {idx} ({stage['name']})"
            report_path = _write_execution_report(
                collected_results,
                overall_status,
                time.perf_counter() - pipeline_t0,
                args.person,
                args.cloth,
            )
            logger.error("Pipeline stopped. Execution report written to %s", report_path)
            return 1

        if metrics.get("status") == "SUCCESS":
            for img_path in stage["expected_images"]:
                validate_image_file(img_path)
            for json_path in stage["expected_jsons"]:
                validate_json_file(json_path)

        collected_results.append(metrics)
        logger.info(
            "<<< STAGE %d/%d %s (%s) | Wall=%.3fs | Peak VRAM=%s MB | Device=%s",
            idx,
            total_stages,
            metrics.get("status"),
            stage["name"],
            wall_s,
            metrics.get("peak_gpu_memory_mb"),
            metrics.get("device"),
        )

    total_s = round(time.perf_counter() - pipeline_t0, 3)
    report_path = _write_execution_report(collected_results, overall_status, total_s, args.person, args.cloth)
    logger.info("========================================================")
    logger.info("ALL %d PIPELINE STAGES COMPLETED in %.3f s", total_stages, total_s)
    logger.info("Execution report saved to: %s", report_path)
    logger.info("========================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
