"""Lightweight CPU-only prefetch worker for overlapping next-job prep with active GPU inference.

Runs strictly on CPU (<50 MB RAM, zero CUDA allocation) so it never competes with the
active GPU model on 4 GB VRAM systems.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from app.config import OUTPUTS_DIR
from app.services.image_processing import validate_and_load_rgb

logger = logging.getLogger("tryon.prefetch")

_lock = threading.Lock()
_state: Dict[str, Any] = {
    "status": "idle",  # idle | running | ready | failed
    "jobId": None,
    "duration_s": None,
    "error": None,
    "artifacts": None,
}
_prefetched_jobs: Dict[str, Dict[str, Any]] = {}


def get_prefetch_status() -> Dict[str, Any]:
    with _lock:
        return {
            **_state,
            "prefetchedJobIds": list(_prefetched_jobs.keys()),
        }


def is_job_prefetched(job_id: str) -> bool:
    with _lock:
        return job_id in _prefetched_jobs


def _estimate_border_color(img: Image.Image) -> list[int]:
    arr = np.array(img.convert("RGB"))
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    return [int(x) for x in np.median(border, axis=0).astype(int)]


def _do_cpu_prefetch(job_id: str, person_path: Path, clothing_path: Path) -> None:
    t0 = time.perf_counter()
    with _lock:
        _state.update({"status": "running", "jobId": job_id, "duration_s": None, "error": None, "artifacts": None})

    try:
        prefetch_dir = OUTPUTS_DIR / job_id / "_prefetch"
        prefetch_dir.mkdir(parents=True, exist_ok=True)

        # CPU-only validation, RGB normalization, and border/aspect precomputation
        person_img, pw, ph = validate_and_load_rgb(person_path)
        cloth_img, cw, ch = validate_and_load_rgb(clothing_path)

        person_rgb_path = prefetch_dir / "person_rgb.png"
        cloth_rgb_path = prefetch_dir / "cloth_rgb.png"
        person_img.save(str(person_rgb_path), format="PNG", compress_level=1)
        cloth_img.save(str(cloth_rgb_path), format="PNG", compress_level=1)

        meta = {
            "jobId": job_id,
            "person": {
                "path": str(person_rgb_path),
                "width": pw,
                "height": ph,
                "border_rgb": _estimate_border_color(person_img),
            },
            "cloth": {
                "path": str(cloth_rgb_path),
                "width": cw,
                "height": ch,
                "border_rgb": _estimate_border_color(cloth_img),
            },
            "device": "cpu",
            "duration_s": round(time.perf_counter() - t0, 3),
        }

        meta_path = prefetch_dir / "prefetch_ready.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        with _lock:
            _prefetched_jobs[job_id] = meta
            _state.update(
                {
                    "status": "ready",
                    "jobId": job_id,
                    "duration_s": meta["duration_s"],
                    "error": None,
                    "artifacts": str(meta_path),
                }
            )
        logger.info("[Prefetch][CPU] Ready for %s in %.3fs (person=%dx%d, cloth=%dx%d)", job_id, meta["duration_s"], pw, ph, cw, ch)
    except Exception as exc:
        logger.warning("[Prefetch][CPU] Failed for %s: %s", job_id, exc)
        with _lock:
            _state.update(
                {
                    "status": "failed",
                    "jobId": job_id,
                    "duration_s": round(time.perf_counter() - t0, 3),
                    "error": str(exc),
                    "artifacts": None,
                }
            )


def trigger_cpu_prefetch(job_id: str, person_path: Path, clothing_path: Path) -> Dict[str, Any]:
    """Start non-blocking CPU prefetch for the next queued job if idle."""
    with _lock:
        if job_id in _prefetched_jobs:
            return {"accepted": False, "reason": "already_prefetched", "jobId": job_id}
        if _state["status"] == "running":
            return {"accepted": False, "reason": "prefetch_busy", "activeJobId": _state["jobId"]}

    thread = threading.Thread(
        target=_do_cpu_prefetch,
        args=(job_id, person_path, clothing_path),
        daemon=True,
        name=f"cpu-prefetch-{job_id}",
    )
    thread.start()
    return {"accepted": True, "jobId": job_id, "device": "cpu"}
