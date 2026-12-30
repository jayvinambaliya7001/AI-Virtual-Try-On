"""Shared utilities for sequential local AI model execution and low-VRAM management."""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent  # D:/123/AI-Virtual-Try-On
BACKEND_PY_DIR = ROOT_DIR / "backend-python"
VENV_PYTHON = BACKEND_PY_DIR / "venv" / "Scripts" / "python.exe"
MODELS_DIR = ROOT_DIR / "models"
REPOS_DIR = BACKEND_PY_DIR / "repos"
SAMPLE_DATA_DIR = ROOT_DIR / "sample_data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
LOGS_DIR = ROOT_DIR / "logs"
EXECUTION_LOG_PATH = LOGS_DIR / "execution_log.txt"
REPORT_PATH = ROOT_DIR / "execution_report.txt"

DEFAULT_PERSON_IMAGE = SAMPLE_DATA_DIR / "sample_person.jpg"
DEFAULT_CLOTHES_IMAGE = SAMPLE_DATA_DIR / "sample_clothes.jpg"


def ensure_venv_python() -> None:
    """Re-exec the current script under backend-python's Python 3.11 CUDA venv if needed."""
    if os.environ.get("TRYON_VENV_REEXEC") == "1":
        return
    if VENV_PYTHON.exists():
        try:
            cur = Path(sys.executable).resolve()
            tgt = VENV_PYTHON.resolve()
        except Exception:
            cur = Path(sys.executable)
            tgt = VENV_PYTHON
        if cur != tgt:
            env = os.environ.copy()
            env["TRYON_VENV_REEXEC"] = "1"
            proc = subprocess.run([str(tgt), *sys.argv], env=env)
            sys.exit(proc.returncode)


def ensure_project_dirs() -> None:
    for d in (MODELS_DIR, REPOS_DIR, SAMPLE_DATA_DIR, OUTPUTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    yolo_cfg = MODELS_DIR / "yolo" / "_config"
    yolo_cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg))
    mpl_cfg = LOGS_DIR / "_mplconfig"
    mpl_cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cfg))


def setup_logging(name: str) -> logging.Logger:
    ensure_project_dirs()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(EXECUTION_LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.propagate = False

    tryon_logger = logging.getLogger("tryon")
    tryon_logger.setLevel(logging.INFO)
    tryon_logger.handlers.clear()
    tryon_logger.addHandler(sh)
    tryon_logger.addHandler(fh)
    tryon_logger.propagate = False
    return logger


def ensure_backend_sys_path() -> None:
    bp = str(BACKEND_PY_DIR)
    if bp not in sys.path:
        sys.path.insert(0, bp)


def check_and_ensure_dependencies(
    import_to_pip: Dict[str, str],
    logger: logging.Logger,
    auto_install: bool = True,
) -> Dict[str, str]:
    """Verify Python packages are importable; install only missing ones."""
    status: Dict[str, str] = {}
    missing: List[str] = []
    for mod_name, pip_spec in import_to_pip.items():
        if importlib.util.find_spec(mod_name) is not None:
            status[mod_name] = "installed"
        else:
            missing.append(pip_spec)
            status[mod_name] = "missing"

    if missing:
        if not auto_install:
            raise RuntimeError(f"Missing required dependencies: {', '.join(missing)}")
        logger.info("Installing missing dependencies: %s", ", ".join(missing))
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        for mod_name in import_to_pip:
            if importlib.util.find_spec(mod_name) is None:
                raise RuntimeError(f"Dependency '{mod_name}' still not importable after installation.")
            status[mod_name] = "installed"
    return status


def check_or_clone_repo(repo_dir: Path, repo_url: str, logger: logging.Logger) -> Path:
    """Verify repository exists locally; clone only if missing."""
    if repo_dir.exists() and any(repo_dir.iterdir()):
        logger.info("Repository verified locally: %s", repo_dir)
        return repo_dir
    logger.info("Cloning repository %s -> %s ...", repo_url, repo_dir)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])
    return repo_dir


def reset_gpu_stats() -> None:
    import torch

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass


def get_gpu_memory_snapshot() -> Dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "device_name": "CPU",
            "total_vram_mb": 0.0,
            "free_vram_mb": 0.0,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
        }
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    mb = 1024.0 * 1024.0
    return {
        "cuda_available": True,
        "device_name": props.name,
        "total_vram_mb": round(total_b / mb, 2),
        "free_vram_mb": round(free_b / mb, 2),
        "allocated_mb": round(torch.cuda.memory_allocated(0) / mb, 2),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / mb, 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(0) / mb, 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(0) / mb, 2),
    }


def clear_gpu_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def is_cuda_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cudnn" in msg)


def validate_image_file(path: Path) -> Tuple[int, int, str]:
    from PIL import Image

    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Output image missing or empty: {path}")
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        w, h = img.size
        mode = img.mode
    if w < 16 or h < 16:
        raise RuntimeError(f"Output image too small ({w}x{h}): {path}")
    return w, h, mode


def validate_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Output JSON missing or empty: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_stage_metrics(stage_key: str, metrics: Dict[str, Any]) -> Path:
    ensure_project_dirs()
    metrics_path = LOGS_DIR / f"metrics_{stage_key}.json"
    metrics["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics_path


def maybe_display_image(image_path: Path, logger: logging.Logger, show: bool = False) -> None:
    w, h, mode = validate_image_file(image_path)
    size_kb = round(image_path.stat().st_size / 1024.0, 2)
    logger.info("Output image verified: %s (%dx%d, mode=%s, %.2f KB)", image_path, w, h, mode, size_kb)
    if show:
        try:
            from PIL import Image

            Image.open(image_path).show(title=image_path.name)
        except Exception as exc:
            logger.warning("GUI image display skipped (%s)", exc)


def format_report_entry(m: Dict[str, Any]) -> str:
    outputs = m.get("output_files") or ([m["output_path"]] if m.get("output_path") else [])
    peak_mem = m.get("peak_gpu_memory_mb")
    peak_str = f"{peak_mem} MB" if peak_mem is not None else "N/A (CPU or external runtime)"
    lines = [
        f"Model Name       : {m.get('model_name', 'Unknown')}",
        f"Repository       : {m.get('repository', 'N/A')}",
        f"Pretrained Weights: {m.get('pretrained_weights', 'N/A')}",
        f"Execution Device : {m.get('device', 'N/A')}",
        f"Execution Time   : {m.get('execution_time_s', 'N/A')} s",
        f"Peak GPU Memory  : {peak_str}",
        f"Output File Path : {', '.join(outputs) if outputs else 'N/A'}",
        f"Status           : {m.get('status', 'UNKNOWN')}",
        f"Error Details    : {m.get('error_details') or 'None'}",
    ]
    return "\n".join(lines)


def ensure_torchvision_functional_tensor_shim() -> None:
    """Provide in-memory alias for basicsr/realesrgan/gfpgan on torchvision >= 0.17."""
    import torchvision.transforms.functional as F_tv

    if "torchvision.transforms.functional_tensor" not in sys.modules:
        sys.modules["torchvision.transforms.functional_tensor"] = F_tv


def download_file_verified(
    url: str,
    dest_path: Path,
    min_bytes: int,
    logger: logging.Logger,
) -> Path:
    """Download a binary checkpoint to dest_path atomically if missing or incomplete."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        return dest_path

    import httpx

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    logger.info("Downloading weights from %s -> %s ...", url, dest_path)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if tmp_path.stat().st_size < min_bytes:
            raise RuntimeError(f"Downloaded file too small ({tmp_path.stat().st_size} bytes): {url}")
        tmp_path.replace(dest_path)
        return dest_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def measure_image_quality(image_path: Path) -> Dict[str, Any]:
    """Measure resolution, file size, Laplacian sharpness variance, and optional BRISQUE."""
    import cv2
    import numpy as np

    if not image_path.exists():
        raise RuntimeError(f"Cannot measure quality; file missing: {image_path}")

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode image for metrics: {image_path}")

    h, w = bgr.shape[:2]
    size_bytes = int(image_path.stat().st_size)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)

    brisque_val: Optional[float] = None
    brisque_note: Optional[str] = None
    try:
        import piq
        import torch

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Keep BRISQUE computation bounded in RAM on very large upscaled frames
        max_dim = max(h, w)
        if max_dim > 1536:
            scale = 1536.0 / float(max_dim)
            rgb = cv2.resize(
                rgb,
                (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            score = piq.brisque(tensor, data_range=1.0, reduction="none")
        val = float(score.item())
        if np.isfinite(val):
            brisque_val = round(val, 3)
        else:
            brisque_note = "BRISQUE returned non-finite value"
    except Exception as exc:
        brisque_note = f"BRISQUE unavailable: {exc}"

    return {
        "width": int(w),
        "height": int(h),
        "resolution": f"{w}x{h}",
        "file_size_bytes": size_bytes,
        "file_size_kb": round(size_bytes / 1024.0, 2),
        "laplacian_variance": lap_var,
        "brisque_score": brisque_val,
        "brisque_note": brisque_note,
    }
