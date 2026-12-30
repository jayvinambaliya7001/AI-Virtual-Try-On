import gc
import logging
import threading
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger("tryon.model_manager")

# Global execution lock: guarantees no two GPU models ever run concurrently.
_gpu_execution_lock = threading.Lock()

# Centralized thread-safe model readiness & load-latency registry (prevents duplicate loading).
_registry_lock = threading.Lock()
_model_registry: dict = {}


def register_model_status(
    model_name: str,
    status: str,
    device: Optional[str] = None,
    load_time_ms: Optional[float] = None,
    error: Optional[str] = None,
) -> None:
    with _registry_lock:
        entry = _model_registry.get(model_name, {})
        entry.update(
            {
                "name": model_name,
                "status": status,
                "device": device if device is not None else entry.get("device"),
                "loadTimeMs": load_time_ms if load_time_ms is not None else entry.get("loadTimeMs"),
                "error": error,
            }
        )
        _model_registry[model_name] = entry


def get_model_registry_snapshot() -> dict:
    with _registry_lock:
        return {k: dict(v) for k, v in _model_registry.items()}


def clear_gpu_memory() -> None:
    """Force garbage collection and release cached CUDA memory."""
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


@dataclass
class DeviceInfo:
    cuda_available: bool
    device_name: str
    total_vram_mb: float
    free_vram_mb: float


def get_device_info() -> DeviceInfo:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        return DeviceInfo(
            cuda_available=True,
            device_name=props.name,
            total_vram_mb=round(total_bytes / (1024 * 1024), 2),
            free_vram_mb=round(free_bytes / (1024 * 1024), 2),
        )
    return DeviceInfo(
        cuda_available=False,
        device_name="CPU",
        total_vram_mb=0.0,
        free_vram_mb=0.0,
    )


def get_preferred_device(allow_gpu: bool = True) -> str:
    if allow_gpu and torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def log_memory_state(stage: str, phase: str) -> None:
    info = get_device_info()
    if info.cuda_available:
        allocated = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
        reserved = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2)
        logger.info(
            "[%s][%s] GPU=%s | Free=%.1f MB / %.1f MB | Allocated=%.1f MB | Reserved=%.1f MB",
            stage,
            phase,
            info.device_name,
            info.free_vram_mb,
            info.total_vram_mb,
            allocated,
            reserved,
        )
    else:
        logger.info("[%s][%s] Running on CPU (CUDA unavailable)", stage, phase)


def acquire_model_lock() -> threading.Lock:
    return _gpu_execution_lock


def is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and "cuda" in msg


def format_oom_error(model_name: str, exc: BaseException, fallback_note: Optional[str] = None) -> str:
    info = get_device_info()
    base = (
        f"CUDA Out of Memory while running {model_name} on {info.device_name} "
        f"(Total VRAM: {info.total_vram_mb} MB, Free: {info.free_vram_mb} MB): {exc}"
    )
    if fallback_note:
        return f"{base}. {fallback_note}"
    return base
