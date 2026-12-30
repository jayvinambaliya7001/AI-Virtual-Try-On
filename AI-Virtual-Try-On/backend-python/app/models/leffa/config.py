"""Configuration for official Leffa virtual try-on model."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app.config import MODELS_DIR, OUTPUTS_DIR, PYTHON_BACKEND_DIR

LEFFA_REPO_URL = "https://github.com/franciszzj/Leffa"
LEFFA_HF_REPO_ID = "franciszzj/Leffa"
LEFFA_REPO_DIR = PYTHON_BACKEND_DIR / "repos" / "leffa"
LEFFA_MODELS_DIR = MODELS_DIR / "leffa"
LEFFA_SD15_CONFIG_DIR = LEFFA_MODELS_DIR / "stable-diffusion-inpainting"
LEFFA_OUTPUT_DIR = OUTPUTS_DIR / "leffa"
LEFFA_ENHANCED_DIR = OUTPUTS_DIR / "enhanced"

LEFFA_CHECKPOINTS = {
    "viton_hd": LEFFA_MODELS_DIR / "virtual_tryon.pth",
    "dress_code": LEFFA_MODELS_DIR / "virtual_tryon_dc.pth",
}

CATEGORY_TO_MODEL_TYPE = {
    "upper_body": "viton_hd",
    "lower_body": "dress_code",
    "dresses": "dress_code",
}

SUPPORTED_CATEGORIES = tuple(CATEGORY_TO_MODEL_TYPE.keys())


def normalize_category(category: str) -> str:
    raw = (category or "upper_body").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "auto": "upper_body",
        "upper": "upper_body",
        "top": "upper_body",
        "shirt": "upper_body",
        "tshirt": "upper_body",
        "t_shirt": "upper_body",
        "lower": "lower_body",
        "bottom": "lower_body",
        "pants": "lower_body",
        "skirt": "lower_body",
        "dress": "dresses",
        "full_body": "dresses",
    }
    norm = aliases.get(raw, raw)
    if norm not in CATEGORY_TO_MODEL_TYPE:
        raise ValueError(
            f"Unsupported garment_category '{category}'. Supported: {', '.join(SUPPORTED_CATEGORIES)}."
        )
    return norm


@dataclass(frozen=True)
class LeffaConfig:
    repo_dir: Path = LEFFA_REPO_DIR
    models_dir: Path = LEFFA_MODELS_DIR
    sd15_config_dir: Path = LEFFA_SD15_CONFIG_DIR
    output_dir: Path = LEFFA_OUTPUT_DIR
    enhanced_dir: Path = LEFFA_ENHANCED_DIR
    device: str = os.getenv("LEFFA_DEVICE", "auto")  # auto | cuda | cuda:0 | cpu
    width: int = int(os.getenv("LEFFA_WIDTH", "576"))
    height: int = int(os.getenv("LEFFA_HEIGHT", "768"))
    steps: int = int(os.getenv("LEFFA_STEPS", "30"))
    guidance_scale: float = float(os.getenv("LEFFA_GUIDANCE_SCALE", "2.5"))
    seed: int = int(os.getenv("LEFFA_SEED", "42"))
    ref_acceleration: bool = os.getenv("LEFFA_REF_ACCELERATION", "false").lower() in ("1", "true", "yes")
    repaint: bool = os.getenv("LEFFA_REPAINT", "false").lower() in ("1", "true", "yes")
    max_upload_bytes: int = 15 * 1024 * 1024  # 15 MB


DEFAULT_LEFFA_CONFIG = LeffaConfig()
