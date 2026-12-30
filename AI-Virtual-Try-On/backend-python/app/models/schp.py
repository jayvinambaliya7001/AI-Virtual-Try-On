import logging
import sys
import types
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import httpx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

from app.config import MODELS_DIR, PYTHON_BACKEND_DIR
from app.model_manager import (
    acquire_model_lock,
    clear_gpu_memory,
    format_oom_error,
    get_preferred_device,
    is_cuda_oom,
    log_memory_state,
)
from app.services.image_processing import (
    pil_to_bgr,
    validate_and_load_rgb,
    verify_image_output,
)

logger = logging.getLogger("tryon.models.schp")

SCHP_REPO_DIR = PYTHON_BACKEND_DIR / "repos" / "schp"
SCHP_MODELS_DIR = MODELS_DIR / "schp"
SCHP_WEIGHTS_PATH = SCHP_MODELS_DIR / "exp-schp-201908261155-lip.pth"

SCHP_WEIGHT_URLS = [
    "https://huggingface.co/camenduru/OOTDiffusion/resolve/main/checkpoints/humanparsing/exp-schp-201908261155-lip.pth",
    "https://huggingface.co/ApacheOne/ComfyUI-human-parser_models_ATR_LIP_Pascal/resolve/main/exp-schp-201908261155-lip.pth",
]

LIP_LABELS = [
    "Background",
    "Hat",
    "Hair",
    "Glove",
    "Sunglasses",
    "Upper-clothes",
    "Dress",
    "Coat",
    "Socks",
    "Pants",
    "Jumpsuits",
    "Scarf",
    "Skirt",
    "Face",
    "Left-arm",
    "Right-arm",
    "Left-leg",
    "Right-leg",
    "Left-shoe",
    "Right-shoe",
]
LIP_INPUT_SIZE = [473, 473]


class PurePyTorchABN(nn.Module):
    """Pure-PyTorch drop-in replacement for SCHP's InPlaceABNSync/InPlaceABN at inference time."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        activation: str = "leaky_relu",
        slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.affine = affine
        self.eps = eps
        self.momentum = momentum
        self.activation = activation
        self.slope = slope
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            self.training,
            self.momentum,
            self.eps,
        )
        if self.activation == "relu":
            return F.relu(x, inplace=True)
        if self.activation == "leaky_relu":
            return F.leaky_relu(x, negative_slope=self.slope, inplace=True)
        if self.activation == "elu":
            return F.elu(x, inplace=True)
        return x


def _install_schp_modules_shim() -> None:
    """Register pure-PyTorch `modules` shim so AugmentCE2P imports without MSVC/nvcc JIT build."""
    if not SCHP_REPO_DIR.exists():
        raise RuntimeError(
            f"SCHP repository missing at {SCHP_REPO_DIR}. "
            "Clone https://github.com/GoGoDuck912/Self-Correction-Human-Parsing.git first."
        )

    repo_str = str(SCHP_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    if "modules" not in sys.modules:
        mod = types.ModuleType("modules")
        mod.ABN = PurePyTorchABN
        mod.InPlaceABN = PurePyTorchABN
        mod.InPlaceABNSync = PurePyTorchABN
        mod.ACT_RELU = "relu"
        mod.ACT_LEAKY_RELU = "leaky_relu"
        mod.ACT_ELU = "elu"
        mod.ACT_NONE = "none"
        sys.modules["modules"] = mod


def ensure_schp_weights() -> Path:
    SCHP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if SCHP_WEIGHTS_PATH.exists() and SCHP_WEIGHTS_PATH.stat().st_size > 100_000_000:
        return SCHP_WEIGHTS_PATH

    last_err = None
    tmp_path = SCHP_WEIGHTS_PATH.with_suffix(".pth.part")
    for url in SCHP_WEIGHT_URLS:
        try:
            logger.info("Downloading official SCHP LIP checkpoint from %s ...", url)
            with httpx.Client(follow_redirects=True, timeout=180.0) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
            if tmp_path.stat().st_size > 100_000_000:
                tmp_path.replace(SCHP_WEIGHTS_PATH)
                return SCHP_WEIGHTS_PATH
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading SCHP weights from %s: %s", url, exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Could not download SCHP pretrained weights: {last_err}")


def _get_palette(num_cls: int) -> List[int]:
    palette = [0] * (num_cls * 3)
    for j in range(num_cls):
        lab = j
        i = 0
        while lab:
            palette[j * 3 + 0] |= ((lab >> 0) & 1) << (7 - i)
            palette[j * 3 + 1] |= ((lab >> 1) & 1) << (7 - i)
            palette[j * 3 + 2] |= ((lab >> 2) & 1) << (7 - i)
            i += 1
            lab >>= 3
    return palette


def _box2cs(x: float, y: float, w: float, h: float, aspect_ratio: float):
    center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    scale = np.array([w, h], dtype=np.float32)
    return center, scale


def _run_schp_inference(weights_path: Path, bgr_img: np.ndarray, device: str) -> np.ndarray:
    _install_schp_modules_shim()
    import networks
    from utils.transforms import get_affine_transform, transform_logits

    num_classes = len(LIP_LABELS)
    h, w, _ = bgr_img.shape
    aspect_ratio = LIP_INPUT_SIZE[1] * 1.0 / LIP_INPUT_SIZE[0]
    center, scale = _box2cs(0, 0, w - 1, h - 1, aspect_ratio)
    trans = get_affine_transform(center, scale, 0, LIP_INPUT_SIZE)

    warped_bgr = cv2.warpAffine(
        bgr_img,
        trans,
        (int(LIP_INPUT_SIZE[1]), int(LIP_INPUT_SIZE[0])),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229]),
        ]
    )
    input_tensor = transform(warped_bgr).unsqueeze(0)

    model = networks.init_model("resnet101", num_classes=num_classes, pretrained=None)
    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)

    clean_state = OrderedDict()
    for k, v in state_dict.items():
        clean_state[k[7:] if k.startswith("module.") else k] = v

    model.load_state_dict(clean_state, strict=True)
    model.to(device)
    model.eval()

    try:
        with torch.no_grad():
            output = model(input_tensor.to(device))
            upsample = nn.Upsample(size=LIP_INPUT_SIZE, mode="bilinear", align_corners=True)
            upsample_output = upsample(output[0][-1][0].unsqueeze(0))
            upsample_output = upsample_output.squeeze().permute(1, 2, 0).cpu().numpy()

        logits_result = transform_logits(
            upsample_output,
            center,
            scale,
            w,
            h,
            input_size=LIP_INPUT_SIZE,
        )
        parsing_result = np.argmax(logits_result, axis=2).astype(np.uint8)
        return parsing_result
    finally:
        del model
        clear_gpu_memory()


def run_schp(person_image_path: Path, job_output_dir: Path) -> Dict[str, Any]:
    """
    Phase 2: Run SCHP (Self-Correction-Human-Parsing, LIP 20-class) and save:
      - 02_schp_segmentation.png
      - 02_schp_visualization.jpg
    """
    job_output_dir.mkdir(parents=True, exist_ok=True)
    out_seg_path = job_output_dir / "02_schp_segmentation.png"
    out_vis_path = job_output_dir / "02_schp_visualization.jpg"

    pil_img, width, height = validate_and_load_rgb(person_image_path)
    bgr_img = pil_to_bgr(pil_img)
    weights_path = ensure_schp_weights()

    device = get_preferred_device(allow_gpu=True)
    start_t = time.perf_counter()

    with acquire_model_lock():
        log_memory_state("SCHP", "before_load")
        try:
            try:
                parsing_mask = _run_schp_inference(weights_path, bgr_img, device=device)
            except Exception as exc:
                if device != "cpu" and is_cuda_oom(exc):
                    logger.warning("%s — falling back to CPU for SCHP.", format_oom_error("SCHP", exc))
                    clear_gpu_memory()
                    device = "cpu"
                    parsing_mask = _run_schp_inference(weights_path, bgr_img, device="cpu")
                else:
                    raise
        finally:
            clear_gpu_memory()
            log_memory_state("SCHP", "after_unload")

    duration = round(time.perf_counter() - start_t, 3)

    # Save indexed palette PNG (exact SCHP label mask 0..19)
    palette = _get_palette(len(LIP_LABELS))
    seg_img = Image.fromarray(parsing_mask, mode="P")
    seg_img.putpalette(palette)
    seg_img.save(str(out_seg_path))

    # Create human-readable blended visualization
    seg_rgb = np.array(seg_img.convert("RGB"))
    seg_bgr = cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2BGR)
    fg_mask = (parsing_mask > 0)[:, :, None]
    blended = np.where(
        fg_mask,
        cv2.addWeighted(bgr_img, 0.45, seg_bgr, 0.55, 0),
        bgr_img,
    )
    cv2.imwrite(str(out_vis_path), blended, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    verify_image_output(out_seg_path)
    verify_image_output(out_vis_path)

    unique_ids = np.unique(parsing_mask).tolist()
    detected_parts = [LIP_LABELS[i] for i in unique_ids if 0 <= i < len(LIP_LABELS)]

    return {
        "output_segmentation": str(out_seg_path),
        "output_visualization": str(out_vis_path),
        "detected_parts": detected_parts,
        "image_size": {"width": width, "height": height},
        "device": device,
        "duration": duration,
    }
