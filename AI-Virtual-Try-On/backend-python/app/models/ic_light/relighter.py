"""Official IC-Light (lllyasviel/IC-Light, iclight_sd15_fc.safetensors) Lighting Effects System.

Pipeline (person-colour preserving, studio-backdrop lighting per preset):
  final try-on image (09_studio_final.png / studio output, white infinity studio)
    -> save original studio base image + person-free studio backdrop layer (with floor shadow)
    -> person segmentation (cached BiRefNet matte from the background-replacement stage, or caller mask)
    -> foreground-only IC-Light diffusion (neutral gray canvas outside the matte; background pixels are
       never sent to the generative model)
    -> foreground illumination transfer: IC-Light supplies ONLY a low-frequency luminance gain field;
       hue, saturation, skin tone, garment colours/prints/logos/textures and facial details stay 100%
       from the original foreground (see `_preserve_foreground_details`)
    -> preset-specific studio backdrop lighting (warm golden / cool blue / cinematic dark key / rim
       backlight halo / bright high-key / softbox / natural) applied ONLY to the backdrop layer
    -> edge-refined alpha composite at intensity 0-100% (0% = untouched original studio base)
    -> result written to `studio_final.png` + `09_studio_final.png`

Seven presets: natural (Natural Light), softbox (Softbox Light), bright (Bright Studio),
cinematic (Cinematic Light), warm (Warm Golden Light), cool (Cool Light), rim (Rim Light).

Low-VRAM 4GB optimization: FP16, AttnProcessor2_0, VAE slicing/tiling, cached merged fp16 UNet,
FP32-compute conv workaround, per-call GPU lock, and automatic CUDA OOM CPU fallback.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import MODELS_DIR, OUTPUTS_DIR
from app.model_manager import acquire_model_lock, clear_gpu_memory, is_cuda_oom
from app.services.studio_engine import (
    AUTO_STUDIO_SHADOW_INTENSITY,
    FIXED_STUDIO_BG_HEX,
    LIGHTING_PRESETS as STUDIO_ENGINE_PRESETS,
    add_contact_shadow,
    apply_independent_studio_lighting,
    composite_foreground,
    decontaminate_edges,
    get_or_create_birefnet_assets,
    refine_person_alpha,
)

logger = logging.getLogger("tryon.models.ic_light")

IC_LIGHT_DIR = MODELS_DIR / "ic_light"
IC_LIGHT_MODEL_PATH = IC_LIGHT_DIR / "iclight_sd15_fc.safetensors"
IC_LIGHT_SD15_BASE = "stablediffusionapi/realistic-vision-v51"

_NEG_PROMPT = (
    "lowres, bad anatomy, bad hands, cropped, worst quality, low quality, deformed, "
    "extra limbs, blurry, cartoon, illustration, neon, oversaturated, changed face, changed clothes"
)
_POS_SUFFIX = "best quality, photorealistic, sharp focus, natural skin texture, detailed fabric"
_IC_LIGHT_SEED = 12345

# Exactly the 7 user-specified lighting presets (order matters for the UI/status payload).
# Foreground (`blend_alpha`, `gain_range`): IC-Light only supplies a low-frequency LUMINANCE gain to
# the original person; hue/saturation (skin tone, garment colours) are never changed (`tint` is
# neutral for every preset).
# Backdrop (`bg`): each preset visibly lights the studio backdrop with its own colour/ambience:
#   tint      - base RGB multipliers on the person-free studio backdrop layer
#   gain      - extra overall backdrop brightness multiplier
#   vertical  - (top, bottom) linear brightness ramp
#   glows     - screen-blended radial light pools (key light / fill / backlight)
#   halo      - silhouette backlight glow built from the blurred person matte (Rim Light)
#   vignette  - corner falloff (`strength`, `inner`, `outer`, `tint`)
IC_LIGHT_PRESETS: Dict[str, Dict[str, Any]] = {
    "natural": {
        "label": "Natural Light",
        "prompt": "Natural soft daylight, balanced illumination, realistic skin tones, gentle natural shadows, professional fashion photography.",
        "bg_source": "TOP",
        "cfg": 2.0,
        "steps": 16,
        "lowres_denoise": 0.85,
        "blend_alpha": 0.20,
        "gain_range": (0.88, 1.14),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (0.995, 0.995, 0.99),
            "vertical": (1.0, 0.96),
            "glows": [
                {"cx": -0.12, "cy": 0.20, "sx": 0.95, "sy": 0.80, "color": (1.0, 0.985, 0.95), "strength": 0.15},
            ],
            "vignette": {"strength": 0.07, "inner": 0.70, "outer": 1.35, "tint": (0.975, 0.975, 0.97)},
        },
    },
    "softbox": {
        "label": "Softbox Light",
        "prompt": "Professional front-facing softbox studio illumination, evenly distributed light, smooth highlights, soft shadows, premium fashion catalogue photography.",
        "bg_source": "TOP",
        "cfg": 2.0,
        "steps": 16,
        "lowres_denoise": 0.85,
        "blend_alpha": 0.24,
        "gain_range": (0.86, 1.18),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (0.985, 0.99, 1.0),
            "vertical": (1.0, 0.965),
            "glows": [
                {"cx": 0.0, "cy": 0.30, "sx": 0.80, "sy": 0.68, "color": (0.99, 0.995, 1.0), "strength": 0.44},
            ],
            "vignette": {"strength": 0.11, "inner": 0.62, "outer": 1.32, "tint": (0.955, 0.965, 0.985)},
        },
    },
    "bright": {
        "label": "Bright Studio",
        "prompt": "Bright commercial photography studio, high-key illumination, balanced exposure, clean highlights, minimal harsh shadows.",
        "bg_source": "TOP",
        "cfg": 2.0,
        "steps": 16,
        "lowres_denoise": 0.88,
        "blend_alpha": 0.26,
        "gain_range": (0.90, 1.22),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (0.995, 0.995, 1.0),
            "gain": 1.02,
            "vertical": (1.0, 0.985),
            "glows": [
                {"cx": 0.0, "cy": 0.32, "sx": 1.0, "sy": 0.85, "color": (1.0, 0.997, 0.99), "strength": 0.58},
            ],
            "vignette": {"strength": 0.045, "inner": 0.70, "outer": 1.38},
        },
    },
    "cinematic": {
        "label": "Cinematic Light",
        "prompt": "Professional cinematic fashion lighting, controlled directional illumination, deep but natural shadows, dramatic contrast, detailed garment texture.",
        "bg_source": "LEFT",
        "cfg": 2.2,
        "steps": 18,
        "lowres_denoise": 0.90,
        "blend_alpha": 0.34,
        "gain_range": (0.76, 1.16),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (0.30, 0.35, 0.45),
            "vertical": (1.05, 0.72),
            "glows": [
                {"cx": -0.60, "cy": 0.30, "sx": 0.66, "sy": 0.72, "color": (0.98, 0.74, 0.50), "strength": 0.72},
                {"cx": 0.72, "cy": 0.40, "sx": 0.62, "sy": 0.72, "color": (0.32, 0.48, 0.72), "strength": 0.38},
            ],
            "vignette": {"strength": 0.50, "inner": 0.42, "outer": 1.28, "tint": (0.62, 0.68, 0.82)},
        },
    },
    "warm": {
        "label": "Warm Golden Light",
        "prompt": "Warm golden studio lighting, subtle warm color temperature, natural skin tones, soft warm highlights, premium fashion photography.",
        "bg_source": "LEFT",
        "cfg": 2.0,
        "steps": 16,
        "lowres_denoise": 0.88,
        "blend_alpha": 0.24,
        "gain_range": (0.86, 1.18),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (1.0, 0.90, 0.745),
            "vertical": (1.0, 0.94),
            "glows": [
                {"cx": -0.42, "cy": 0.24, "sx": 0.80, "sy": 0.72, "color": (1.0, 0.84, 0.54), "strength": 0.50},
                {"cx": 0.30, "cy": 0.38, "sx": 0.90, "sy": 0.85, "color": (1.0, 0.76, 0.44), "strength": 0.24},
            ],
            "vignette": {"strength": 0.30, "inner": 0.52, "outer": 1.30, "tint": (0.94, 0.80, 0.58)},
        },
    },
    "cool": {
        "label": "Cool Light",
        "prompt": "Cool white professional studio illumination, neutral cool color temperature, clean white highlights, balanced exposure, realistic skin tones, premium fashion catalogue photography.",
        "bg_source": "RIGHT",
        "cfg": 2.0,
        "steps": 16,
        "lowres_denoise": 0.88,
        "blend_alpha": 0.24,
        "gain_range": (0.86, 1.18),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (0.80, 0.90, 1.0),
            "vertical": (1.0, 0.95),
            "glows": [
                {"cx": 0.42, "cy": 0.24, "sx": 0.82, "sy": 0.74, "color": (0.72, 0.90, 1.0), "strength": 0.46},
                {"cx": -0.30, "cy": 0.38, "sx": 0.90, "sy": 0.85, "color": (0.68, 0.84, 1.0), "strength": 0.22},
            ],
            "vignette": {"strength": 0.30, "inner": 0.52, "outer": 1.30, "tint": (0.74, 0.86, 1.0)},
        },
    },
    "rim": {
        "label": "Rim Light",
        "prompt": "Professional studio rim lighting, subtle edge illumination around the person's silhouette, soft separation lighting, realistic highlights and natural shadows.",
        "bg_source": "RIGHT",
        "cfg": 2.1,
        "steps": 18,
        "lowres_denoise": 0.88,
        "blend_alpha": 0.32,
        "gain_range": (0.76, 1.20),
        "tint": (1.0, 1.0, 1.0),
        "bg": {
            "tint": (0.40, 0.44, 0.52),
            "vertical": (0.98, 0.74),
            "glows": [
                {"cx": 0.18, "cy": 0.28, "sx": 0.55, "sy": 0.62, "color": (0.78, 0.88, 1.0), "strength": 0.42},
            ],
            "halo": {
                "sigmas": [0.035, 0.08, 0.16],
                "weights": [0.5, 0.35, 0.15],
                "color": (1.0, 0.985, 0.955),
                "strength": 1.45,
            },
            "vignette": {"strength": 0.38, "inner": 0.50, "outer": 1.30, "tint": (0.60, 0.66, 0.80)},
        },
    },
}

# Bump whenever the IC-Light cache format / foreground blend algorithm changes (invalidates raw caches).
_RELIGHT_ALGO_VERSION = 3

# Backward-compatible alias for the preset key used by early builds.
_PRESET_ALIASES = {"dramatic": "cinematic"}

_STATE_FILENAME = "relight_state.json"
_RAW_CACHE_META_SUFFIX = "_fg_raw.json"
_BASE_IMAGE_FILENAME = "studio_base_fixed_bg.png"
_IMMUTABLE_BG_FILENAME = "studio_immutable_bg.png"

_status_lock = threading.Lock()
_job_status: Dict[str, Dict[str, Any]] = {}


class _StateLock:
    """Tiny cross-thread lock so concurrent preset clicks do not interleave file writes."""

    lock = threading.Lock()


def normalize_preset_name(preset_name: Optional[str]) -> str:
    key = (preset_name or "natural").strip().lower()
    key = _PRESET_ALIASES.get(key, key)
    if key not in IC_LIGHT_PRESETS:
        raise ValueError(
            f"Unsupported lighting_preset '{preset_name}'. Valid presets: {list(IC_LIGHT_PRESETS.keys())}"
        )
    return key


def _normalize_intensity(intensity: Any) -> float:
    try:
        value = float(intensity)
    except Exception as exc:
        raise ValueError("intensity must be a number between 0 and 100.") from exc
    if not math.isfinite(value):
        raise ValueError("intensity must be a finite number between 0 and 100.")
    return float(np.clip(value, 0.0, 100.0))


def _set_job_status(job_id: str, **fields: Any) -> None:
    with _status_lock:
        cur = _job_status.get(job_id, {"jobId": job_id, "status": "idle"})
        cur.update(fields)
        _job_status[job_id] = cur


def _state_path(job_dir: Path) -> Path:
    return job_dir / "relight" / _STATE_FILENAME


def _read_job_state(job_dir: Path) -> Optional[Dict[str, Any]]:
    path = _state_path(job_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("presetName"):
            return data
    except Exception as exc:
        logger.warning("[IC-Light] Could not parse relight state %s: %s", path, exc)
    return None


def _write_job_state(job_dir: Path, state: Dict[str, Any]) -> None:
    path = _state_path(job_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _url_for(job_id: str, *parts: str) -> str:
    return "/outputs/" + "/".join((job_id, *parts))


def get_ic_light_status(job_id: Optional[str] = None) -> Dict[str, Any]:
    weights_ok = IC_LIGHT_MODEL_PATH.exists() and IC_LIGHT_MODEL_PATH.stat().st_size > 100_000_000
    base: Dict[str, Any] = {
        "model": "IC-Light (iclight_sd15_fc.safetensors)",
        "repo": "https://github.com/lllyasviel/IC-Light",
        "weightsPath": str(IC_LIGHT_MODEL_PATH),
        "weightsReady": weights_ok,
        "baseModel": IC_LIGHT_SD15_BASE,
        "engine": "ic_light_sd15_fc",
        "fixedBackgroundHex": FIXED_STUDIO_BG_HEX,
        "presets": list(IC_LIGHT_PRESETS.keys()),
        "presetLabels": {k: v["label"] for k, v in IC_LIGHT_PRESETS.items()},
        "intensityRange": [0, 100],
        "backgroundProtection": "original_studio_backdrop_base_preserved_lighting_restyled_per_preset",
        "backgroundLighting": "preset_specific_studio_backdrop_lighting",
        "personColorProtection": "hue_saturation_garment_colors_preserved_luminance_only_relight",
    }
    if job_id:
        with _status_lock:
            base["job"] = dict(_job_status.get(job_id, {"jobId": job_id, "status": "idle"}))
        job_dir = OUTPUTS_DIR / job_id
        if job_dir.exists():
            base["hasStudioBase"] = (job_dir / _BASE_IMAGE_FILENAME).exists()
            base["baseImageUrl"] = (
                _url_for(job_id, _BASE_IMAGE_FILENAME) if (job_dir / _BASE_IMAGE_FILENAME).exists() else None
            )
            base["applied"] = _read_job_state(job_dir)
        else:
            base["hasStudioBase"] = False
            base["baseImageUrl"] = None
            base["applied"] = None
    return base


def _ensure_ic_light_weights() -> Path:
    IC_LIGHT_DIR.mkdir(parents=True, exist_ok=True)
    if IC_LIGHT_MODEL_PATH.exists() and IC_LIGHT_MODEL_PATH.stat().st_size > 100_000_000:
        return IC_LIGHT_MODEL_PATH
    from huggingface_hub import hf_hub_download

    logger.info("[IC-Light] Downloading iclight_sd15_fc.safetensors...")
    downloaded = hf_hub_download(
        repo_id="lllyasviel/ic-light",
        filename="iclight_sd15_fc.safetensors",
        local_dir=str(IC_LIGHT_DIR),
    )
    return Path(downloaded)


def _compute_inf_size(w: int, h: int, max_side: int = 640) -> Tuple[int, int]:
    """Compute aspect-preserving dimensions divisible by 64 for low-VRAM 4GB inference."""
    scale = min(max_side / float(max(w, h)), 1.0)
    nw = max(256, int(round((w * scale) / 64.0)) * 64)
    nh = max(256, int(round((h * scale) / 64.0)) * 64)
    return nw, nh


def _make_initial_bg(bg_source: str, width: int, height: int) -> np.ndarray:
    """Official IC-Light directional gradient latent hint (never the real background)."""
    if bg_source == "LEFT":
        grad = np.linspace(255, 0, width, dtype=np.float32)
        img = np.tile(grad, (height, 1))
    elif bg_source == "RIGHT":
        grad = np.linspace(0, 255, width, dtype=np.float32)
        img = np.tile(grad, (height, 1))
    elif bg_source == "TOP":
        grad = np.linspace(255, 0, height, dtype=np.float32)[:, None]
        img = np.tile(grad, (1, width))
    else:
        img = np.full((height, width), 220.0, dtype=np.float32)
    return np.stack((img,) * 3, axis=-1).clip(0, 255).astype(np.uint8)


def _numpy2pytorch(imgs: list[np.ndarray]) -> torch.Tensor:
    h = torch.from_numpy(np.stack(imgs, axis=0)).float() / 127.0 - 1.0
    return h.movedim(-1, 1)


def _pytorch2numpy(imgs: torch.Tensor) -> np.ndarray:
    y = imgs[0].movedim(0, -1).float() * 127.5 + 127.5
    arr = y.detach().cpu().numpy()
    arr = np.nan_to_num(arr, nan=127.0, posinf=255.0, neginf=0.0)
    return np.clip(arr, 0, 255).astype(np.uint8)


_MERGED_UNET_DIRNAME = "merged_unet_fp16"
_MERGED_CACHE_VERSION = 2
_MERGED_WEIGHTS_FILENAME = "diffusion_pytorch_model.safetensors"
_MERGED_META_FILENAME = "ic_light_cache_meta.json"


def _merged_unet_dir() -> Path:
    return IC_LIGHT_DIR / _MERGED_UNET_DIRNAME


def _expected_merged_meta(model_path: Path) -> Dict[str, Any]:
    st = model_path.stat()
    return {
        "version": _MERGED_CACHE_VERSION,
        "baseModel": IC_LIGHT_SD15_BASE,
        "offsetFile": model_path.name,
        "offsetSize": int(st.st_size),
        "offsetMtimeNs": int(st.st_mtime_ns),
        "dtype": "float16",
        "convInChannels": 8,
    }


def _try_load_merged_unet(model_path: Path):
    """Load the cached official offset-merged UNet (8-channel conv_in) with low RAM.

    Merging base + iclight_sd15_fc on CPU takes ~10-30s and peaks ~3.4 GB RAM (plus GPU load).
    After the first merge we save the fp16 merged diffusers folder, so later preset requests only
    read 1.6 GB and skip the merge entirely.
    """
    from diffusers import UNet2DConditionModel

    cache_dir = _merged_unet_dir()
    weights_path = cache_dir / _MERGED_WEIGHTS_FILENAME
    meta_path = cache_dir / _MERGED_META_FILENAME
    if not (cache_dir.is_dir() and weights_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta != _expected_merged_meta(model_path):
            logger.info("[IC-Light] Merged weight cache is stale; rebuilding.")
            return None
        t0 = time.perf_counter()
        unet = UNet2DConditionModel.from_pretrained(
            str(cache_dir),
            torch_dtype=torch.float16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        if unet.conv_in.in_channels != 8:
            raise RuntimeError(f"Cached UNet conv_in has {unet.conv_in.in_channels} channels, expected 8.")
        logger.info("[IC-Light] Loaded cached merged UNet in %.1fs", time.perf_counter() - t0)
        return unet
    except Exception as exc:
        logger.warning("[IC-Light] Merged UNet cache unusable (%s); rebuilding from base + offset.", exc)
        return None


def _save_merged_unet_cache(unet, model_path: Path) -> None:
    """Persist the merged fp16 UNet (conv_in=8) for fast subsequent pipeline builds."""
    import safetensors.torch as sf

    cache_dir = _merged_unet_dir()
    tmp_dir = IC_LIGHT_DIR / "_merged_unet_tmp"
    meta = _expected_merged_meta(model_path)
    try:
        t0 = time.perf_counter()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        state = unet.state_dict()
        sf.save_file(state, str(tmp_dir / _MERGED_WEIGHTS_FILENAME), metadata={"format": "pt"})
        del state
        cfg = dict(unet.config)
        # The saved model already contains the expanded 8-channel conv_in; its config must match
        # so `from_pretrained` rebuilds the correct layer shapes.
        cfg["in_channels"] = 8
        (tmp_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (tmp_dir / _MERGED_META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        shutil.rmtree(cache_dir, ignore_errors=True)
        tmp_dir.replace(cache_dir)
        logger.info("[IC-Light] Saved merged UNet cache in %.1fs", time.perf_counter() - t0)
    except Exception as exc:
        logger.warning("[IC-Light] Could not save merged UNet cache: %s", exc)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _make_fp16_convs_numerically_stable(unet) -> int:
    """Run Conv2d in FP32 for a FP16 UNet (works around cuDNN FP16 NaN on Turing/cuDNN 9).

    On the GTX 1650 (Turing, no bfloat16, cuDNN 9.1), cuDNN's FP16 convolution kernels produce
    all-NaN output in UNet layers such as `down_blocks.0.resnets.0.conv1` (verified with a forward
    hook: finite input + finite weights -> 21% NaN outputs), even with deterministic/benchmark
    modes, channels_last and TF32 disabled. Running the conv arithmetic in FP32 is stable and, in
    our measurement on an idle GPU, also faster than disabling cuDNN for the whole forward
    (2.98s vs 5.66s per 640x512 CFG-batch forward). All other ops (norms, attention, linear,
    activations) and all stored weights stay FP16.
    """
    import torch.nn.functional as F

    if getattr(unet, "_fp16_fp32_conv_patched", False):
        return 0
    patched = 0
    for module in unet.modules():
        if not isinstance(module, torch.nn.Conv2d):
            continue
        if module.padding_mode != "zeros":
            continue
        original_forward = module.forward

        def make_forward(mod, orig_fwd):
            def forward(x, *args, **kwargs):
                if x.dtype == torch.float16:
                    out = F.conv2d(
                        x.float(),
                        mod.weight.float(),
                        mod.bias.float() if mod.bias is not None else None,
                        mod.stride,
                        mod.padding,
                        mod.dilation,
                        mod.groups,
                    )
                    return out.to(torch.float16)
                return orig_fwd(x, *args, **kwargs)

            return forward

        module.forward = make_forward(module, original_forward)
        patched += 1
    unet._fp16_fp32_conv_patched = True
    return patched


def _build_ic_light_pipeline(device: torch.device, dtype: torch.dtype):
    """Build official IC-Light SD1.5 pipeline using exact weight offset merging."""
    from safetensors import safe_open
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        StableDiffusionImg2ImgPipeline,
        UNet2DConditionModel,
    )
    from diffusers.models.attention_processor import AttnProcessor2_0
    from transformers import CLIPTextModel, CLIPTokenizer

    model_path = _ensure_ic_light_weights()
    logger.info(
        "[IC-Light] Loading SD1.5 base (%s) + %s on %s (%s)",
        IC_LIGHT_SD15_BASE,
        model_path.name,
        device,
        dtype,
    )

    tokenizer = CLIPTokenizer.from_pretrained(IC_LIGHT_SD15_BASE, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(IC_LIGHT_SD15_BASE, subfolder="text_encoder", torch_dtype=dtype)
    # The SD1.5 VAE overflows in FP16 on some inputs (official IC-Light keeps the VAE in bfloat16
    # for the same reason). Turing GPUs (GTX 1650) have no native bfloat16, so the VAE runs in
    # float32 — numerically stable and only ~330 MB on the GPU. UNet/text-encoder stay in FP16.
    vae = AutoencoderKL.from_pretrained(IC_LIGHT_SD15_BASE, subfolder="vae", torch_dtype=torch.float32)

    unet = _try_load_merged_unet(model_path) if dtype == torch.float16 else None
    if unet is None:
        unet = UNet2DConditionModel.from_pretrained(IC_LIGHT_SD15_BASE, subfolder="unet", torch_dtype=dtype)

        # Official IC-Light 4 -> 8 channel conv_in expansion
        with torch.no_grad():
            new_conv_in = torch.nn.Conv2d(
                8,
                unet.conv_in.out_channels,
                unet.conv_in.kernel_size,
                unet.conv_in.stride,
                unet.conv_in.padding,
                dtype=unet.conv_in.weight.dtype,
                device=unet.conv_in.weight.device,
            )
            new_conv_in.weight.zero_()
            new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
            new_conv_in.bias = unet.conv_in.bias
            unet.conv_in = new_conv_in

        # Official offset merge (`sd_origin[k] + sd_offset[k]`), streamed tensor-by-tensor to keep
        # peak CPU RAM low. In-place addition modifies the module parameters directly.
        t_merge = time.perf_counter()
        state = unet.state_dict()
        with torch.no_grad(), safe_open(str(model_path), framework="pt", device="cpu") as f:
            file_keys = set(f.keys())
            missing = [k for k in state if k not in file_keys]
            if missing:
                raise RuntimeError(f"IC-Light weights missing tensors, e.g. {missing[:3]}")
            for key, tensor in state.items():
                offset = f.get_tensor(key)
                tensor.add_(offset.to(device=tensor.device, dtype=tensor.dtype))
                del offset
        del state
        logger.info("[IC-Light] Merged official offset weights in %.1fs", time.perf_counter() - t_merge)
        if dtype == torch.float16:
            _save_merged_unet_cache(unet, model_path)

    unet_original_forward = unet.forward

    def hooked_unet_forward(sample, timestep, encoder_hidden_states, **kwargs):
        c_concat = kwargs["cross_attention_kwargs"]["concat_conds"].to(sample)
        c_concat = torch.cat([c_concat] * (sample.shape[0] // c_concat.shape[0]), dim=0)
        new_sample = torch.cat([sample, c_concat], dim=1)
        kwargs["cross_attention_kwargs"] = {}
        return unet_original_forward(new_sample, timestep, encoder_hidden_states, **kwargs)

    unet.forward = hooked_unet_forward
    if dtype == torch.float16:
        patched_convs = _make_fp16_convs_numerically_stable(unet)
        if patched_convs:
            logger.info("[IC-Light] Enabled FP32-compute conv workaround on %d UNet conv layers", patched_convs)

    unet.set_attn_processor(AttnProcessor2_0())
    vae.set_attn_processor(AttnProcessor2_0())
    vae.enable_slicing()
    vae.enable_tiling()

    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        algorithm_type="sde-dpmsolver++",
        use_karras_sigmas=True,
        steps_offset=1,
    )

    pipe = StableDiffusionImg2ImgPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        requires_safety_checker=False,
        feature_extractor=None,
        image_encoder=None,
    )
    pipe.enable_attention_slicing()
    if device.type == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cpu")

    return pipe, tokenizer, text_encoder, vae


@torch.inference_mode()
def _encode_prompt(txt: str, tokenizer, text_encoder, device: torch.device) -> torch.Tensor:
    max_len = tokenizer.model_max_length
    toks = tokenizer(txt, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return text_encoder(toks.input_ids.to(device)).last_hidden_state


def _run_ic_light_diffusion(
    fg_gray_rgb: np.ndarray,
    preset_cfg: Dict[str, Any],
    seed: int = _IC_LIGHT_SEED,
) -> Tuple[np.ndarray, str]:
    """Run official IC-Light diffusion on a single foreground-only image with 4GB VRAM safety."""
    h, w = fg_gray_rgb.shape[:2]
    inf_w, inf_h = _compute_inf_size(w, h, max_side=640)
    fg_resized = np.array(Image.fromarray(fg_gray_rgb).resize((inf_w, inf_h), Image.Resampling.LANCZOS))
    bg_hint = _make_initial_bg(preset_cfg["bg_source"], inf_w, inf_h)

    full_prompt = f"{preset_cfg['prompt']}, {_POS_SUFFIX}"
    use_cuda = torch.cuda.is_available()

    def _exec_on(dev: torch.device, dt: torch.dtype) -> np.ndarray:
        # cuDNN's fp16 conv kernels overflow to NaN on this GPU (see
        # `_make_fp16_convs_numerically_stable`); only convolutions are moved to FP32 arithmetic,
        # the rest of the FP16 UNet keeps using cuDNN/cuBLAS normally.
        t_phase = time.perf_counter()
        pipe, tokenizer, text_encoder, vae = _build_ic_light_pipeline(dev, dt)
        logger.info("[IC-Light] pipeline built in %.1fs (%s, %s)", time.perf_counter() - t_phase, dev, dt)
        try:
            with torch.inference_mode():
                conds = _encode_prompt(full_prompt, tokenizer, text_encoder, dev)
                unconds = _encode_prompt(_NEG_PROMPT, tokenizer, text_encoder, dev)

                vae_dtype = vae.dtype
                fg_t = _numpy2pytorch([fg_resized]).to(device=dev, dtype=vae_dtype)
                concat_conds = vae.encode(fg_t).latent_dist.mode() * vae.config.scaling_factor

                bg_t = _numpy2pytorch([bg_hint]).to(device=dev, dtype=vae_dtype)
                bg_latent = vae.encode(bg_t).latent_dist.mode() * vae.config.scaling_factor
                t_enc = time.perf_counter()
                logger.info("[IC-Light] prompts + VAE conditioning encoded in %.1fs", t_enc - t_phase)

                gen = torch.Generator(device=dev.type).manual_seed(int(seed))
                out_latents = pipe(
                    image=bg_latent,
                    strength=float(preset_cfg["lowres_denoise"]),
                    prompt_embeds=conds.to(device=dev, dtype=dt),
                    negative_prompt_embeds=unconds.to(device=dev, dtype=dt),
                    width=inf_w,
                    height=inf_h,
                    num_inference_steps=int(preset_cfg["steps"]),
                    guidance_scale=float(preset_cfg["cfg"]),
                    generator=gen,
                    output_type="latent",
                    cross_attention_kwargs={"concat_conds": concat_conds},
                ).images
                t_denoise = time.perf_counter()
                logger.info(
                    "[IC-Light] denoising finished in %.1fs (%d steps, %dx%d latent canvas, finite=%s)",
                    t_denoise - t_enc,
                    int(preset_cfg["steps"]),
                    inf_w,
                    inf_h,
                    bool(torch.isfinite(out_latents).all().item()),
                )

                decoded = vae.decode(out_latents.to(device=dev, dtype=vae.dtype) / vae.config.scaling_factor).sample
                relit_small = _pytorch2numpy(decoded)
                logger.info("[IC-Light] VAE decode finished in %.1fs", time.perf_counter() - t_denoise)
            return np.array(Image.fromarray(relit_small).resize((w, h), Image.Resampling.LANCZOS))
        finally:
            del pipe, tokenizer, text_encoder, vae
            gc.collect()
            clear_gpu_memory()

    with acquire_model_lock():
        if use_cuda:
            try:
                return _exec_on(torch.device("cuda"), torch.float16), "cuda"
            except Exception as exc:
                if is_cuda_oom(exc):
                    logger.warning("[IC-Light] CUDA OOM (%s); falling back to CPU float32.", exc)
                    clear_gpu_memory()
                else:
                    raise
        return _exec_on(torch.device("cpu"), torch.float32), "cpu"


def _make_ic_light_input(fg_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Build the IC-Light foreground conditioning canvas.

    The real background NEVER enters diffusion: outside the person matte the canvas is a flat
    neutral gray (127). Only decontaminated foreground colors inside `alpha` are visible.
    """
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)[..., None]
    canvas = 127.0 + (fg_rgb.astype(np.float32) - 127.0) * a
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _preserve_foreground_details(
    orig_fg: np.ndarray,
    relit_fg: np.ndarray,
    alpha: np.ndarray,
    blend_alpha: float = 0.24,
    gain_range: Tuple[float, float] = (0.75, 1.35),
) -> Tuple[np.ndarray, float]:
    """Transfer IC-Light's low-frequency illumination while keeping original colours and details.

    Frequency separation with a pure-luminance illumination hand-off:
      * IC-Light's raw relit foreground supplies ONLY a smooth low-frequency brightness gain field
        (`gain = lum(blur(relit)) / lum(blur(orig))`), alpha-normalised so the neutral-gray canvas
        outside the matte never bleeds into the silhouette edge.
      * Hue, saturation, garment colours, skin tone, logos, prints, fabric texture, facial features
        and hair strands stay 100% from the original foreground. Multiplying all three channels by
        the same scalar gain changes exposure/brightness WITHOUT recolouring clothes or skin.
      * `blend_alpha` (0..1) controls how much of IC-Light's illumination gain is applied (in log
        space); `gain_range` clamps extreme model gains. No colour tint is ever applied to the
        person — colour-temperature looks live on the studio backdrop only.

    Returns (blended_fg_rgb, mean_luminance_diff_inside_mask).
    """
    b = float(np.clip(blend_alpha, 0.0, 0.9))
    if b <= 0.0:
        return orig_fg.copy(), 0.0
    orig_f = orig_fg.astype(np.float32)
    relit_f = relit_fg.astype(np.float32)
    h, w = orig_f.shape[:2]
    sigma = max(2.0, min(h, w) * 0.0035)

    # Alpha-normalized Gaussian blur: low-frequency lighting is estimated ONLY from foreground
    # pixels, so the neutral gray / generated background outside the person never bleeds into the
    # silhouette edge (prevents edge halos or gray fringes).
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    a3 = a[..., None]
    den = np.maximum(
        cv2.GaussianBlur(a, (0, 0), sigmaX=sigma, sigmaY=sigma), 1e-4
    )[..., None]

    def _masked_low(img: np.ndarray) -> np.ndarray:
        num = cv2.GaussianBlur(img * a3, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return num / den

    low_orig = _masked_low(orig_f)
    low_relit = _masked_low(relit_f)

    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lum_orig = np.clip(low_orig @ luma, 0.0, 255.0)
    lum_relit = np.clip(low_relit @ luma, 0.0, 255.0)
    # Small epsilon prevents extreme ratio noise in near-black regions.
    raw_gain = (lum_relit + 8.0) / (lum_orig + 8.0)
    g_lo, g_hi = sorted((float(gain_range[0]), float(gain_range[1])))
    raw_gain = np.clip(raw_gain, max(0.25, g_lo), min(2.5, g_hi))
    # Interpolate illumination strength in log space: multiplicative light is physically natural
    # and keeps channel ratios (hue/saturation) exactly intact.
    gain_eff = np.exp(b * np.log(raw_gain))

    low_new = low_orig * gain_eff[..., None]
    high_orig = orig_f - low_orig
    blended = np.clip(low_new + high_orig, 0.0, 255.0)

    fg_mask = alpha > 0.5
    mean_diff = (
        float(np.abs(blended[fg_mask] - orig_f[fg_mask]).mean()) if np.any(fg_mask) else 0.0
    )
    return np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8), round(mean_diff, 2)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _apply_preset_background_lighting(
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
    preset_key: str,
    intensity_pct: float = 100.0,
) -> Tuple[np.ndarray, float, int]:
    """Light the person-free studio backdrop with the selected preset's colour/ambience.

    Only the background layer is transformed (tint, gain, vertical ramp, screen-blended key/fill
    glows, silhouette backlight halo for Rim Light, corner vignette). The person's own pixels are
    composited later from the original-colour foreground, so this never recolours the person.
    `intensity_pct` blends smoothly from the untouched original backdrop (0%) to the full look
    (100%), so 0% reproduces the original white studio image exactly.

    Returns (styled_bg_rgb, mean_bg_pixel_diff, max_bg_pixel_diff) where diffs are measured on
    pure background pixels (alpha < 0.01) against `bg_rgb`.
    """
    strength = float(np.clip(float(intensity_pct) / 100.0, 0.0, 1.0))
    if strength <= 0.0001:
        return bg_rgb.copy(), 0.0, 0

    cfg = IC_LIGHT_PRESETS[preset_key]
    bcfg = cfg.get("bg") or {}
    h, w = bg_rgb.shape[:2]
    base = bg_rgb.astype(np.float32) / 255.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx + 0.5) / max(1.0, float(w)) * 2.0 - 1.0  # -1 (left) .. +1 (right)
    ny = (yy + 0.5) / max(1.0, float(h))              # 0 (top) .. 1 (bottom)

    out = base.copy()

    # 1) Base colour tint + brightness gain + top/bottom ramp (multiplicative: keeps backdrop
    #    texture and the floor contact shadow proportional).
    tint = np.asarray(bcfg.get("tint", (1.0, 1.0, 1.0)), dtype=np.float32).reshape(3)
    out *= tint[None, None, :]
    out *= float(bcfg.get("gain", 1.0))
    if "vertical" in bcfg:
        top, bottom = bcfg["vertical"]
        out *= (float(top) + (float(bottom) - float(top)) * ny)[..., None]

    # 2) Screen-blended radial light pools (key light / fill / backlight).
    for glow in bcfg.get("glows", []):
        cx = float(glow.get("cx", 0.0))
        cy = float(glow.get("cy", 0.3))
        sx = max(0.05, float(glow.get("sx", 0.8)))
        sy = max(0.05, float(glow.get("sy", 0.8)))
        g = np.exp(-0.5 * (((nx - cx) / sx) ** 2 + ((ny - cy) / sy) ** 2))
        col = np.asarray(glow.get("color", (1.0, 1.0, 1.0)), dtype=np.float32).reshape(3)
        add = np.clip(g[..., None] * col[None, None, :] * float(glow.get("strength", 0.2)), 0.0, 1.0)
        out = 1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * (1.0 - add)

    # 3) Corner vignette (brightness falloff + optional colour shift toward `tint`).
    vig = bcfg.get("vignette")
    if vig:
        r = np.sqrt((nx * float(vig.get("sx", 1.0))) ** 2 + ((ny - 0.45) * float(vig.get("sy", 1.0))) ** 2)
        inner = float(vig.get("inner", 0.55))
        outer = max(inner + 1e-3, float(vig.get("outer", 1.3)))
        t = _smoothstep((r - inner) / (outer - inner))
        out *= (1.0 - float(vig.get("strength", 0.0)) * t)[..., None]
        if "tint" in vig:
            vt = np.asarray(vig["tint"], dtype=np.float32).reshape(3)
            out *= (1.0 - t[..., None] * (1.0 - vt[None, None, :]))

    # 4) Silhouette backlight halo (Rim Light): blurred person matte adds a soft glow to the
    #    backdrop right around the person, never painting the person itself.
    halo_cfg = bcfg.get("halo")
    if halo_cfg:
        a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
        min_side = float(min(h, w))
        sigmas = halo_cfg.get("sigmas", [0.04, 0.09])
        weights = halo_cfg.get("weights", [0.6, 0.4])
        halo = np.zeros((h, w), dtype=np.float32)
        for frac, wt in zip(sigmas, weights):
            s = max(1.0, float(frac) * min_side)
            halo += float(wt) * cv2.GaussianBlur(a, (0, 0), sigmaX=s, sigmaY=s)
        halo = np.clip(halo, 0.0, 1.0)
        col = np.asarray(halo_cfg.get("color", (1.0, 1.0, 1.0)), dtype=np.float32).reshape(3)
        add = np.clip(
            halo[..., None] * col[None, None, :] * float(halo_cfg.get("strength", 0.0)), 0.0, 1.0
        )
        out = 1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * (1.0 - add)

    out = np.clip(out, 0.0, 1.0)
    if strength < 1.0:
        out = base * (1.0 - strength) + out * strength
    out_u8 = np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    pure_bg = alpha < 0.01
    if np.any(pure_bg):
        diff = np.abs(out_u8[pure_bg].astype(np.int16) - bg_rgb[pure_bg].astype(np.int16))
        return out_u8, round(float(diff.mean()), 2), int(diff.max())
    return out_u8, 0.0, 0


def _resolve_base_person_image(job_dir: Path) -> Tuple[Path, Optional[Path]]:
    for cand in (
        job_dir / "08_final_enhanced_orig_bg.png",
        job_dir / "05_final_tryon.png",
        job_dir / "08_final_enhanced.png",
    ):
        if cand.exists():
            schp = job_dir / "02_schp_segmentation.png"
            return cand, (schp if schp.exists() else None)
    raise FileNotFoundError(f"No base VTON image found in {job_dir}")


def composite_with_styled_background(
    base_img: np.ndarray,
    fg_base: np.ndarray,
    relit_fg: np.ndarray,
    alpha: np.ndarray,
    preset_key: str,
    intensity_pct: float = 100.0,
    background_layer: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Composite the colour-preserved foreground over the preset-lit studio backdrop.

    - `fg_base`: original-colour person foreground; `relit_fg`: IC-Light luminance-only relit
      foreground. `strength = intensity_pct / 100` blends between them (0% = original person).
    - `background_layer`: person-free backdrop layer (studio backdrop + floor shadow). When omitted
      (multipart upload mode) `base_img` itself is the backdrop source.
    - The backdrop is restyled per preset by `_apply_preset_background_lighting` (colour/ambience/
      key light/backlight halo/vignette) — the background visibly changes, the person does not
      change colour (gain is applied equally to R, G and B; details/hue come from `fg_base`).
    - `alpha >= 0.99` pixels are exactly the blended foreground, `alpha < 0.01` pixels are exactly
      the styled backdrop, only the thin anti-aliased matte band is alpha-blended (no halos).

    Returns (comp_rgb, stats).
    """
    strength = float(np.clip(float(intensity_pct) / 100.0, 0.0, 1.0))
    bg_src = background_layer if background_layer is not None else base_img
    if strength <= 0.0001:
        styled_bg = np.ascontiguousarray(bg_src).copy()
        bg_mean_diff, bg_max_diff = 0.0, 0
    else:
        styled_bg, bg_mean_diff, bg_max_diff = _apply_preset_background_lighting(
            bg_src, alpha, preset_key, intensity_pct
        )

    fg_b = fg_base.astype(np.float32)
    fg_r = relit_fg.astype(np.float32)
    fg_blended = fg_r * strength + fg_b * (1.0 - strength)
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    a3 = a[..., None]
    comp_f = fg_blended * a3 + styled_bg.astype(np.float32) * (1.0 - a3)
    comp = np.clip(comp_f + 0.5, 0.0, 255.0).astype(np.uint8)

    # Keep modern backdrops crisp: solid foreground = blended foreground, pure background = styled
    # backdrop; only the anti-aliased matte band uses the alpha blend above.
    pure_bg = alpha < 0.01
    comp[pure_bg] = styled_bg[pure_bg]
    solid_fg = alpha > 0.99
    fg_u8 = np.clip(fg_blended + 0.5, 0.0, 255.0).astype(np.uint8)
    comp[solid_fg] = fg_u8[solid_fg]

    fg_mask = alpha > 0.5
    if np.any(fg_mask):
        comp_fg_f = comp[fg_mask].astype(np.float32)
        orig_fg_f = fg_b[fg_mask]
        fg_diff = round(float(np.abs(comp_fg_f - orig_fg_f).mean()), 2)

        def _chroma(arr: np.ndarray) -> np.ndarray:
            return arr / np.maximum(arr.sum(axis=-1, keepdims=True), 1.0)

        chroma_diff = round(
            float(np.abs(_chroma(comp_fg_f) - _chroma(orig_fg_f)).mean() * 255.0), 2
        )
    else:
        fg_diff, chroma_diff = 0.0, 0.0

    stats: Dict[str, Any] = {
        "original_background_preserved": bool(bg_max_diff == 0),
        "background_changed": bool(bg_max_diff > 0),
        "background_lighting_applied": bool(strength > 0.0001),
        "background_max_pixel_diff": int(bg_max_diff),
        "background_mean_pixel_diff": float(bg_mean_diff),
        "meanFgColorDiff": float(fg_diff),
        "meanFgChromaDiff": float(chroma_diff),
        "person_colors_preserved": bool(chroma_diff < 2.0),
    }
    return comp, stats


def relight_foreground_immutable(
    source_rgb: np.ndarray,
    alpha_mask: np.ndarray,
    lighting_preset: str,
    intensity: float = 100.0,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Relight a person's surroundings via official IC-Light without recolouring the person.

    Used by multipart `POST /api/relight` (image + person_mask + lighting_preset + intensity).
    The person keeps original hue/saturation/garment colours/details (IC-Light contributes only a
    low-frequency luminance gain), while the background receives the preset's lighting look.
    """
    key = normalize_preset_name(lighting_preset)
    cfg = IC_LIGHT_PRESETS[key]
    strength_pct = _normalize_intensity(intensity)
    t0 = time.perf_counter()

    if source_rgb is None or source_rgb.ndim != 3 or source_rgb.shape[2] != 3:
        raise ValueError("image must be an RGB image.")
    h, w = source_rgb.shape[:2]
    if h < 8 or w < 8:
        raise ValueError("image is too small to relight (minimum 8x8).")

    alpha = np.clip(np.asarray(alpha_mask, dtype=np.float32), 0.0, 1.0)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    if alpha.shape[:2] != (h, w):
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = refine_person_alpha(alpha)
    if int((alpha > 0.5).sum()) < 16:
        raise ValueError("person_mask is empty or does not cover a foreground person.")

    if strength_pct <= 0.01:
        comp = source_rgb.copy()
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(comp, mode="RGB").save(str(output_path), format="PNG")
        return {
            "success": True,
            "lighting_preset": key,
            "presetName": key,
            "presetLabel": cfg["label"],
            "intensity": 0.0,
            "original_background_preserved": True,
            "background_changed": False,
            "background_lighting_applied": False,
            "background_max_pixel_diff": 0,
            "background_mean_pixel_diff": 0.0,
            "meanFgColorDiff": 0.0,
            "meanFgChromaDiff": 0.0,
            "person_colors_preserved": True,
            "engine": "ic_light_sd15_fc",
            "device": "skipped_intensity_zero",
            "cached": False,
            "resolution": f"{w}x{h}",
            "processing_time_sec": round(time.perf_counter() - t0, 3),
            "output_path": str(output_path) if output_path else None,
        }

    # Edge refinement: decontaminate the thin anti-aliased matte band before conditioning IC-Light.
    fg_clean = decontaminate_edges(source_rgb, alpha)
    fg_gray = _make_ic_light_input(fg_clean, alpha)
    relit_raw, device_used = _run_ic_light_diffusion(fg_gray, preset_cfg=cfg)
    relit_fg, _ = _preserve_foreground_details(
        orig_fg=fg_clean,
        relit_fg=relit_raw,
        alpha=alpha,
        blend_alpha=cfg["blend_alpha"],
        gain_range=cfg.get("gain_range", (0.75, 1.35)),
    )

    comp, stats = composite_with_styled_background(
        base_img=source_rgb,
        fg_base=fg_clean,
        relit_fg=relit_fg,
        alpha=alpha,
        preset_key=key,
        intensity_pct=strength_pct,
        background_layer=None,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(comp, mode="RGB").save(str(output_path), format="PNG")

    return {
        "success": True,
        "lighting_preset": key,
        "presetName": key,
        "presetLabel": cfg["label"],
        "intensity": round(strength_pct, 1),
        **stats,
        "engine": "ic_light_sd15_fc",
        "device": device_used,
        "cached": False,
        "resolution": f"{w}x{h}",
        "processing_time_sec": round(time.perf_counter() - t0, 3),
        "output_path": str(output_path) if output_path else None,
    }


def _ensure_studio_lighting_assets(job_dir: Path) -> Dict[str, Any]:
    """Build/reuse the consistent lighting base for a job.

    - `fg_base`: untouched final studio foreground (decontaminated BiRefNet foreground + the gentle
      stage-9 natural lighting) — this is the "original final image" person layer.
    - `bg_layer`: immutable person-free reference studio background + floor shadow. It is never
      modified by any preset and never sent to IC-Light.
    - `base_comp`: original un-relit studio image (fg_base over bg_layer); equals stage 9 output
      for jobs rendered by the current Studio-Background engine. Saved as `studio_base_fixed_bg.png`
      and used for Before/After and Reset.
    """
    person_path, schp_path = _resolve_base_person_image(job_dir)
    fg_clean, alpha, fixed_bg, mask_source, reused_mask = get_or_create_birefnet_assets(
        person_path=person_path,
        job_dir=job_dir,
        schp_seg_path=schp_path,
        force_birefnet=False,
    )
    if float((alpha > 0.5).mean()) < 0.002:
        raise RuntimeError(
            "Cached person matte is empty; re-run the Studio-Background stage before relighting."
        )

    natural_cfg = STUDIO_ENGINE_PRESETS["natural"]
    fg_base = apply_independent_studio_lighting(
        fg_rgb=fg_clean,
        alpha=alpha,
        lighting_intensity=natural_cfg["lighting_intensity"],
        front_softbox=natural_cfg["front_softbox"],
        left_fill=natural_cfg["left_fill"],
        right_fill=natural_cfg["right_fill"],
        rim_light=natural_cfg["rim_light"],
        color_temp=natural_cfg["color_temp"],
    )
    bg_layer = add_contact_shadow(
        fixed_bg.copy(), alpha, shadow_intensity=AUTO_STUDIO_SHADOW_INTENSITY
    )
    base_comp = composite_foreground(fg_base, alpha, bg_layer)

    # Persist the immutable studio background layer + the un-relit studio base image.
    fixed_bg_out = job_dir / "studio_fixed_bg.png"
    immutable_bg_out = job_dir / _IMMUTABLE_BG_FILENAME
    base_out = job_dir / _BASE_IMAGE_FILENAME
    if not fixed_bg_out.exists():
        Image.fromarray(fixed_bg, mode="RGB").save(str(fixed_bg_out), format="PNG")
    Image.fromarray(bg_layer, mode="RGB").save(str(immutable_bg_out), format="PNG")
    Image.fromarray(base_comp, mode="RGB").save(str(base_out), format="PNG")

    return {
        "fg_base": fg_base,
        "fg_clean": fg_clean,
        "alpha": alpha,
        "bg_layer": bg_layer,
        "base_comp": base_comp,
        "fixed_bg": fixed_bg,
        "mask_source": mask_source,
        "reused_mask": reused_mask,
        "resolution": f"{fg_base.shape[1]}x{fg_base.shape[0]}",
        "source_person_image": person_path.name,
    }


def _diffusion_signature(cfg: Dict[str, Any]) -> str:
    """Signature of the IC-Light diffusion inputs; tuning luminance blend/backdrop look keeps cache."""
    payload = {k: cfg.get(k) for k in ("prompt", "bg_source", "cfg", "steps", "lowres_denoise")}
    payload["_POS_SUFFIX"] = _POS_SUFFIX
    payload["_NEG_PROMPT"] = _NEG_PROMPT
    payload["seed"] = _IC_LIGHT_SEED
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _assets_fingerprint(base_comp: np.ndarray, fg_base: np.ndarray, alpha: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(f"relight_algo_v{_RELIGHT_ALGO_VERSION}".encode("ascii"))
    h.update(str(base_comp.shape).encode("ascii"))
    h.update(base_comp.tobytes())
    h.update(fg_base.tobytes())
    alpha_u8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h.update(alpha_u8.tobytes())
    return h.hexdigest()[:20]


def _write_job_outputs(job_dir: Path, comp: np.ndarray, relight_out: Path) -> Dict[str, Optional[str]]:
    """Save the relit output to the relight cache, studio_final.png and (if tracked) 09_studio_final.png."""
    relight_out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(comp, mode="RGB")
    img.save(str(relight_out), format="PNG")
    img.save(str(job_dir / "studio_final.png"), format="PNG")
    final_09 = job_dir / "09_studio_final.png"
    updated_09 = False
    if final_09.exists():
        img.save(str(final_09), format="PNG")
        updated_09 = True
    return {"final_09": final_09.name if updated_09 else None}


def relight_job_with_ic_light(
    job_id: str,
    preset_name: str,
    intensity: float = 100.0,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Run official IC-Light on a completed try-on job.

    The person keeps original colours/details (IC-Light contributes only a low-frequency luminance
    gain), while the studio backdrop is visibly lit with the preset's colour/ambience. The result
    updates `studio_final.png` and `09_studio_final.png` (the tracked final output).
    """
    key = normalize_preset_name(preset_name)
    cfg = IC_LIGHT_PRESETS[key]
    strength_pct = _normalize_intensity(intensity)

    job_dir = OUTPUTS_DIR / job_id
    if not job_dir.exists():
        raise FileNotFoundError(f"Job '{job_id}' not found.")

    t0 = time.perf_counter()
    with _StateLock.lock:
        assets = _ensure_studio_lighting_assets(job_dir)
        fg_base = assets["fg_base"]
        alpha = assets["alpha"]
        bg_layer = assets["bg_layer"]
        base_comp = assets["base_comp"]
        mask_source = assets["mask_source"]
        reused_mask = assets["reused_mask"]
        resolution = assets["resolution"]

        relight_dir = job_dir / "relight"
        relight_dir.mkdir(parents=True, exist_ok=True)
        cached_out = relight_dir / f"{key}_light_output.png"
        raw_cache = relight_dir / f"{key}_iclight_raw.png"
        raw_meta_path = relight_dir / f"{key}_iclight_raw.json"
        styled_bg_path = relight_dir / f"{key}_bg_styled.png"
        fingerprint = _assets_fingerprint(base_comp, fg_base, alpha)
        diffusion_sig = _diffusion_signature(cfg)

        final_09_exists = (job_dir / "09_studio_final.png").exists()
        base_url = _url_for(job_id, _BASE_IMAGE_FILENAME)
        relight_url = _url_for(job_id, "relight", f"{key}_light_output.png")
        styled_bg_url = _url_for(job_id, "relight", f"{key}_bg_styled.png")
        final_09_url = _url_for(job_id, "09_studio_final.png") if final_09_exists else None

        def _persist_state(strength_val: float, device_used: str, cached: bool, stats: Dict[str, Any]) -> Dict[str, Any]:
            state = {
                "jobId": job_id,
                "presetName": key,
                "presetLabel": cfg["label"],
                "intensity": round(strength_val, 1),
                "engine": "ic_light_sd15_fc",
                "device": device_used,
                "cached": cached,
                "original_background_preserved": bool(stats["original_background_preserved"]),
                "background_changed": bool(stats["background_changed"]),
                "background_lighting_applied": bool(stats["background_lighting_applied"]),
                "background_max_pixel_diff": int(stats["background_max_pixel_diff"]),
                "background_mean_pixel_diff": float(stats["background_mean_pixel_diff"]),
                "meanFgColorDiff": float(stats["meanFgColorDiff"]),
                "meanFgChromaDiff": float(stats["meanFgChromaDiff"]),
                "person_colors_preserved": bool(stats["person_colors_preserved"]),
                "backgroundImageUrl": styled_bg_url if stats["background_lighting_applied"] else None,
                "imageUrl": relight_url,
                "relighted_image": relight_url,
                "baseImageUrl": base_url,
                "finalOutputUrl": final_09_url,
                "resolution": resolution,
                "maskSource": mask_source,
                "reusedCachedMask": reused_mask,
                "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _write_job_state(job_dir, state)
            return state

        # 0% intensity: no diffusion needed, output is the untouched original studio base.
        if strength_pct <= 0.01:
            comp = base_comp.copy()
            _write_job_outputs(job_dir, comp, cached_out)
            elapsed = round(time.perf_counter() - t0, 3)
            zero_stats = {
                "original_background_preserved": True,
                "background_changed": False,
                "background_lighting_applied": False,
                "background_max_pixel_diff": 0,
                "background_mean_pixel_diff": 0.0,
                "meanFgColorDiff": 0.0,
                "meanFgChromaDiff": 0.0,
                "person_colors_preserved": True,
            }
            zero_state = _persist_state(0.0, "skipped_intensity_zero", False, zero_stats)
            _set_job_status(job_id, status="completed", presetName=key, intensity=0.0, cached=False, error=None)
            return {
                **zero_state,
                "success": True,
                "jobId": job_id,
                "lighting_preset": key,
                "intensity": 0.0,
                "status": "completed",
                "fixedBackgroundHex": FIXED_STUDIO_BG_HEX,
                "updatesFinalOutput": False,
                "processing_time_sec": elapsed,
            }

        # 1. Reuse cached raw IC-Light diffusion output for the same preset & same base.
        #    Intensity / backdrop lighting / luminance-blend weights are applied afterwards, so
        #    changing them is instant and never needs a GPU re-run.
        relit_raw: Optional[np.ndarray] = None
        device_used = "cuda"
        used_cache = False
        if not force_rerun and raw_cache.exists() and raw_meta_path.exists():
            try:
                meta = json.loads(raw_meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("fingerprint") == fingerprint
                    and int(meta.get("algoVersion", 0)) == _RELIGHT_ALGO_VERSION
                    and meta.get("cacheKind") == "ic_light_raw_resized"
                    and meta.get("diffusionSignature") == diffusion_sig
                ):
                    relit_raw = np.array(Image.open(raw_cache).convert("RGB"))
                    if relit_raw.shape[:2] != fg_base.shape[:2]:
                        relit_raw = None
                    else:
                        used_cache = True
                        device_used = "cache"
            except Exception as exc:
                logger.warning("[IC-Light] Ignoring unreadable raw cache %s: %s", raw_cache, exc)
                relit_raw = None

        _set_job_status(
            job_id,
            status="running",
            presetName=key,
            intensity=round(strength_pct, 1),
            cached=used_cache,
            error=None,
        )
        try:
            if relit_raw is None:
                # Background NEVER enters diffusion: flat neutral gray outside the person matte.
                fg_gray = _make_ic_light_input(fg_base, alpha)
                relit_raw, device_used = _run_ic_light_diffusion(fg_gray, preset_cfg=cfg)
                Image.fromarray(relit_raw, mode="RGB").save(str(raw_cache), format="PNG")
                raw_meta_path.write_text(
                    json.dumps(
                        {
                            "fingerprint": fingerprint,
                            "algoVersion": _RELIGHT_ALGO_VERSION,
                            "cacheKind": "ic_light_raw_resized",
                            "diffusionSignature": diffusion_sig,
                            "presetName": key,
                            "engine": "ic_light_sd15_fc",
                            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            # 2. Person: IC-Light supplies ONLY low-frequency luminance gain; original hue,
            #    saturation, skin tone, garment colours/details are kept 100%.
            relit_fg, _raw_diff = _preserve_foreground_details(
                orig_fg=fg_base,
                relit_fg=relit_raw,
                alpha=alpha,
                blend_alpha=cfg["blend_alpha"],
                gain_range=cfg.get("gain_range", (0.75, 1.35)),
            )

            # 3. Backdrop: preset-specific studio lighting look; foreground composited on top.
            final_comp, stats = composite_with_styled_background(
                base_img=base_comp,
                fg_base=fg_base,
                relit_fg=relit_fg,
                alpha=alpha,
                preset_key=key,
                intensity_pct=strength_pct,
                background_layer=bg_layer,
            )
            styled_bg, _bg_mean, _bg_max = _apply_preset_background_lighting(
                bg_layer, alpha, key, strength_pct
            )
            Image.fromarray(styled_bg, mode="RGB").save(str(styled_bg_path), format="PNG")
            _write_job_outputs(job_dir, final_comp, cached_out)
            elapsed = round(time.perf_counter() - t0, 3)
            state = _persist_state(strength_pct, device_used, used_cache, stats)
        except Exception as exc:
            _set_job_status(job_id, status="failed", presetName=key, error=str(exc))
            raise

        _set_job_status(
            job_id,
            status="completed",
            presetName=key,
            device=device_used,
            intensity=round(strength_pct, 1),
            cached=used_cache,
            error=None,
        )
        return {
            **state,
            "success": True,
            "status": "completed",
            "fixedBackgroundHex": FIXED_STUDIO_BG_HEX,
            "updatesFinalOutput": bool(final_09_exists),
            "processing_time_sec": elapsed,
        }


def reset_job_relight(job_id: str) -> Dict[str, Any]:
    """Reset the job's final output strictly back to the untouched original studio image."""
    job_dir = OUTPUTS_DIR / job_id
    if not job_dir.exists():
        raise FileNotFoundError(f"Job '{job_id}' not found.")
    t0 = time.perf_counter()
    with _StateLock.lock:
        assets = _ensure_studio_lighting_assets(job_dir)
        base_comp = assets["base_comp"]
        img = Image.fromarray(base_comp, mode="RGB")
        img.save(str(job_dir / "studio_base_fixed_bg.png"), format="PNG")
        img.save(str(job_dir / "studio_final.png"), format="PNG")
        final_09 = job_dir / "09_studio_final.png"
        if final_09.exists():
            img.save(str(final_09), format="PNG")
        base_url = _url_for(job_id, _BASE_IMAGE_FILENAME)
        elapsed = round(time.perf_counter() - t0, 3)
        state = {
            "jobId": job_id,
            "presetName": "reset",
            "presetLabel": "Original (Reset)",
            "intensity": 0.0,
            "engine": "ic_light_sd15_fc",
            "device": "none",
            "cached": False,
            "original_background_preserved": True,
            "background_changed": False,
            "background_lighting_applied": False,
            "background_max_pixel_diff": 0,
            "background_mean_pixel_diff": 0.0,
            "meanFgColorDiff": 0.0,
            "meanFgChromaDiff": 0.0,
            "person_colors_preserved": True,
            "imageUrl": base_url,
            "relighted_image": base_url,
            "baseImageUrl": base_url,
            "finalOutputUrl": _url_for(job_id, "09_studio_final.png") if final_09.exists() else None,
            "resolution": assets["resolution"],
            "maskSource": assets["mask_source"],
            "reusedCachedMask": assets["reused_mask"],
            "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_job_state(job_dir, state)
        _set_job_status(job_id, status="reset", presetName="reset", error=None)

    return {
        "success": True,
        "jobId": job_id,
        "presetName": "reset",
        "presetLabel": "Original (Reset)",
        "intensity": 0.0,
        "status": "completed",
        "engine": "ic_light_sd15_fc",
        "device": "none",
        "cached": False,
        "original_background_preserved": True,
        "background_changed": False,
        "background_lighting_applied": False,
        "background_max_pixel_diff": 0,
        "background_mean_pixel_diff": 0.0,
        "meanFgColorDiff": 0.0,
        "meanFgChromaDiff": 0.0,
        "person_colors_preserved": True,
        "maskSource": assets["mask_source"],
        "reusedMask": assets["reused_mask"],
        "reusedCachedMask": assets["reused_mask"],
        "resolution": assets["resolution"],
        "imageUrl": base_url,
        "relighted_image": base_url,
        "baseImageUrl": base_url,
        "finalOutputUrl": state["finalOutputUrl"],
        "updatesFinalOutput": bool(final_09.exists()),
        "processing_time_sec": elapsed,
    }
