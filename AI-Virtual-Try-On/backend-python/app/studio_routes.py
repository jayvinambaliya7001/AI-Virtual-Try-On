"""FastAPI router for Automatic White Infinity Studio Background + IC-Light Lighting Effects System.

Endpoints:
  - `POST /api/relight` (multipart: image, person_mask, lighting_preset, intensity -> relighted_image,
    original_background_preserved, person_colors_preserved, background_max_pixel_diff, ...) and
    (JSON: jobId, lighting_preset, intensity -> studio_final.png + 09_studio_final.png updated).
  - `GET  /api/studio/relight/status/{job_id}` — IC-Light status + persisted preset applied to the job.
  - `POST /api/studio/relight/reset` — restore the untouched original white studio image.
  - Legacy/independent studio controls under `/api/studio/*` (kept for compatibility).

Lighting presets light ONLY the studio backdrop with the preset's colour/ambience; the person is
never recoloured (IC-Light supplies a low-frequency luminance gain only: hue, saturation, skin tone
and garment colours/details stay original).
"""

from __future__ import annotations

import hashlib
import logging
import math
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.config import BASE_DIR, OUTPUTS_DIR
from app.model_manager import acquire_model_lock, clear_gpu_memory
from app.models.ic_light import (
    IC_LIGHT_PRESETS,
    get_ic_light_status,
    normalize_preset_name,
    relight_foreground_immutable,
    relight_job_with_ic_light,
    reset_job_relight,
)
from app.services.bg_relight_engine import (
    BG_RELIGHT_PRESETS,
    get_mask_cache_stats,
    render_bg_relight_job,
)
from app.services.studio_engine import (
    FIXED_STUDIO_BG_HEX,
    LIGHTING_PRESETS,
    apply_lighting_preset,
    is_birefnet_available,
    render_fixed_studio,
)

logger = logging.getLogger("tryon.studio.routes")
router = APIRouter(prefix="/api/studio", tags=["AI Studio"])
relight_api_router = APIRouter(prefix="/api", tags=["IC-Light Relight"])
SCRIPTS_DIR = BASE_DIR / "scripts"


class StudioLightingRequest(BaseModel):
    jobId: str
    lightingIntensity: float = 50.0  # 0..100%
    frontSoftbox: bool = True
    leftFill: bool = True
    rightFill: bool = True
    rimLight: bool = True
    colorTemp: float = 0.0  # -100 (Cool) .. 0 (Neutral) .. +100 (Warm)
    shadowIntensity: float = 45.0  # 0..100%
    enhanceAfter: bool = False


def _parse_intensity(raw: Any, default: float = 100.0) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return float(default)
    try:
        value = float(raw)
    except Exception as exc:
        raise ValueError("intensity must be a number between 0 and 100.") from exc
    if not math.isfinite(value) or value < 0.0 or value > 100.0:
        raise ValueError("intensity must be between 0 and 100.")
    return float(value)


def _resolve_job_image(job_id: str) -> tuple[Path, Path, Optional[Path]]:
    job_dir = OUTPUTS_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    for cand in (
        job_dir / "08_final_enhanced_orig_bg.png",
        job_dir / "05_final_tryon.png",
        job_dir / "08_final_enhanced.png",
    ):
        if cand.exists():
            schp = job_dir / "02_schp_segmentation.png"
            return job_dir, cand, (schp if schp.exists() else None)
    raise HTTPException(status_code=404, detail=f"No generated try-on image found for job '{job_id}'.")


def _run_realesrgan_on_studio(studio_path: Path, job_dir: Path) -> Optional[Path]:
    """Run existing Real-ESRGAN script on the studio output (safe 4GB VRAM, tile=256)."""
    script_path = SCRIPTS_DIR / "run_realesrgan.py"
    if not script_path.exists():
        return None
    enhanced_dir = job_dir / "studio_enhanced_tmp"
    enhanced_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-X",
        "faulthandler",
        "-u",
        str(script_path),
        "--input",
        str(studio_path),
        "--output-dir",
        str(enhanced_dir),
        "--tile",
        "256",
    ]
    try:
        with acquire_model_lock():
            proc = subprocess.run(cmd, cwd=str(BASE_DIR))
            clear_gpu_memory()
        gen = enhanced_dir / "06_realesrgan_enhanced.png"
        if proc.returncode == 0 and gen.exists():
            final_enh = job_dir / "studio_enhanced.png"
            shutil.move(str(gen), str(final_enh))
            return final_enh
        logger.warning("[Studio] Real-ESRGAN on studio image exited with %s", proc.returncode)
        return None
    finally:
        shutil.rmtree(enhanced_dir, ignore_errors=True)


class LightingPresetRequest(BaseModel):
    jobId: str
    presetName: str = "natural"


class RelightRequest(BaseModel):
    jobId: str
    presetName: Optional[str] = None
    lighting_preset: Optional[str] = None
    intensity: float = 100.0
    forceRerun: bool = False


class ResetRelightRequest(BaseModel):
    jobId: str


@router.get("/config")
def get_studio_config():
    return {
        "fixedBackgroundHex": FIXED_STUDIO_BG_HEX,
        "fixedBackgroundLabel": "White Curved Infinity Studio (exact reference image)",
        "birefnetAvailable": is_birefnet_available(),
        "relightEngine": "ic_light_sd15_fc (official IC-Light, iclight_sd15_fc.safetensors)",
        "relightBehavior": "preset_specific_studio_backdrop_lighting_with_person_colour_preservation",
        "icLightPresets": [
            {"id": k, "label": v["label"]} for k, v in IC_LIGHT_PRESETS.items()
        ],
        "intensityRange": [0, 100],
        "lightingPresets": [
            {"id": k, "label": v["label"]}
            for k, v in LIGHTING_PRESETS.items()
            if k != "reset"
        ],
    }


@router.post("/relight")
def relight_endpoint(req: RelightRequest):
    """Job-mode IC-Light relighting (`/api/studio/relight`)."""
    preset = req.lighting_preset or req.presetName or "natural"
    try:
        return relight_job_with_ic_light(
            job_id=req.jobId,
            preset_name=preset,
            intensity=req.intensity,
            force_rerun=req.forceRerun,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("[IC-Light] Relight failed for %s (%s)", req.jobId, preset)
        raise HTTPException(status_code=500, detail=f"IC-Light relighting failed: {exc}")


@relight_api_router.post("/relight")
async def api_relight_endpoint(request: Request):
    """Lighting Effects System API.

    Multipart form (`image`, `person_mask`, `lighting_preset`, `intensity`) -> IC-Light
    luminance-only person relight + preset-specific studio backdrop lighting.
    JSON body (`jobId`, `lighting_preset`, `intensity`) -> relights the saved final try-on job.

    Returns `relighted_image`, `original_background_preserved` (true only when the backdrop is
    untouched, e.g. intensity 0%), `person_colors_preserved` (true: person hue/saturation/garment
    colours kept), `background_changed`, `background_max_pixel_diff`, `background_mean_pixel_diff`,
    `meanFgColorDiff`, `meanFgChromaDiff` and other diagnostic fields.
    The blocking GPU/CPU inference runs in a worker thread so the API event loop stays responsive.
    """
    ctype = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in ctype:
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid multipart form data: {exc}") from exc

        image_file = form.get("image")
        mask_file = form.get("person_mask")
        if image_file is None or mask_file is None or not hasattr(image_file, "read") or not hasattr(mask_file, "read"):
            raise HTTPException(
                status_code=400,
                detail="Both 'image' and 'person_mask' files are required (multipart/form-data).",
            )

        try:
            preset_key = normalize_preset_name(
                str(form.get("lighting_preset") or form.get("presetName") or form.get("preset") or "natural")
            )
            intensity = _parse_intensity(form.get("intensity"), default=100.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            image_bytes = await image_file.read()
            mask_bytes = await mask_file.read()
            if not image_bytes or not mask_bytes:
                raise ValueError("Uploaded image or person_mask file is empty.")
            src_rgb = np.array(Image.open(BytesIO(image_bytes)).convert("RGB"), dtype=np.uint8)
            mask_arr = np.array(Image.open(BytesIO(mask_bytes)).convert("L"), dtype=np.float32) / 255.0
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not decode 'image' or 'person_mask' as image files: {exc}",
            ) from exc

        if src_rgb.shape[0] < 8 or src_rgb.shape[1] < 8:
            raise HTTPException(status_code=400, detail="Uploaded image is too small (minimum 8x8).")
        if float((mask_arr > 0.5).mean()) <= 0.0:
            raise HTTPException(status_code=400, detail="person_mask is empty (no foreground pixels).")

        out_dir = OUTPUTS_DIR / "relight_uploads"
        out_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(
            image_bytes + mask_bytes + f"{preset_key}:{intensity:.2f}".encode("ascii")
        ).hexdigest()[:12]
        out_path = out_dir / f"{preset_key}_{int(round(intensity))}_{digest}_relighted.png"
        try:
            res = await run_in_threadpool(
                relight_foreground_immutable,
                src_rgb,
                mask_arr,
                preset_key,
                intensity,
                out_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("[IC-Light] /api/relight multipart failed")
            raise HTTPException(status_code=500, detail=f"IC-Light relighting failed: {exc}") from exc

        rel_url = f"/outputs/relight_uploads/{out_path.name}"
        return {
            **res,
            "source": "upload",
            "relighted_image": rel_url,
            "imageUrl": rel_url,
        }

    # JSON body mode
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object.")

    job_id = str(body.get("jobId") or body.get("job_id") or "").strip()
    if not job_id:
        raise HTTPException(
            status_code=400,
            detail="Provide either multipart (image, person_mask, lighting_preset, intensity) or JSON jobId.",
        )
    preset = body.get("lighting_preset") or body.get("presetName") or body.get("preset") or "natural"
    try:
        normalize_preset_name(str(preset))
        intensity = _parse_intensity(
            body.get("intensity") if body.get("intensity") is not None else 100.0, default=100.0
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    force_rerun = bool(body.get("forceRerun", False))
    try:
        res = await run_in_threadpool(
            relight_job_with_ic_light,
            job_id,
            str(preset),
            intensity,
            force_rerun,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("[IC-Light] /api/relight JSON failed for %s", job_id)
        raise HTTPException(status_code=500, detail=f"IC-Light relighting failed: {exc}") from exc
    return {**res, "source": "job"}


@router.get("/relight/status/{job_id}")
def relight_status_endpoint(job_id: str):
    return get_ic_light_status(job_id=job_id)


@router.get("/relight/result/{job_id}/{preset_name}")
def relight_result_endpoint(job_id: str, preset_name: str):
    key = preset_name.strip().lower()
    out_path = OUTPUTS_DIR / job_id / "relight" / f"{key}_light_output.png"
    if not out_path.exists():
        raise HTTPException(status_code=404, detail=f"Relight result '{key}' not found for job '{job_id}'.")
    return {
        "success": True,
        "jobId": job_id,
        "presetName": key,
        "status": "completed",
        "imageUrl": f"/outputs/{job_id}/relight/{key}_light_output.png",
        "relighted_image": f"/outputs/{job_id}/relight/{key}_light_output.png",
    }


@router.post("/relight/reset")
def relight_reset_endpoint(req: ResetRelightRequest):
    try:
        return reset_job_relight(req.jobId)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("[IC-Light] Reset failed for %s", req.jobId)
        raise HTTPException(status_code=500, detail=f"Reset failed: {exc}")


class BgRelightRequest(BaseModel):
    jobId: str
    mode: str = "fast"  # "fast" (OpenCV/NumPy) | "ai" (IC-Light)
    preset: Optional[str] = None
    colorHex: str = "#f4f6fa"
    intensity: float = 50.0
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    temperature: float = 0.0
    direction: str = "top"
    posX: float = 0.5
    posY: float = 0.35
    relightSubject: bool = False
    exportFormat: str = "png"
    quality: int = 92


@router.get("/bg-relight/presets")
def bg_relight_presets():
    return {
        "presets": [{"id": k, **v} for k, v in BG_RELIGHT_PRESETS.items()],
        "cache": get_mask_cache_stats(),
    }


@router.get("/bg-relight/cache-stats")
def bg_relight_cache_stats():
    return get_mask_cache_stats()


@router.post("/bg-relight/apply")
def bg_relight_apply(req: BgRelightRequest):
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    # Optional Advanced AI Mode delegates straight to existing IC-Light module
    if req.mode.strip().lower() == "ai":
        ai_preset = req.preset if req.preset in ("natural", "softbox", "bright", "cinematic", "warm", "cool", "rim") else "natural"
        return relight_job_with_ic_light(job_id=req.jobId, preset_name=ai_preset, intensity=req.intensity)

    out_base = job_dir / "bg_relight_preview"
    res = render_bg_relight_job(
        person_path=img_path,
        output_path=out_base,
        schp_seg_path=schp_path,
        preset=req.preset,
        color_hex=req.colorHex,
        intensity=req.intensity,
        brightness=req.brightness,
        contrast=req.contrast,
        saturation=req.saturation,
        temperature=req.temperature,
        direction=req.direction,
        pos_x=req.posX,
        pos_y=req.posY,
        relight_subject=req.relightSubject,
        export_format=req.exportFormat,
        quality=req.quality,
    )
    filename = Path(res["output_path"]).name
    return {
        **res,
        "jobId": req.jobId,
        "outputUrl": f"/outputs/{req.jobId}/{filename}",
    }


@router.post("/bg-relight/export")
def bg_relight_export(req: BgRelightRequest):
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    out_base = job_dir / "bg_relight_export"
    res = render_bg_relight_job(
        person_path=img_path,
        output_path=out_base,
        schp_seg_path=schp_path,
        preset=req.preset,
        color_hex=req.colorHex,
        intensity=req.intensity,
        brightness=req.brightness,
        contrast=req.contrast,
        saturation=req.saturation,
        temperature=req.temperature,
        direction=req.direction,
        pos_x=req.posX,
        pos_y=req.posY,
        relight_subject=req.relightSubject,
        export_format=req.exportFormat,
        quality=req.quality,
    )
    filename = Path(res["output_path"]).name
    return {
        **res,
        "jobId": req.jobId,
        "downloadUrl": f"/outputs/{req.jobId}/{filename}",
    }


@router.post("/apply-lighting-preset")
def apply_lighting_preset_endpoint(req: LightingPresetRequest):
    """Apply one-click studio lighting preset strictly from the saved base image + cached mask."""
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    out_path = job_dir / "studio_final.png"
    try:
        res = apply_lighting_preset(
            person_path=img_path,
            output_path=out_path,
            preset_name=req.presetName,
            schp_seg_path=schp_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        **res,
        "jobId": req.jobId,
        "baseImageUrl": f"/outputs/{req.jobId}/studio_base_fixed_bg.png",
        "maskUrl": f"/outputs/{req.jobId}/studio_birefnet_mask.png",
        "outputUrl": f"/outputs/{req.jobId}/studio_final.png",
    }


@router.post("/apply-fixed-background")
def apply_fixed_background(req: StudioLightingRequest):
    """Apply the permanent reference studio background using BiRefNet (caches mask & BG for reuse)."""
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    out_path = job_dir / "studio_final.png"
    res = render_fixed_studio(
        person_path=img_path,
        output_path=out_path,
        schp_seg_path=schp_path,
        lighting_intensity=req.lightingIntensity,
        front_softbox=req.frontSoftbox,
        left_fill=req.leftFill,
        right_fill=req.rightFill,
        rim_light=req.rimLight,
        color_temp=req.colorTemp,
        shadow_intensity=req.shadowIntensity,
        force_birefnet=False,
    )
    return {
        **res,
        "jobId": req.jobId,
        "maskUrl": f"/outputs/{req.jobId}/studio_birefnet_mask.png",
        "outputUrl": f"/outputs/{req.jobId}/studio_final.png",
    }


@router.post("/update-lighting")
def update_lighting(req: StudioLightingRequest):
    """Update ONLY lighting using cached BiRefNet mask + studio background (<1s, zero re-runs)."""
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    out_path = job_dir / "studio_final.png"
    res = render_fixed_studio(
        person_path=img_path,
        output_path=out_path,
        schp_seg_path=schp_path,
        lighting_intensity=req.lightingIntensity,
        front_softbox=req.frontSoftbox,
        left_fill=req.leftFill,
        right_fill=req.rightFill,
        rim_light=req.rimLight,
        color_temp=req.colorTemp,
        shadow_intensity=req.shadowIntensity,
        force_birefnet=False,
    )
    return {
        **res,
        "jobId": req.jobId,
        "maskUrl": f"/outputs/{req.jobId}/studio_birefnet_mask.png",
        "outputUrl": f"/outputs/{req.jobId}/studio_final.png",
    }


@router.post("/update-shadow")
def update_shadow(req: StudioLightingRequest):
    """Update ONLY ground contact shadow intensity using cached BiRefNet mask + studio background."""
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    out_path = job_dir / "studio_final.png"
    res = render_fixed_studio(
        person_path=img_path,
        output_path=out_path,
        schp_seg_path=schp_path,
        lighting_intensity=req.lightingIntensity,
        front_softbox=req.frontSoftbox,
        left_fill=req.leftFill,
        right_fill=req.rightFill,
        rim_light=req.rimLight,
        color_temp=req.colorTemp,
        shadow_intensity=req.shadowIntensity,
        force_birefnet=False,
    )
    return {
        **res,
        "jobId": req.jobId,
        "maskUrl": f"/outputs/{req.jobId}/studio_birefnet_mask.png",
        "outputUrl": f"/outputs/{req.jobId}/studio_final.png",
    }


@router.post("/render-final")
def render_final(req: StudioLightingRequest):
    """Render final studio image (+ optional Real-ESRGAN enhancement)."""
    job_dir, img_path, schp_path = _resolve_job_image(req.jobId)
    out_path = job_dir / "studio_final.png"
    res = render_fixed_studio(
        person_path=img_path,
        output_path=out_path,
        schp_seg_path=schp_path,
        lighting_intensity=req.lightingIntensity,
        front_softbox=req.frontSoftbox,
        left_fill=req.leftFill,
        right_fill=req.rightFill,
        rim_light=req.rimLight,
        color_temp=req.colorTemp,
        shadow_intensity=req.shadowIntensity,
        force_birefnet=False,
    )
    final_url = f"/outputs/{req.jobId}/studio_final.png"
    enhanced = False
    if req.enhanceAfter:
        enh = _run_realesrgan_on_studio(out_path, job_dir)
        if enh is not None:
            enhanced = True
            final_url = f"/outputs/{req.jobId}/studio_enhanced.png"

    return {
        **res,
        "jobId": req.jobId,
        "enhanced": enhanced,
        "sourceImage": f"/outputs/{req.jobId}/{img_path.name}",
        "maskUrl": f"/outputs/{req.jobId}/studio_birefnet_mask.png",
        "outputUrl": final_url,
    }
