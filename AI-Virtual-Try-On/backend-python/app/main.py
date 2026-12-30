import logging
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import BASE_DIR, LOGS_DIR, OUTPUTS_DIR, PYTHON_HOST, PYTHON_PORT
from app.model_manager import acquire_model_lock, get_device_info, get_model_registry_snapshot
from app.models.leffa import DEFAULT_LEFFA_CONFIG, get_leffa_status, run_leffa_tryon
from app.models.leffa.config import normalize_category
from app.pipeline import execute_pipeline, job_registry
from app.services.garment_detector import detect_garment_category
from app.services.prefetch import get_prefetch_status, trigger_cpu_prefetch
from app.services.webhook_service import WebhookService

LOGS_DIR.mkdir(parents=True, exist_ok=True)
LEFFA_OUT_DIR = OUTPUTS_DIR / "leffa"
ENHANCED_OUT_DIR = OUTPUTS_DIR / "enhanced"
LEFFA_OUT_DIR.mkdir(parents=True, exist_ok=True)
ENHANCED_OUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "python_backend.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("tryon.api")

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

from app.studio_routes import relight_api_router, router as studio_router

app = FastAPI(title="AI Virtual Try-On Python Service (Leffa + AI Studio)", version="2.2.0")
app.include_router(studio_router)
app.include_router(relight_api_router)
webhook_service = WebhookService()


class PipelineStartRequest(BaseModel):
    jobId: str
    personImagePath: str
    clothingImagePath: str
    garmentCategory: str = "upper_body"
    notifyWebhook: bool = True


class WebhookTestRequest(BaseModel):
    jobId: str = "TRYON-TEST"
    model: str = "YOLOv8"
    status: str = "completed"
    outputPath: Optional[str] = "outputs/TRYON-TEST/01_yolo_detection.jpg"


def _resolve_workspace_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (BASE_DIR / p).resolve()


async def _save_validated_upload(upload: UploadFile, dest_path: Path) -> None:
    ext = Path(upload.filename or "").suffix.lower()
    ctype = (upload.content_type or "").lower()
    if ext not in ALLOWED_EXTS and ctype not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for '{upload.filename}'. Allowed: JPG, PNG, WEBP.",
        )
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{upload.filename}' is empty.")
    if len(data) > DEFAULT_LEFFA_CONFIG.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File '{upload.filename}' exceeds maximum allowed size ({DEFAULT_LEFFA_CONFIG.max_upload_bytes // (1024*1024)} MB).",
        )
    dest_path.write_bytes(data)


@app.on_event("startup")
def _startup_preload_models():
    """Preload lightweight CPU ONNX models in background without blocking API startup."""
    try:
        from app.services.studio_engine import preload_birefnet_in_background

        preload_birefnet_in_background()
    except Exception as exc:
        logger.warning("Background model preload skipped: %s", exc)


@app.get("/api/models/status")
def models_status():
    return {
        "models": get_model_registry_snapshot(),
        "leffa": get_leffa_status(),
    }


@app.get("/health")
def health():
    dev = get_device_info()
    return {
        "status": "ok",
        "service": "python-ai-backend",
        "tryon_model": "Leffa",
        "cuda_available": dev.cuda_available,
        "device_name": dev.device_name,
        "total_vram_mb": dev.total_vram_mb,
        "free_vram_mb": dev.free_vram_mb,
        "leffa_status": get_leffa_status(),
    }


@app.get("/api/v1/pipeline/active")
def active_pipeline():
    active = job_registry.get_active_job()
    if active:
        return {"active": True, "jobId": active["jobId"], "currentStage": active.get("currentStage")}
    return {"active": False, "jobId": None, "currentStage": None}


@app.post("/api/v1/pipeline/prefetch")
def start_prefetch(req: PipelineStartRequest):
    person_path = _resolve_workspace_path(req.personImagePath)
    clothing_path = _resolve_workspace_path(req.clothingImagePath)
    if not person_path.exists() or not clothing_path.exists():
        raise HTTPException(status_code=400, detail="Person or clothing image not found for prefetch.")
    return trigger_cpu_prefetch(req.jobId, person_path, clothing_path)


@app.get("/api/v1/pipeline/prefetch/status")
def prefetch_status():
    return get_prefetch_status()


@app.post("/api/v1/pipeline/start")
def start_pipeline(req: PipelineStartRequest, background_tasks: BackgroundTasks):
    person_path = _resolve_workspace_path(req.personImagePath)
    clothing_path = _resolve_workspace_path(req.clothingImagePath)

    if not person_path.exists():
        raise HTTPException(status_code=400, detail=f"Person image not found: {person_path}")
    if not clothing_path.exists():
        raise HTTPException(status_code=400, detail=f"Clothing image not found: {clothing_path}")

    if (req.garmentCategory or "").strip().lower() in ("", "auto"):
        detected = detect_garment_category(clothing_path)
        category = detected["category"]
        logger.info("[AutoCategory] %s -> %s (conf=%.2f, reason=%s)", clothing_path.name, category, detected["confidence"], detected["reason"])
    else:
        try:
            category = normalize_category(req.garmentCategory)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    existing = job_registry.get_job(req.jobId)
    if existing and existing.get("status") == "running":
        raise HTTPException(status_code=409, detail=f"Job {req.jobId} is already running")

    # Allow multiple jobs to run concurrently in parallel threads.
    # Individual GPU stages are automatically serialized by acquire_model_lock()
    # so 4 GB VRAM never hits CUDA Out Of Memory.
    background_tasks.add_task(
        execute_pipeline,
        req.jobId,
        person_path,
        clothing_path,
        webhook_service,
        req.notifyWebhook,
        category,
    )
    return {
        "accepted": True,
        "jobId": req.jobId,
        "garmentCategory": category,
        "model": "Leffa",
        "status": "running",
    }


@app.get("/api/v1/pipeline/status/{job_id}")
def pipeline_status(job_id: str):
    job = job_registry.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@app.post("/api/tryon/detect-category")
async def detect_category_endpoint(clothing_image: UploadFile = File(...)):
    """Auto-detect garment category (upper_body | lower_body | dresses) from an uploaded image."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="cat_"))
    try:
        ext = Path(clothing_image.filename or "garment.jpg").suffix.lower() or ".jpg"
        tmp_path = tmp_dir / f"garment{ext}"
        await _save_validated_upload(clothing_image, tmp_path)
        return detect_garment_category(tmp_path, original_filename=clothing_image.filename)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/tryon/leffa/status")
def leffa_status():
    return get_leffa_status()


@app.post("/api/tryon/leffa")
async def tryon_leffa(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    garment_category: str = Form("upper_body"),
):
    return await _handle_leffa_request(
        person_image=person_image,
        garment_image=garment_image,
        garment_category=garment_category,
        preview=False,
    )


@app.post("/api/tryon/leffa/preview")
async def tryon_leffa_preview(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    garment_category: str = Form("upper_body"),
):
    return await _handle_leffa_request(
        person_image=person_image,
        garment_image=garment_image,
        garment_category=garment_category,
        preview=True,
    )


async def _handle_leffa_request(
    person_image: UploadFile,
    garment_image: UploadFile,
    garment_category: str,
    preview: bool,
):
    try:
        category = normalize_category(garment_category)
    except ValueError as exc:
        return {
            "success": False,
            "generated_image_url": None,
            "processing_time": 0.0,
            "model_name": "Leffa",
            "error_message": str(exc),
        }

    tmp_dir = Path(tempfile.mkdtemp(prefix="leffa_req_"))
    try:
        person_ext = Path(person_image.filename or "person.png").suffix.lower() or ".png"
        garment_ext = Path(garment_image.filename or "garment.png").suffix.lower() or ".png"
        person_path = tmp_dir / f"person{person_ext}"
        garment_path = tmp_dir / f"garment{garment_ext}"
        await _save_validated_upload(person_image, person_path)
        await _save_validated_upload(garment_image, garment_path)

        tag = "preview" if preview else "tryon"
        filename = f"leffa_{tag}_{category}_{uuid.uuid4().hex[:10]}.png"
        out_path = LEFFA_OUT_DIR / filename

        with acquire_model_lock():
            result = run_leffa_tryon(
                person_image_path=person_path,
                garment_image_path=garment_path,
                output_path=out_path,
                garment_category=category,
                width=384 if preview else DEFAULT_LEFFA_CONFIG.width,
                height=512 if preview else DEFAULT_LEFFA_CONFIG.height,
                steps=10 if preview else DEFAULT_LEFFA_CONFIG.steps,
                guidance_scale=DEFAULT_LEFFA_CONFIG.guidance_scale,
                ref_acceleration=True,
                repaint=True,
                unload_after=True,
            )

        return {
            "success": True,
            "generated_image_url": f"/api/tryon/leffa/result/{filename}",
            "processing_time": result["processing_time_s"],
            "model_name": result["model_name"],
            "device": result["device"],
            "peak_gpu_memory_mb": result["peak_gpu_memory_mb"],
            "error_message": None,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Leffa API request failed: %s", exc)
        return {
            "success": False,
            "generated_image_url": None,
            "processing_time": 0.0,
            "model_name": "Leffa",
            "error_message": str(exc),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/tryon/leffa/result/{filename}")
def leffa_result(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    for base in (LEFFA_OUT_DIR, ENHANCED_OUT_DIR):
        candidate = (base / filename).resolve()
        if candidate.parent == base.resolve() and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate), media_type="image/png", filename=filename)
    raise HTTPException(status_code=404, detail=f"Result file '{filename}' not found.")


@app.post("/api/v1/webhook/test")
def test_webhook(req: WebhookTestRequest):
    ok = webhook_service.send_stage_update(
        job_id=req.jobId,
        model=req.model,
        status=req.status,
        output_path=req.outputPath,
    )
    return {"delivered": ok, "jobId": req.jobId, "model": req.model, "status": req.status}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=PYTHON_HOST, port=PYTHON_PORT, reload=False)
