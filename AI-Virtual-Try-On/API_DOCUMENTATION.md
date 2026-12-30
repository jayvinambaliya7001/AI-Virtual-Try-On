# API Documentation (Leffa Virtual Try-On)

## Architecture Note
This workspace uses:
- **Python FastAPI AI Backend:** `http://127.0.0.1:8000` (`backend-python/app/main.py`)
- **Node.js Express API Backend:** `http://127.0.0.1:4000` (`backend-node/src/index.js`)
- **React Vite Frontend:** `http://127.0.0.1:5173` (`frontend/src/App.jsx`)

*(No ASP.NET Core `.csproj` / `.cs` backend exists in this workspace, so no C# controller/service files were invented or added.)*

---

## Python FastAPI Endpoints (`http://127.0.0.1:8000`)

### `GET /health`
Aggregated service + CUDA + Leffa status.

### `GET /api/tryon/leffa/status`
Returns live Leffa model status (`Ready`, `Loading`, `Processing`, `Completed`, `Failed`).

```json
{
  "model_name": "Leffa",
  "status": "Ready",
  "loaded": false,
  "model_type": null,
  "device": null,
  "error": null
}
```

### `POST /api/tryon/leffa`
Runs full Leffa virtual try-on (`multipart/form-data`).

**Form Fields:**
- `person_image` (file: JPG/PNG/WEBP, max 15 MB)
- `garment_image` (file: JPG/PNG/WEBP, max 15 MB)
- `garment_category` (string: `upper_body` | `lower_body` | `dresses`, default: `upper_body`)

**Response:**
```json
{
  "success": true,
  "generated_image_url": "/api/tryon/leffa/result/leffa_tryon_upper_body_xxxxxxxxxx.png",
  "processing_time": 42.15,
  "model_name": "Leffa (viton_hd)",
  "device": "cuda",
  "peak_gpu_memory_mb": 2100.0,
  "error_message": null
}
```

### `POST /api/tryon/leffa/preview`
Fast preview mode (`384x512`, `10` steps, `ref_acceleration=true`). Same request/response schema as `POST /api/tryon/leffa`.

### `GET /api/tryon/leffa/result/{filename}`
Serves the generated PNG from `outputs/leffa/` or `outputs/enhanced/`.

### `POST /api/tryon/detect-category`
Detects garment category (`upper_body` / `lower_body` / `dresses`) from an uploaded clothing image.

### Pipeline endpoints
- `POST /api/v1/pipeline/start` — `{ jobId, personImagePath, clothingImagePath, garmentCategory, notifyWebhook }`; launches the 9-stage pipeline in a background thread and returns immediately.
- `GET /api/v1/pipeline/status/{job_id}` — Live in-memory stage registry for the job.
- `GET /api/v1/pipeline/active` — Currently active in-memory job.
- `POST /api/v1/pipeline/prefetch`, `GET /api/v1/pipeline/prefetch/status` — CPU-side prefetch of the next images.
- `POST /api/v1/webhook/test` — Sends a signed test webhook.
- `/api/studio/*` — Studio lighting/config routes mounted by `studio_routes.py` (see Stage 9 section).

### Sample `curl` Request
```powershell
curl.exe -X POST http://127.0.0.1:8000/api/tryon/leffa ^
  -F "person_image=@sample_data/sample_person.jpg" ^
  -F "garment_image=@sample_data/sample_clothes.jpg" ^
  -F "garment_category=upper_body"
```

---

## Node.js Express Gateway Endpoints (`http://127.0.0.1:4000`)

### Core try-on & pipeline endpoints
- `GET /health` / `GET /api/health` — Aggregated Node + Python health & Leffa status
- `GET /api/tryon/leffa/status` — Proxies Python Leffa status
- `POST /api/tryon/detect-category` — Automatic garment category detection (`multipart/form-data`, field `clothingImage`)
- `POST /api/tryon/upload` — Uploads `personImage` and `clothingImage` (single pair)
- `POST /api/tryon/upload-batch` — Uploads `personImages` + `clothingImages` (up to 20 pairs)
- `POST /api/tryon/batch/start` — Accepts `{ items: [{ personImagePath, clothingImagePath, garmentCategory }], garmentCategory }`; creates queued jobs (`TRYON-xxxx`) and dispatches them. Each new job gets **9** `model_executions` rows.
- `POST /api/tryon/start` — Accepts `{ personImagePath, clothingImagePath, garmentCategory }` and starts the 9-stage sequential pipeline directly (HTTP `409` while another job is active)
- `POST /api/tryon/retry/:jobId` — Resets a failed job (`resetJobForRetry`) and re-queues it
- `GET /api/tryon/queue` — Active + queued jobs and CPU prefetch status
- `POST /api/tryon/queue/cancel/:jobId` — Cancels a queued job
- `GET /api/tryon/job/:jobId` — Enriched job metadata: `model_executions` (9 stages), `artifacts`, `quality_report`, `result`
- `GET /api/tryon/result/:jobId` — Summary (`resultPath`, `artifacts`, `downloadUrl`)
- `GET /api/tryon/download/:jobId?stage=...` — Downloads stage artifact:
  - `leffa` → `05_final_tryon.png`
  - `realesrgan` → `06_realesrgan_enhanced.png`
  - `gfpgan` → `07_gfpgan_face_restored.png`
  - `opencv_enhanced` → `08_final_enhanced.png` (pre-studio OpenCV output)
  - `studio` → `09_studio_final.png` (falls back to `studio_final.png` for legacy jobs)
  - `studio_enhanced` → `studio_enhanced.png`
  - `final` (default) or any other value → `job.result.result_path` (new jobs: `outputs/<jobId>/09_studio_final.png`)
- `GET /api/tryon/history` — Last 30 jobs
- `GET /api/events/:jobId` — Server-Sent Events (SSE): `snapshot`, `stage_update`, `job_completed`, `job_failed`
- `POST /api/webhooks/tryon-progress` / `POST /api/webhooks/tryon-completed` / `POST /api/webhooks/tryon-failed` — HMAC-signed webhooks from Python (`WEBHOOK_SECRET`)

### `artifacts` object returned by `GET /api/tryon/job/:jobId` (and SSE `job_completed` / `snapshot`)

| Key | File | Notes |
|---|---|---|
| `leffa` | `outputs/<jobId>/05_final_tryon.png` | Raw Leffa try-on |
| `realesrgan` | `outputs/<jobId>/06_realesrgan_enhanced.png` | x2 upscale |
| `gfpgan` | `outputs/<jobId>/07_gfpgan_face_restored.png` | Present only when GFPGAN ran |
| `opencv_enhanced` | `outputs/<jobId>/08_final_enhanced.png` | Pre-studio OpenCV polish (original background) |
| `opencv_final` | `outputs/<jobId>/09_studio_final.png` if present, else `08_final_enhanced.png` | **Final deliverable** (also drives the dashboard final preview) |
| `studio` | `09_studio_final.png` if present, else legacy `studio_final.png` | Automatic studio composite |

> `enrichJobPayload` checks file existence before emitting paths; missing files are `null` (never a broken URL).

---

## Automatic Studio Background Replacement — Stage 9 (`Studio-Background`)

Every try-on job automatically finishes with a tracked 9th stage that removes the **entire** original photo background and composites the generated person/outfit onto the exact reference **white curved infinity studio** image.

### Pipeline order
`YOLOv8` → `DWPose` → `SCHP` → `DensePose` → `Leffa` → `Real-ESRGAN` → `GFPGAN` → `OpenCV-Enhance` → **`Studio-Background`**

Stages run strictly sequentially in isolated subprocesses inside the global GPU lock (`backend-python/app/pipeline.py` via `scripts/run_studio_background.py`).

### Stage configuration
- Python stage list: `PIPELINE_STAGES` in `backend-python/app/config.py` (9 entries)
- Node stage list: `PIPELINE_MODELS` in `backend-node/src/db.js` (9 entries; every new job gets 9 `model_executions` rows)
- Stage script: `scripts/run_studio_background.py`
  - `--input` (default `<output-dir>/08_final_enhanced.png`)
  - `--output-dir` (job output directory)
  - writes metrics to `logs/metrics_studio_background.json` (key `studio_background`)
- Engine: `backend-python/app/services/studio_engine.py` → `render_auto_studio_background()`

### Reference background (exact image)
- URL: `https://img.magnific.com/premium-photo/white-curved-studio-infinity-background_990473-13652.jpg?semt=ais_hybrid&w=740&q=80`
- Local asset: `assets/studio_infinity_bg.jpg` — `740×740`, SHA-256 `6bc22f991e33b0b0fa642d71030c97d417e259c1ba4947e4ff953bd1cc64c49`
- Fitting: portrait/square output frames use aspect-preserving center **cover crop** of the reference (`cover_crop_reference`); landscape frames use full reference resize. The fitted background is cached per job as `studio_fixed_bg.png`.
- Output pixels outside the person are bit-identical to the fitted reference (plus floor shadow when applicable).

### What the stage does
1. **Person segmentation** — BiRefNet_lite ONNX (`models/birefnet/onnx/model.onnx`, ONNX Runtime `CPUExecutionProvider`) with horizontal-flip test-time augmentation (average of original + mirrored probability maps), resized bilinearly to output W×H. Result cached as `studio_birefnet_mask.png` / `studio_cutout.png`.
   - Fallback chain if BiRefNet is unavailable/fails or produces a degenerate matte: SCHP mask (`02_schp_segmentation.png`) → border-color fallback. If the person matte covers `< 0.2%` of the frame the stage fails explicitly instead of emitting a background-only image.
2. **Matte cleanup** (`refine_person_alpha`) — drops tiny detached foreground specks; fills only tiny compact enclosed pinholes; preserves real gaps (arm/torso) and soft anti-aliased edge probabilities.
3. **Edge color decontamination** (`decontaminate_edges`) — for the semi-transparent silhouette band only, estimates the local old background `B` and opaque foreground neighbors, un-premultiplies `F = (I − (1−a)B) / a` where confidence is high and otherwise extends nearby opaque foreground colors. Opaque interior pixels are untouched, so no old-background halo/bleed survives.
4. **Lighting match** — subtle neutral studio lighting (`natural` preset equivalent: intensity 35, front softbox + left/right fill, no rim, color temp +4) applied only to the person.
5. **Floor contact shadow** — built from the real bottom silhouette footprint (`_contact_shadow_map`): tight contact occlusion under the soles + wider soft ambient pool shifted slightly to the right for a key light from upper-left. **Automatically skipped** (`skipped_subject_touches_bottom_edge`) when the subject is cropped by the bottom frame edge (no floor contact visible).
6. **Composite** — alpha-composite over the fitted reference studio background; result is opaque **RGB PNG** at the exact input resolution/aspect ratio (no alpha channel, no resize).

### Job output files

| File | Written by | Description |
|---|---|---|
| `08_final_enhanced.png` | OpenCV-Enhance | Pre-studio OpenCV polish (unchanged, original background) |
| `08_final_enhanced_orig_bg.png` | Studio-Background | Untouched pre-studio copy used as base for one-click lighting presets / before-after |
| `09_studio_final.png` | Studio-Background | **Tracked stage output & final job result** (`results.result_path = outputs/<jobId>/09_studio_final.png`) |
| `studio_final.png` | Studio-Background | Byte-identical mirror of `09_studio_final.png` (used by `/api/studio/*` routes and `stage=studio` download) |
| `studio_birefnet_mask.png`, `studio_cutout.png`, `studio_fixed_bg.png` | Studio engine | Cached matte, RGBA cutout, fitted studio background — reused by lighting presets/relight (<1s, no BiRefNet rerun) |

### Tracking, SSE & error handling
- While stage 9 is running, `POST /api/webhooks/tryon-progress` receives `model: "Studio-Background"`, `status: "running"`; on success `status: "completed"`, `outputPath: "outputs/<jobId>/09_studio_final.png"`. Then `POST /api/webhooks/tryon-completed` reports `resultPath: "outputs/<jobId>/09_studio_final.png"`.
- SSE `stage_update` delivers the live stage row; the **Final High-Quality Try-On** box shows a spinner banner (`Processing Studio Background…`) while `Studio-Background` is `running` (class `.studio-bg-loading`).
- Failure (missing input/reference asset, empty matte, resolution/mode mismatch, script crash): stage row → `failed`, remaining stages → `skipped`, `job_failed` webhook with `failedModel: "Studio-Background"`, job status `failed`; logs in `logs/<jobId>.log` and `logs/metrics_studio_background.json`.
- **Legacy job backfill**: on Node startup (`initDatabase` in `db.js`), any job missing a `PIPELINE_MODELS` row gets an `INSERT OR IGNORE` row. Historical completed jobs with `studio_final.png` → `completed` with that path; completed jobs without it → `skipped` ("Legacy job completed before automatic studio background stage was enabled."); failed jobs → `skipped`; queued/active jobs → `waiting`.

### Studio lighting endpoints (unchanged, reused cached stage outputs)
- `GET /api/studio/config`
- `POST /api/studio/relight`, `POST /api/studio/relight/reset`
- `POST /api/studio/apply-lighting-preset`, `POST /api/studio/apply-fixed-background`, `POST /api/studio/update-lighting`, `POST /api/studio/update-shadow`, `POST /api/studio/render-final`
- `POST /api/relight` (multipart `image` + `person_mask` or `jobId` + `lighting_preset`) — see next section
- `GET /api/studio/relight/status/:jobId`, `GET /api/studio/relight/result/:jobId/:presetName`

One-click presets always restart from `08_final_enhanced_orig_bg.png` and the cached mask; they write `studio_final.png` / `studio_enhanced.png` for live preview and never regenerate the person/garment.

---

## IC-Light Lighting Effects System (`POST /api/relight`)

Official IC-Light (`https://github.com/lllyasviel/IC-Light`, weights `models/ic_light/iclight_sd15_fc.safetensors`, SD1.5 base `stablediffusionapi/realistic-vision-v51`) relights a completed try-on job or an uploaded image.

### Behaviour (latest: backdrop lighting changes, person colour never changes)
- **The studio backdrop visibly changes per preset** — each of the 7 presets lights the person-free studio backdrop with its own ambience/colour: tint, brightness, vertical light ramp, screen-blended key/fill glows, corner vignette, and for **Rim Light** a soft backlight halo around the person silhouette derived from the blurred matte. Only the backdrop layer is transformed; the reference infinity-studio geometry/position is kept.
- **Person colours are preserved** — IC-Light runs on the person only (neutral-gray canvas outside the matte, background never enters diffusion) and contributes **only a low-frequency luminance gain** (alpha-normalized frequency separation). Hue, saturation, skin tone, garment colours/prints/logos/textures, face and hair come 100% from the original foreground; the same scalar gain is applied to R, G and B. `person_colors_preserved` is `true`, `meanFgChromaDiff` is ≈ 0.3–0.6 (0–255 scale).
- **Intensity 0–100%** scales both the person luminance gain and the backdrop lighting look. `0%` reproduces the untouched original white-studio image exactly; `100%` applies the full preset look.
- **Reset** (`POST /api/studio/relight/reset`) restores the original white infinity-studio result.
- Supersedes the earlier "bit-exact immutable background" behaviour: as of the user's latest instruction ("background change karna hai naki person ka colour"), the backdrop is intentionally relit per preset while the person stays colour-accurate.

### Exactly 7 presets (`lighting_preset` value → label)

| Value | Label | Backdrop look |
|---|---|---|
| `natural` | Natural Light | Soft neutral daylight, gently lit upper-centre, soft falloff |
| `softbox` | Softbox Light | Even bright frontal softbox glow, clean white falloff |
| `bright` | Bright Studio | High-key bright white studio, strong centre glow, minimal corners |
| `cinematic` | Cinematic Light | Dark steel-blue backdrop, warm key light from left, cool fill right, deep vignette |
| `warm` | Warm Golden Light | Warm golden-cream backdrop with golden key glow from left, amber corners |
| `cool` | Cool Light | Cool icy-blue backdrop with cyan-white glow from right, blue corners |
| `rim` | Rim Light | Mid-dark blue-grey backdrop with bright white backlight halo around the person silhouette |

`dramatic` is accepted as a backward-compatible alias of `cinematic`.

### Pipeline
`Leffa Virtual Try-On → Background Replacement (Stage 9) → Save Original Studio Base (studio_base_fixed_bg.png) → Reuse Cached BiRefNet Matte (studio_birefnet_mask.png) → Foreground-Only IC-Light Diffusion (luminance-only transfer) → Preset Backdrop Lighting (person-free studio layer studio_immutable_bg.png) → Edge-Refined Alpha Composite → studio_final.png + 09_studio_final.png`

- **Model:** official IC-Light-FC offset merged into SD1.5 UNet (`conv_in` expanded to 8 channels), fp16 on CUDA/GTX 1650 4GB with a FP32-compute Conv2d workaround (cuDNN 9.1 fp16 convolution kernels produced NaN on Turing; 98 UNet conv layers compute in fp32 then cast back, other ops stay fp16). Merged UNet is cached on disk at `models/ic_light/merged_unet_fp16/` (loads in ~1.2–1.6 s); VAE runs fp32 for stability. CPU fp32 fallback on CUDA OOM.
- **No background in diffusion:** the conditioning canvas is `127 + (src − 127) * alpha` (flat neutral gray outside the person matte); `decontaminate_edges` removes old-background fringe before conditioning.
- **Person relight:** `lum_gain = (L(blur(relit)) + 8) / (L(blur(orig)) + 8)`, clamped to preset `gain_range`, applied in log space with `blend_alpha` (0.20–0.34), then `out = orig + (gain_eff − 1) * low_orig` (high-frequency detail untouched, no colour tint).
- **Backdrop relight:** `_apply_preset_background_lighting()` on the cached person-free studio layer (which already includes the stage-9 floor shadow): multiplicative tint/gain/vertical ramp → screen-blended radial glows → vignette → optional blurred-matte halo (Rim), blended from the untouched backdrop by `intensity / 100`.
- **Composite:** `alpha ≥ 0.99` pixels are exactly the blended foreground, `alpha < 0.01` pixels are exactly the styled backdrop, only the thin matte band is alpha-blended (no halos/fringes).
- **Caching:** raw IC-Light diffusion output is cached per job+preset as `outputs/<jobId>/relight/<preset>_iclight_raw.png` + `.json` (validated by base fingerprint, `algoVersion=3`, diffusion signature). Backdrop lighting, luminance blend and intensity are applied at composite time without a GPU re-run, so changing the intensity slider after a preset is computed takes ~2–3 s. First run of a preset on GTX 1650 4GB takes ~80–100 s.
- **Job outputs:**
  - `outputs/<jobId>/studio_base_fixed_bg.png` — untouched original white-studio base (Before/Reset), never overwritten by presets
  - `outputs/<jobId>/relight/<preset>_light_output.png` — preset result
  - `outputs/<jobId>/relight/<preset>_bg_styled.png` — the preset-lit backdrop alone (debug/evidence)
  - `outputs/<jobId>/studio_final.png` and `09_studio_final.png` — updated to the latest applied preset (Reset restores the base)
  - `outputs/<jobId>/relight/relight_state.json` — persisted applied preset, intensity and metrics

### `POST /api/relight` — Multipart upload mode
Request `multipart/form-data`:
- `image` (required): RGB/RGBA photo
- `person_mask` (required): grayscale mask, person = white (resized to the image; refined with `refine_person_alpha`)
- `lighting_preset` (optional, default `natural`): one of the 7 preset values (`presetName`/`preset` also accepted)
- `intensity` (optional, default `100`): number 0–100

Response `200` (fields at top level; file saved at `/outputs/relight_uploads/<preset>_<intensity>_<sha1>_relighted.png`):
```json
{
  "success": true,
  "relighted_image": "/outputs/relight_uploads/warm_100_ab12cd34ef56_relighted.png",
  "imageUrl": "/outputs/relight_uploads/warm_100_ab12cd34ef56_relighted.png",
  "lighting_preset": "warm",
  "presetName": "warm",
  "presetLabel": "Warm Golden Light",
  "intensity": 100.0,
  "original_background_preserved": false,
  "background_changed": true,
  "background_lighting_applied": true,
  "background_max_pixel_diff": 150,
  "background_mean_pixel_diff": 47.03,
  "meanFgColorDiff": 3.21,
  "meanFgChromaDiff": 0.34,
  "person_colors_preserved": true,
  "engine": "ic_light_sd15_fc",
  "device": "cuda",
  "cached": false,
  "resolution": "1536x2048",
  "processing_time_sec": 84.2,
  "output_path": "D:\\123\\AI-Virtual-Try-On\\outputs\\relight_uploads\\..."
}
```
- `original_background_preserved` is `true` only when background pixels are bit-exact unchanged (intensity `0`, where the output equals the uploaded image).
- `background_max_pixel_diff` / `background_mean_pixel_diff` measure the backdrop change on pure-background pixels (`alpha < 0.01`); `meanFgColorDiff` is mean per-channel change inside the person (`alpha > 0.5`, luminance only); `meanFgChromaDiff` is the mean normalized-chroma difference of the person on a 0–255 scale (≈0.3–0.6 → colours preserved). `person_colors_preserved` is `chroma_diff < 2.0`.

### `POST /api/relight` — JSON job mode
Request `application/json`:
```json
{ "jobId": "TRYON-1048", "lighting_preset": "warm", "intensity": 100 }
```
- `presetName` is accepted instead of `lighting_preset`; `forceRerun: true` bypasses the raw IC-Light cache.
- Response `200`: the persisted state plus `success`, `status`, `fixedBackgroundHex`, `updatesFinalOutput`, `processing_time_sec`, `jobId`, `lighting_preset`, `backgroundImageUrl` (preset-lit backdrop URL), `baseImageUrl` (`/outputs/<jobId>/studio_base_fixed_bg.png`), `finalOutputUrl` (`/outputs/<jobId>/09_studio_final.png`), `imageUrl`/`relighted_image` (`/outputs/<jobId>/relight/<preset>_light_output.png`), and the same metrics as multipart mode. It also updates `studio_final.png` and `09_studio_final.png`.
- Node gateway: `POST http://127.0.0.1:4000/api/relight` proxies both multipart and JSON modes to Python with a 600 s timeout (same contract).

### Related endpoints & errors
- `GET /api/studio/relight/status/{jobId}` — engine/preset metadata (`presets`, `presetLabels`, `backgroundProtection`, `personColorProtection`), `baseImageUrl`, `applied` (persisted state or `null`), live `job` status.
- `GET /api/studio/relight/result/{jobId}/{presetName}` — returns the cached result URL for a preset.
- `POST /api/studio/relight/reset` body `{ "jobId": "..." }` — restores `studio_base_fixed_bg.png` to `studio_final.png` / `09_studio_final.png`, clears applied preset (`presetName: "reset"`).
- `POST /api/studio/relight` body `{ "jobId", "presetName" | "lighting_preset", "intensity", "forceRerun" }` — job-mode alias on the `/api/studio` router.
- `400`: unknown `lighting_preset`, non-numeric or out-of-range `intensity` (must be 0–100), missing `image`/`person_mask`, empty/undecodable files, empty mask, image < 8×8. `404`: unknown job or missing preset result. `500`: inference/runtime failure. With ~4 GB VRAM, avoid running relight concurrently with a Leffa try-on job (both share the global GPU lock).

---

## Frontend (`frontend/src/App.jsx` — restored single-page dashboard)

> The STYLE AI merged UI was removed on 2026-12-24 at user request; its archive is in `backups/style-ai-ui-removed-20261224-124550/frontend/` (original source at `<workspace>4\STYLE-AI-Frontend`). The dashboard below is the active UI.

- **Inputs**: multi-select person/clothing uploads, automatic garment category detection, batch pairing preview.
- **Sequential AI Pipeline**: 9 stage cards from `STAGE_META` (`YOLOv8`, `DWPose`, `SCHP`, `DensePose`, `Leffa`, `Real-ESRGAN`, `GFPGAN`, `OpenCV-Enhance`, `Studio-Background - White Infinity Studio`); progress bar and `completedStagesCount / 9`; live SSE `snapshot` / `stage_update` / `job_completed` / `job_failed`; intermediate previews and the Inspector panel.
- **Final preview**: `finalResultUrl` prefers `artifacts.opencv_final` (09 studio when complete), then the running stage's `output_path` (`Studio-Background` → `09_studio_final.png`, falling back to `OpenCV-Enhance` → `08_final_enhanced.png` while stage 9 runs), then `result.result_path`.
- **Studio background loading indicator**: while `executionMap['Studio-Background'].status === 'running'` a spinner banner (`Processing Studio Background…`) is rendered above the final preview (styles `.studio-bg-loading`, `.studio-spinner`, `@keyframes studio-spin` in `frontend/src/index.css`).
- **Downloads**: Original AI Result (05), Real-ESRGAN (06), Final High-Quality Result (09 Studio) → `?stage=final`.
- **Image Quality Comparison Pipeline**: 6-card gallery (Original Person, Original Clothing, Leffa 05, Real-ESRGAN 06, GFPGAN 07, Final Output 09 Studio) + `quality_report` metrics table + Before/After slider.
- **AI Studio — Auto Background Replacement + IC-Light Lighting Effects** section: white curved infinity studio status pill, Before (original white studio) / After (preset) previews, intensity slider (0–100%, debounced ~2–3 s cached re-composite), 7 preset buttons (`Natural Light`, `Softbox Light`, `Bright Studio`, `Cinematic Light`, `Warm Golden Light`, `Cool Light`, `Rim Light`), Reset Lighting, Download Final Image, and a status line showing "Backdrop relit (Δ …) · Person colours preserved" with `Person colours: preserved (chroma Δ …)`. The section restores the job's persisted `relight_state.json` on job selection (`GET /api/studio/relight/status/:jobId`) and cache-busts image URLs after each apply.

### Node.js endpoints added for STYLE AI (kept, currently unused by the restored dashboard)

| Method & Path | Description |
|---------------|-------------|
| `GET /api/body-photos/health` | Health for the three-photo capture store |
| `POST /api/body-photos/save` | Multipart `frontPhoto`, `rightPhoto`, `leftPhoto`, `consent=true`; stores files under `uploads/body-photos/<photoSetId>/` and returns `{ photoSetId, views: { front, right, left }, capturedAt }`. Missing consent → `400`. |
| `DELETE /api/body-photos/:id` | Removes a saved photo set |
| `GET /api/body-photos/files/:id/:file` | Static serving of the saved photos |
| `GET /api/avatar/health` | `{ ok, service: 'node-backend-avatar', mode, externalProviderConfigured }` |
| `POST /api/avatar/:id/customize` | Persists `{ measurements, skinToneHex }` for a captured photo set to `uploads/avatars/<id>.json` |
| `DELETE /api/avatar/:id/photos` | Deletes the uploaded photos of a personal avatar |
| `DELETE /api/avatar/:id` | Deletes the saved avatar record |

> Honesty note: the three-photo capture flow stores real photos and calibrates the fit profile; it does not reconstruct a photorealistic 3D body scan.

### Design-system notes

- The active dashboard styles live in `frontend/src/index.css` (dark `--bg: #0b0f19` theme, indigo accent `#6366f1`, CSS variables `--surface`, `--border`, `--text`, etc.).
- The STYLE AI design system files (`frontend/src/styles/tokens.css`, `frontend/src/components/AiTryOnStudio.css`) were archived with the removed UI and are not part of the active frontend.
- Backups: `backups/pre-ui-merge-20261223-204626/`, `backups/style-ai-ui-removed-20261224-124550/` (`backups/LATEST.txt`).
