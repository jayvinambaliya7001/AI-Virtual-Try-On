# Leffa Integration — Testing Report

**Date:** 2026-12-24 (initial Leffa report 2026-12-19; sections below updated with Stage 9 Studio Background + IC-Light Lighting Effects results)  
**Project Root:** `<project-root>/`  
**Primary Virtual Try-On Model:** Official [Leffa](https://github.com/franciszzj/Leffa) (`franciszzj/Leffa`, MIT License)  
**Hardware Tested:** NVIDIA GeForce GTX 1650 (`4095.69 MB` VRAM, ~`3290.75 MB` free idle), Windows, Python 3.11 venv (`torch 2.5.1+cu124`, `torchvision 0.20.1+cu124`, `diffusers 0.25.0`, `transformers 4.36.2`, `accelerate 0.25.0`)

---

## Stack Reality Note

The existing workspace at `<project-root>/` uses:
- **Python FastAPI** (`backend-python/`)
- **Node.js Express + SQLite** (`backend-node/`)
- **React + Vite** (`frontend/`)

No ASP.NET Core project (`.csproj`, `.sln`, `.cs`) and no `PIXIE`/`SMPL-X` module exist in this workspace, so Leffa was integrated directly into the real FastAPI + Node.js + React stack without creating unused C# stubs.

---

## Compatibility Fixes Applied

Because `detectron2`, `transformers==4.36.2`, and `accelerate==0.25.0` share `backend-python/venv` with `diffusers==0.25.0`, we kept the cloned official repo (`backend-python/repos/leffa/`) unmodified and added an in-memory runtime shim `_ensure_diffusers_compat_shim()` in `backend-python/app/models/leffa/loader.py`:
- Aliases `diffusers.models.embeddings.GLIGENTextBoundingboxProjection` → `PositionNet`
- Registers `diffusers.models.transformers.dual_transformer_2d.DualTransformer2DModel` → `diffusers.models.dual_transformer_2d.DualTransformer2DModel`

For low-RAM / 4 GB VRAM execution, `loader.py` uses:
1. Streaming `.pth` → FP16 `.safetensors` cache (`models/leffa/_fp16_cache/virtual_tryon_fp16.safetensors`, `1620` tensors, converted once)
2. Zero-mmap seek-based submodule loading
3. Sequential CUDA residency (`VAE FP32` ↔ `unet_encoder FP16` ↔ `unet FP16`) with `ref_acceleration=True`

---

## Measured Test Results

| Test | Description | Status | Key Measured Output |
|------|-------------|--------|---------------------|
| **TEST 1** | Load official Leffa pretrained model (`virtual_tryon_fp16.safetensors`) | **PASS** | `248` VAE FP32 tensors, `686` `unet_encoder` FP16 tensors, `686` `unet` FP16 tensors loaded cleanly on `cuda` |
| **TEST 2** | Person image input | **PASS** | `uploads/person-1797659450653-414501.webp` (`600x900`) + preprocessed SCHP/DWPose/DensePose in `outputs/TRYON-1009/` |
| **TEST 3** | Garment image input | **PASS** | `uploads/clothing-1797659450655-482166.jpg` (`upper_body`, sky-blue crew-neck T-shirt) |
| **TEST 4** | Leffa inference (`576x768`, 25 steps, `ref_acceleration=True`, `repaint=True`) | **PASS** | **Device:** `cuda` \| **Time:** `424.494s` (`4m44s` denoising, `11.2s/it`) \| **Peak VRAM:** `2134.0 MB` reserved (`2009.32 MB` allocated) — zero OOM! |
| **TEST 5** | Save & visually verify generated image | **PASS** | `outputs/leffa/test_leffa_tryon.png` (`600x900`, `RGB`, `192.78 KB`) — accurate sky-blue color, clean collar, natural hands/arms, preserved identity/pants/shoes |
| **TEST 6** | Real-ESRGAN enhancement (`RealESRGAN_x2plus.pth`, FP16, `tile=256`) | **PASS** | `outputs/enhanced/06_realesrgan_enhanced.png` (`1200x1800`, `RGB`, `654.29 KB`) \| **Time:** `98.606s` \| **Peak VRAM:** `416.0 MB` reserved (`209.61 MB` allocated) |
| **TEST 7** | FastAPI endpoints (`http://127.0.0.1:8000`) | **PASS** | `/health` (`200`, `tryon_model=Leffa`, CUDA GTX 1650), `/api/tryon/leffa/status` (`200`, `status=Ready`), `GET /api/tryon/leffa/result/test_leffa_tryon.png` (`200`, `image/png`, `197411` bytes) |
| **TEST 8** | Backend integration (`Node.js Express` proxy at `http://127.0.0.1:4000`) | **PASS** (adapted; no ASP.NET Core in project) | `/api/health` (`200`, `service=node-backend`, `tryon_model=Leffa`), `/api/tryon/leffa/status` (`200`, proxied to FastAPI) |
| **TEST 9** | Frontend build & dev server (`http://127.0.0.1:5173`) | **PASS** | `vite build` succeeded (`dist/assets/index-821TEFrX.js 302.68 kB`) and dev server returns `HTTP 200` |

> Note: `HEAD /api/tryon/leffa/result/test_leffa_tryon.png` returned `405 Method Not Allowed` because FastAPI registers the route for `GET` only; `GET` returned `200 OK` (`image/png`, `197411` bytes).

---

## Stage 9 — Automatic Studio Background Replacement (`Studio-Background`)

| Check | Result |
|---|---|
| Reference backdrop | `assets/studio_infinity_bg.jpg` (740×740 white curved infinity studio, sha256 `6BC22F991E33B0B0FA642D71030C97D417E259C1BAE4947E4FF953BD1CC64C49`) |
| Segmentation | BiRefNet matte, coverage `0.3326` on TRYON-1048, cached as `studio_birefnet_mask.png` |
| Pipeline position | 9th tracked stage after `OpenCV-Enhance`; persists 9 `model_executions` rows per job |
| Output resolution | Preserved (TRYON-1048 output `899x2048`); Leffa model/UI kept unchanged |
| Final result | `results.result_path = outputs/TRYON-1048/09_studio_final.png`; `studio_final.png` is its byte-identical mirror |

TRYON-1048 full-pipeline audit (fresh job, SQLite `database/tryon.db`):

| Stage | Status | Duration (s) | Output |
|---|---|---|---|
| YOLOv8 | completed | 56.1 | `01_yolo_detection.jpg` |
| DWPose | completed | 13.9 | `03_dwpose_skeleton.jpg` |
| SCHP | completed | 13.9 | `02_schp_segmentation.png` |
| DensePose | completed | 51.7 | `04_densepose_map.png` |
| Leffa | completed | 1805.9 | `05_final_tryon.png` |
| Real-ESRGAN | completed | 69.1 | `06_realesrgan_enhanced.png` |
| GFPGAN | skipped (face already clear: `laplacian_var=939.039`, `orig_diff_l1=6.388`) | 7.7 | — |
| OpenCV-Enhance | completed | 12.5 | `08_final_enhanced.png` |
| Studio-Background | completed | 110.7 | `09_studio_final.png` |

- Job `completed`, `completed_at = 2026-12-24T10:43:30Z`.
- `GET /api/tryon/job/TRYON-1048` `artifacts`: `leffa=05_final_tryon.png`, `realesrgan=06_realesrgan_enhanced.png`, `gfpgan=null`, `opencv_enhanced=08_final_enhanced.png`, `opencv_final=09_studio_final.png`, `studio=09_studio_final.png`.
- Downloads (`GET /api/tryon/download/TRYON-1048?stage=...`) all `200 image/png`: `final`/`studio` → current 09 studio output, `opencv_enhanced` → 08 pre-studio image (`2,439,567 B`), `leffa` → 05 raw try-on (`483,745 B`).

---

## IC-Light Lighting Effects System (`POST /api/relight`)

Official IC-Light (`iclight_sd15_fc.safetensors`, SD1.5 base `stablediffusionapi/realistic-vision-v51`) integrated with 7 presets (`Natural Light`, `Softbox Light`, `Bright Studio`, `Cinematic Light`, `Warm Golden Light`, `Cool Light`, `Rim Light`), intensity 0–100%, Before/After preview, Reset and multipart `/api/relight`.

**Behaviour (latest user requirement: "background change karna hai naki person ka colour"):** every preset visibly changes the studio **backdrop** lighting/ambience (warm golden, icy cool, dark cinematic, rim backlight halo, bright high-key, softbox, natural) while the **person keeps original colours** — IC-Light contributes only a low-frequency luminance gain to the foreground (hue, saturation, skin tone, garment colours/details stay original). `0%` restores the untouched original white studio; `100%` is the full preset look.

### Engine fixes verified on GTX 1650 4GB / cuDNN 9.1
- **FP16 NaN fix:** cuDNN fp16 convs produced NaN at `down_blocks.0.resnets.0.conv1`; `_make_fp16_convs_numerically_stable(unet)` runs all 98 UNet `Conv2d` layers in FP32 arithmetic and casts back to fp16 (only for fp16 inputs); all finite outputs verified.
- **Merged UNet cache:** `models/ic_light/merged_unet_fp16/` loads in ~1.2–1.6 s (`MERGED_CACHE_VERSION=2`); VAE runs fp32, UNet/text-encoder fp16; CPU fp32 fallback on OOM.
- **Caching:** raw IC-Light diffusion output cached per job+preset (`relight/<preset>_iclight_raw.png/.json`, `algoVersion=3`, `cacheKind=ic_light_raw_resized`, diffusion signature). Backdrop lighting, person luminance blend and intensity are applied at composite time without GPU.

### TRYON-1048 preset tests (JSON via Node :4000, fresh caches after `reset`)

| Preset | First-run wall (s) | Backdrop mean Δ (pure bg px) | Backdrop max Δ | Person mean Δ (luminance only) | Person chroma Δ | Person colours preserved |
|---|---|---|---|---|---|---|
| `natural` | 81.3 | 7.06 | 23 | 2.43 | 0.55 | true |
| `softbox` | 53.0 | 7.99 | 33 | 3.08 | 0.56 | true |
| `bright` | 74.1 | 5.96 | 53 | 2.97 | 0.55 | true |
| `cinematic` | 54.1 | 132.51 | 217 | 5.97 | 0.56 | true |
| `warm` | 51.8 | 48.14 | 157 | 3.15 | 0.59 | true |
| `cool` | 50.5 | 39.51 | 129 | 3.34 | 0.56 | true |
| `rim` | 54.1 | 121.53 | 209 | 6.21 | 0.56 | true |

All 7 runs: `background_changed=true`, `background_lighting_applied=true`, `original_background_preserved=false`, `person_colors_preserved=true`, `device=cuda`, `engine=ic_light_sd15_fc`.

### Cached intensity changes (warm preset, raw diffusion reused)

| Call | Wall (s) | Device | Backdrop mean Δ | Background changed | Person chroma Δ |
|---|---|---|---|---|---|
| reset (`POST /api/studio/relight/reset`) | 3.5 | — | 0 (original base) | false | 0 |
| warm 50% | 4.68 | cache | 24.07 | true | 0.59 |
| warm 100% | 3.95 | cache | 48.14 | true | 0.59 |
| warm 0% | 1.97 | skipped_intensity_zero | 0.0 | false | 0.0 (`original_background_preserved=true`) |
| warm 25% | 4.75 | cache | 12.02 | true | 0.42 |
| warm 100% (final state) | 3.91 | cache | 48.14 | true | 0.59 |

### Independent file-based audit (`outputs/TRYON-1048/relight/*_light_output.png` vs `studio_base_fixed_bg.png`, raw BiRefNet mask)

| Preset | BG mean Δ | BG max Δ | FG mean Δ | FG chroma Δ (0–255) | FG saturation Δ |
|---|---|---|---|---|---|
| `natural` | 7.05 | 23 | 1.79 | 0.31 | 1.26 |
| `softbox` | 7.99 | 33 | 2.44 | 0.32 | 1.10 |
| `bright` | 5.96 | 53 | 2.28 | 0.31 | 1.16 |
| `cinematic` | 132.51 | 217 | 6.10 | 0.42 | 1.55 |
| `warm` | 48.14 | 157 | 2.61 | 0.39 | 1.43 |
| `cool` | 39.51 | 129 | 2.75 | 0.37 | 1.32 |
| `rim` | 121.53 | 209 | 5.72 | 0.34 | 1.25 |

- `studio_final.png == 09_studio_final.png == relight/warm_light_output.png` (byte-identical) at final state warm 100%.
- Raw caches created: `natural|softbox|bright|cinematic|warm|cool|rim_iclight_raw.png` + `.json`; styled backdrops `*_bg_styled.png`; persisted `relight/relight_state.json`.
- Independent `bg_layer` preview on TRYON-1045 (1536×2048) verified the same 7 backdrop looks at 100% with chroma Δ 0.29–0.30 and 0% intensity exact (max diff ≤ 2 in the anti-aliased matte band only).
- **Superseded:** the earlier "bit-exact immutable background" requirement was replaced at the user's request; backdrop pixels now intentionally change per preset while the person's colours stay preserved.

### Multipart upload mode (`POST /api/relight`, TRYON-1045 base 1536×2048 + `studio_birefnet_mask.png`)

| Case | Endpoint | HTTP | Wall (s) | Result |
|---|---|---|---|---|
| cool 100% | Python :8000 direct | 200 | 95.89 | `bgChanged=true`, bgMeanΔ `38.11`, bgMaxΔ `122`, fgDiff `3.36`, chromaΔ `0.65`, `person_colors_preserved=true`; file `outputs/relight_uploads/cool_100_be6c06878f74_relighted.png` (`2,134,693 B`) |
| warm 100% | Node :4000 proxy | 200 | 80.97 | `bgChanged=true`, bgMeanΔ `47.03`, bgMaxΔ `150`, fgDiff `3.25`, chromaΔ `0.65`, `person_colors_preserved=true`; file `outputs/relight_uploads/warm_100_3b3fb82d88cd_relighted.png` |
| warm 0% | Python :8000 direct | 200 | 0.39 | `device=skipped_intensity_zero`, `original_background_preserved=true`, output max diff vs source = `0` (bit-exact original) |
| unknown preset `disco` | Python / Node | 400 | 0.01 / 0.06 | `Unsupported lighting_preset 'disco'. Valid presets: ['natural', 'softbox', 'bright', 'cinematic', 'warm', 'cool', 'rim']` |
| intensity `150` / `abc` | Python / Node | 400 | 0.03 / 0.05 | `intensity must be between 0 and 100.` / `intensity must be a number between 0 and 100.` |
| empty mask / bad image / bad mask / missing mask | Python / Node | 400 | 0.01–0.36 | clear validation errors (`person_mask is empty`, `Could not decode ...`, `Both 'image' and 'person_mask' files are required`) |

- Visual check of the multipart outputs: backdrop visibly cool-blue / warm-golden with glow, while the person's blue velvet top, hair and skin tone remain unchanged.
- TRYON-1045 stale pre-update `studio_final.png` was reset to `studio_base_fixed_bg.png` (both sha256 `F81CD90D801D…`, `1,876,645 B`; `relight/` caches removed) so no old-algorithm output remains in history.

---

## Saved Output Artifacts

- **Leffa Try-On Output:** `<project-root>/outputs\leffa\test_leffa_tryon.png` (`600x900`, `192.78 KB`)
- **Real-ESRGAN Enhanced Output:** `<project-root>/outputs\enhanced\06_realesrgan_enhanced.png` (`1200x1800`, `654.29 KB`)
- **Cached FP16 Safetensors Weights:** `<project-root>/models\leffa\_fp16_cache\virtual_tryon_fp16.safetensors`

---

## Running Services

- **Frontend (React + Vite):** `http://127.0.0.1:5173/`
- **Node.js Backend Proxy:** `http://127.0.0.1:4000/`
- **Python FastAPI AI Backend:** `http://127.0.0.1:8000/`

## Verification Command (CLI)

```powershell
<project-root>/backend-python\venv\Scripts\python.exe <project-root>/scripts\run_leffa.py --person <project-root>/uploads\person-1797659450653-414501.webp --cloth <project-root>/uploads\clothing-1797659450655-482166.jpg --category upper_body --output-dir <project-root>/outputs\TRYON-1009 --output-file <project-root>/outputs\leffa\test_leffa_tryon.png --width 576 --height 768 --steps 25
```
