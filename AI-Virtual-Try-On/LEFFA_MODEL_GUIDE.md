# Leffa Model Guide

## Architecture Overview
Leffa uses two SD 1.5 UNets (`ReferenceUNet` and `GenerativeUNet`) plus an `AutoencoderKL` VAE and `DDPMScheduler` (`rescale_betas_zero_snr=False`). Unlike SDXL try-on pipelines, it requires **no text encoder and no CLIP image encoder**.

## Checkpoint Mapping
| Garment Category | `model_type` | Checkpoint File | DensePose Input |
| --- | --- | --- | --- |
| `upper_body` | `viton_hd` | `models/leffa/virtual_tryon.pth` | Black-background DensePose segmentation (`04_densepose_seg_black.png`) |
| `lower_body` | `dress_code` | `models/leffa/virtual_tryon_dc.pth` | DensePose segmentation |
| `dresses` | `dress_code` | `models/leffa/virtual_tryon_dc.pth` | DensePose segmentation |

## Existing Pipeline Integration
1. **YOLOv8 (`run_yolo.py`)** — Person detection (`01_yolo_detection.jpg`)
2. **SCHP (`run_schp.py`)** — 20-class LIP human body segmentation (`02_schp_segmentation.png`)
3. **DWPose (`run_dwpose.py`)** — 18-keypoint body pose estimation (`03_dwpose_keypoints.json`)
4. **DensePose (`run_densepose.py`)** — Saves both `04_densepose_map.png` (visualization) and `04_densepose_seg_black.png` (exact Leffa black-background input)
5. **Leffa (`run_leffa.py`)** — Virtual try-on (`05_final_tryon.png`)
6. **Real-ESRGAN (`run_realesrgan.py`)** — x2 tiled FP16 enhancement (`06_realesrgan_enhanced.png`)
7. **GFPGAN (`run_gfpgan.py`)** — Conditional face restoration (`07_gfpgan_face_restored.png` or `SKIPPED`)
8. **OpenCV-Enhance (`run_opencv_enhance.py`)** — Conservative finish & `quality_report.json` (`08_final_enhanced.png`)

## Module Responsibilities (`backend-python/app/models/leffa/`)
- **`config.py`**: Paths, supported garment categories, aliases, and env-configurable inference parameters.
- **`loader.py`**: Lazy singleton model loader (`load_leffa_model`), automatic checkpoint verification/download, FP32 VAE wrapper for GTX 16xx safety, single-variant caching, and `unload_leffa_model()`.
- **`preprocessing.py`**: Validates RGB inputs, builds category-aware agnostic masks from Stage 2 (SCHP) + Stage 3 (DWPose) with full collar removal and hand/face/pants protection, pads to aspect ratio, and calls official `LeffaTransform`.
- **`inference.py`**: Runs `LeffaInference` / `LeffaPipeline`, measures time & peak GPU memory, handles CUDA OOM (`576x768` -> `384x512` -> CPU fallback), and releases GPU memory when `unload_after=True`.
- **`postprocessing.py`**: Validates non-blank RGB output, unpads back to original person dimensions, softly composites masked region onto original crisp image, and writes PNG output.
