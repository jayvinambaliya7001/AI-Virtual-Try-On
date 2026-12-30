# Leffa Setup Guide

This project uses the official **Leffa** pretrained Virtual Try-On model (replacing IDM-VTON) while preserving YOLOv8, SCHP, DWPose, DensePose, Real-ESRGAN, GFPGAN (conditional), and OpenCV final enhancement.

## Official Sources
- **GitHub Repository:** https://github.com/franciszzj/Leffa (MIT License)
- **Pretrained Checkpoints:** https://huggingface.co/franciszzj/Leffa

## Directory Layout
```text
AI-Virtual-Try-On/
├── backend-python/
│   ├── repos/leffa/                  # Official cloned repository
│   └── app/models/leffa/             # Modular adapter package
│       ├── __init__.py
│       ├── config.py
│       ├── loader.py
│       ├── preprocessing.py
│       ├── inference.py
│       └── postprocessing.py
├── models/leffa/                     # Official HF pretrained checkpoints
│   ├── stable-diffusion-inpainting/  # scheduler/unet/vae JSON configs
│   ├── virtual_tryon.pth             # VITON-HD (upper_body)
│   └── virtual_tryon_dc.pth          # DressCode (lower_body, dresses)
├── outputs/
│   ├── leffa/                        # Direct FastAPI Leffa try-on outputs
│   └── enhanced/                     # Optional enhanced outputs
└── scripts/
    └── run_leffa.py                  # Standalone sequential stage script
```

## Installation (Windows Local PC)
Using the project's existing CUDA Python virtual environment (`backend-python/venv`):

```powershell
# 1. Clone official Leffa repository
git clone --depth 1 https://github.com/franciszzj/Leffa.git backend-python/repos/leffa

# 2. Verify dependencies (PyTorch CUDA, diffusers, transformers, accelerate, einops, huggingface_hub)
.\backend-python\venv\Scripts\python.exe -m pip list

# 3. Download ONLY virtual try-on checkpoints (skips pose_transfer & SDXL weights)
.\backend-python\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='franciszzj/Leffa', local_dir='models/leffa', allow_patterns=['stable-diffusion-inpainting/*', 'virtual_tryon.pth', 'virtual_tryon_dc.pth'])"
```

## Environment Variables (Optional)
| Variable | Default | Description |
| --- | --- | --- |
| `LEFFA_DEVICE` | `auto` | `auto`, `cuda`, `cuda:0`, or `cpu` (supports Colab T4/L4/A100) |
| `LEFFA_WIDTH` | `576` | Inference width (`768` recommended on >=12GB GPUs) |
| `LEFFA_HEIGHT` | `768` | Inference height (`1024` recommended on >=12GB GPUs) |
| `LEFFA_STEPS` | `25` | DDPM denoising steps |
| `LEFFA_GUIDANCE_SCALE` | `2.5` | Classifier-free guidance scale |
| `LEFFA_REF_ACCELERATION` | `true` | Cache Reference UNet features once for faster inference |
| `LEFFA_REPAINT` | `true` | Blend original person pixels outside the garment mask |

## Hardware & Troubleshooting (4 GB VRAM)
- Leffa virtual try-on is **SD 1.5 based** (`stable-diffusion-inpainting`), making it far smaller and faster than SDXL-based try-on models.
- On GTX 16xx GPUs (`sm_75`), `loader.py` automatically runs `unet` & `unet_encoder` in `float16` while keeping `vae` in `float32` (with slicing/tiling) to prevent FP16 NaN overflow.
- If CUDA OOM occurs at `576x768`, `inference.py` automatically retries at `384x512` with `ref_acceleration=True`, and falls back to CPU if needed.
- On Google Colab (T4/L4/A100), set `LEFFA_WIDTH=768`, `LEFFA_HEIGHT=1024`, `LEFFA_STEPS=30`, `LEFFA_DEVICE=cuda`.
