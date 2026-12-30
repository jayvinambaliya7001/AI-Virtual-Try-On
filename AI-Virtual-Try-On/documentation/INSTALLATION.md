# AI Virtual Try-On System — Local Installation & Hardware Guide

## Verified Hardware Profile (Inspected Locally)
- **GPU:** NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing `sm_75`, Driver 581.83, CUDA 13.0)
- **CPU:** 12 logical cores (Intel x64)
- **System RAM:** 7.84 GB (~8 GB)
- **OS:** Windows 11 (64-bit)
- **Disk:** `C:` ~154 GB free (SSD), `D:` ~814 GB free (HDD)

> **4 GB VRAM & 8 GB RAM Optimization Summary:**
> - All 5 AI models execute **strictly sequentially** inside a global execution lock and release memory via `clear_gpu_memory()` (`gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`).
> - Because `yisol/IDM-VTON` checkpoints total >20 GB FP32 (`unet` 11.14 GB `.bin` + `unet_encoder` 9.56 GB `.safetensors` + `text_encoder_2` 2.59 GB + `image_encoder` 2.35 GB), loading them in standard FP16 (`~13.5 GB`) exceeds 7.84 GB host RAM and 4 GB VRAM.
> - `app/models/idm_vton.py` streams `unet` and `unet_encoder` into a compact hybrid Q4/INT8 `.safetensors` cache (`unet_hybrid_q.safetensors` 1.63 GB + `garm_hybrid_q.safetensors` 1.42 GB), pins `900 MB` UNet + `350 MB` GarmentNet in CUDA VRAM and `850 MB + 900 MB` in host RAM, and executes `vae.decode` in `torch.float32` (tiled) to avoid Turing GTX 16xx FP16 VAE NaN overflow.

---

## 1. Core System Prerequisites (Windows)
1. **Python 3.11.9** (installed via `py install 3.11`)
2. **Node.js LTS v26.15.1** (installed via `winget install -e --id OpenJS.NodeJS.LTS`)
3. **Git 2.56.1** (installed via `winget install -e --id Git.Git`)

---

## 2. Python Virtual Environment & Verified Dependencies
```powershell
cd <project-root>/backend-python
& "$env:LOCALAPPDATA\Python\pythoncore-3.11-64\python.exe" -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip

# PyTorch 2.5.1 + CUDA 12.4
.\venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# Base FastAPI + YOLOv8 + OpenCV
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Phase 3 (DWPose ONNX Runtime GPU)
.\venv\Scripts\python.exe -m pip install onnxruntime-gpu==1.20.2

# Phase 4 (DensePose via prebuilt Windows Detectron2 wheel — no MSVC needed)
.\venv\Scripts\python.exe -m pip install --find-links https://miropsota.github.io/torch_packages_builder/detectron2/ "detectron2==0.6+fd27788pt2.5.1cu124" fvcore iopath omegaconf yacs cloudpickle av pycocotools

# Phase 5 (IDM-VTON Diffusion Pipeline)
.\venv\Scripts\python.exe -m pip install diffusers==0.25.0 transformers==4.36.2 accelerate==0.25.0 einops==0.7.0 huggingface_hub==0.23.5 safetensors==0.4.5
```

### Official Model Repositories Cloned (`backend-python/repos/`)
- **SCHP:** `https://github.com/GoGoDuck912/Self-Correction-Human-Parsing.git` -> `repos/schp` (pure-PyTorch `ABN` shim avoids C++/MSVC JIT compilation of `inplace_abn`)
- **DWPose:** `https://github.com/IDEA-Research/DWPose.git` -> `repos/dwpose`
- **DensePose:** `https://github.com/facebookresearch/detectron2.git` -> `repos/detectron2`
- **IDM-VTON:** `https://github.com/yisol/IDM-VTON.git` -> `repos/idm_vton`

---

## 3. Model Weights Storage (`models/`)
- **YOLOv8:** `models/yolo/yolov8n.pt` (official Ultralytics release)
- **SCHP:** `models/schp/exp-schp-201908261155-lip.pth` (official LIP 20-class checkpoint)
- **DWPose:** `models/dwpose/yolox_l.onnx` & `dw-ll_ucoco_384.onnx` (`yzd-v/DWPose`)
- **DensePose:** `models/densepose/model_final_162be9.pkl` (DensePose R-50 FPN s1x)
- **IDM-VTON:** `models/idm_vton/` (`yisol/IDM-VTON` Hugging Face snapshot + `_fp16_cache/` + `_quant_cache/`)

To pre-build IDM-VTON caches once after downloading weights:
```powershell
cd <project-root>/backend-python
.\venv\Scripts\python.exe scripts\prepare_idm_vton_fp16.py
.\venv\Scripts\python.exe scripts\build_idm_vton_quant.py
```

---

## 4. Node.js & React Frontend Setup
```powershell
cd <project-root>/backend-node
npm install

cd <project-root>/frontend
npm install
```

SQLite database (`database/tryon.db`) initializes automatically on Node.js startup using Node's built-in `node:sqlite` (`DatabaseSync`).

---

## 5. Execution Commands

### All-in-One Launcher
Double-click or run `<project-root>/start.bat`.

### Individual Services
1. **Python FastAPI AI Backend (port 8000):**
   ```powershell
   cd <project-root>/backend-python
   .\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Node.js Express Backend (port 4000):**
   ```powershell
   cd <project-root>/backend-node
   node src/index.js
   ```
3. **React Vite Frontend (port 5173):**
   ```powershell
   cd <project-root>/frontend
   npm run dev
   ```
