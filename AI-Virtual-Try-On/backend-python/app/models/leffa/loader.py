"""Low-RAM / Low-VRAM singleton loader for official Leffa virtual try-on models.

Converts official 6.72 GB FP32 checkpoints sequentially (<150 MB RAM) to cached FP16
safetensors and orchestrates sequential CUDA residency on 4 GB VRAM GPUs:
  - VAE (FP32 for GTX 16xx safety): on CUDA only during encode/decode
  - unet_encoder (FP16): on CUDA only during reference pass (runs once if ref_acceleration=True)
  - unet (FP16): resident on CUDA during denoising (~1.6 GB FP16)
"""

from __future__ import annotations

import gc
import io
import json
import logging
import pickle
import struct
import sys
import threading
import types
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from app.model_manager import clear_gpu_memory, is_cuda_oom
from app.models.leffa.config import (
    DEFAULT_LEFFA_CONFIG,
    LEFFA_CHECKPOINTS,
    LEFFA_HF_REPO_ID,
    LEFFA_MODELS_DIR,
    LEFFA_REPO_DIR,
    LEFFA_SD15_CONFIG_DIR,
)

logger = logging.getLogger("tryon.models.leffa.loader")

_state_lock = threading.Lock()
_cached_inference: Any = None
_cached_model_type: Optional[str] = None
_cached_device: Optional[str] = None
_status_info: Dict[str, Any] = {
    "model_name": "Leffa",
    "status": "Ready",  # Ready | Loading | Processing | Completed | Failed
    "loaded": False,
    "model_type": None,
    "device": None,
    "error": None,
}


def set_leffa_status(status: str, error: Optional[str] = None, **extra: Any) -> None:
    with _state_lock:
        _status_info["status"] = status
        _status_info["error"] = error
        _status_info.update(extra)


def get_leffa_status() -> Dict[str, Any]:
    with _state_lock:
        return dict(_status_info)


def add_leffa_repo_to_syspath() -> None:
    if not LEFFA_REPO_DIR.exists():
        raise RuntimeError(
            f"Official Leffa repository not found at {LEFFA_REPO_DIR}. "
            "Clone https://github.com/franciszzj/Leffa into backend-python/repos/leffa."
        )
    repo_str = str(LEFFA_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _ensure_diffusers_compat_shim() -> None:
    """In-memory alias shim for diffusers 0.25.x without modifying the cloned Leffa repo.

    Leffa imports two symbols relocated/renamed in diffusers >= 0.26:
      - diffusers.models.embeddings.GLIGENTextBoundingboxProjection (was PositionNet)
      - diffusers.models.transformers.dual_transformer_2d.DualTransformer2DModel
        (was diffusers.models.dual_transformer_2d.DualTransformer2DModel)
    """
    import diffusers.models.embeddings as emb

    if not hasattr(emb, "GLIGENTextBoundingboxProjection") and hasattr(emb, "PositionNet"):
        emb.GLIGENTextBoundingboxProjection = emb.PositionNet

    if "diffusers.models.transformers.dual_transformer_2d" not in sys.modules:
        try:
            import diffusers.models.transformers.dual_transformer_2d  # noqa: F401
        except ModuleNotFoundError:
            import diffusers.models.dual_transformer_2d as legacy_dt

            pkg = sys.modules.get("diffusers.models.transformers")
            if pkg is None:
                pkg = types.ModuleType("diffusers.models.transformers")
                sys.modules["diffusers.models.transformers"] = pkg
            sub = types.ModuleType("diffusers.models.transformers.dual_transformer_2d")
            sub.DualTransformer2DModel = legacy_dt.DualTransformer2DModel
            pkg.dual_transformer_2d = sub
            sys.modules["diffusers.models.transformers.dual_transformer_2d"] = sub


def ensure_leffa_weights(model_type: str = "viton_hd") -> Path:
    """Verify or download required official franciszzj/Leffa checkpoints."""
    if model_type not in LEFFA_CHECKPOINTS:
        raise ValueError(f"Unknown Leffa model_type '{model_type}'. Expected: {list(LEFFA_CHECKPOINTS.keys())}")

    ckpt_path = LEFFA_CHECKPOINTS[model_type]
    required_configs = [
        LEFFA_SD15_CONFIG_DIR / "scheduler" / "scheduler_config.json",
        LEFFA_SD15_CONFIG_DIR / "unet" / "config.json",
        LEFFA_SD15_CONFIG_DIR / "vae" / "config.json",
    ]

    if ckpt_path.exists() and ckpt_path.stat().st_size > 100_000_000 and all(p.exists() for p in required_configs):
        return ckpt_path

    from huggingface_hub import snapshot_download

    LEFFA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading official %s weights for '%s' to %s ...", LEFFA_HF_REPO_ID, model_type, LEFFA_MODELS_DIR)
    snapshot_download(
        repo_id=LEFFA_HF_REPO_ID,
        local_dir=str(LEFFA_MODELS_DIR),
        allow_patterns=[
            "stable-diffusion-inpainting/*",
            ckpt_path.name,
        ],
    )
    if not ckpt_path.exists():
        raise RuntimeError(f"Checkpoint download succeeded but file missing: {ckpt_path}")
    return ckpt_path


def _ensure_fp16_safetensors_from_pth(pth_path: Path, out_sf: Path) -> Path:
    """Stream-convert a large FP32 PyTorch .pth zipfile to FP16 safetensors (<150 MB RAM)."""
    out_sf.parent.mkdir(parents=True, exist_ok=True)
    if out_sf.exists() and out_sf.stat().st_size > 1_000_000_000:
        return out_sf

    class _MetaReader(pickle.Unpickler):
        def persistent_load(self, saved_id):
            _, data_type, key, _, _ = saved_id
            return ("STORAGE", str(key), str(data_type))

        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                def _rebuild(storage, offset, size, stride, _req_grad, _back_hooks):
                    return {
                        "storage_key": storage[1],
                        "dtype": storage[2],
                        "offset": int(offset),
                        "shape": tuple(size),
                        "stride": tuple(stride),
                    }
                return _rebuild
            if module == "torch" and name.endswith("Storage"):
                return name
            if module == "collections" and name == "OrderedDict":
                return OrderedDict
            raise RuntimeError(f"Unsupported pickle class {module}.{name} in {pth_path}")

    tmp_path = out_sf.with_suffix(".safetensors.part")
    logger.info("Converting %s -> %s (streaming FP16 safetensors, low RAM)...", pth_path.name, out_sf.name)

    np_dtype_map = {
        "FloatStorage": (np.float32, "F16", np.float16, 2),
        "HalfStorage": (np.float16, "F16", np.float16, 2),
        "BFloat16Storage": (np.uint16, "BF16", np.uint16, 2),
        "LongStorage": (np.int64, "I64", np.int64, 8),
        "IntStorage": (np.int32, "I32", np.int32, 4),
        "ByteStorage": (np.uint8, "U8", np.uint8, 1),
        "BoolStorage": (np.bool_, "BOOL", np.bool_, 1),
    }

    with zipfile.ZipFile(str(pth_path), "r") as z:
        prefix = "archive" if "archive/data.pkl" in z.namelist() else z.namelist()[0].split("/")[0]
        sd_meta = _MetaReader(io.BytesIO(z.read(f"{prefix}/data.pkl"))).load()

        items = sorted(
            sd_meta.items(),
            key=lambda kv: z.getinfo(f"{prefix}/data/{kv[1]['storage_key']}").header_offset,
        )

        header: Dict[str, Any] = {}
        offset = 0
        plan = []
        for key, meta in items:
            src_np, sf_dtype, dst_np, itemsize = np_dtype_map[meta["dtype"]]
            numel = 1
            for d in meta["shape"]:
                numel *= d
            nbytes = int(numel) * itemsize
            header[key] = {
                "dtype": sf_dtype,
                "shape": list(meta["shape"]),
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes
            plan.append((key, meta, src_np, dst_np, numel))

        header["__metadata__"] = {"format": "pt"}
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(header_bytes) % 8)) % 8
        header_bytes += b" " * pad

        with open(tmp_path, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            total = len(plan)
            for idx, (key, meta, src_np, dst_np, numel) in enumerate(plan):
                raw = z.read(f"{prefix}/data/{meta['storage_key']}")
                arr = np.frombuffer(raw, dtype=src_np)
                if meta["offset"] > 0 or len(arr) != numel:
                    arr = arr[meta["offset"] : meta["offset"] + numel]
                arr = arr.reshape(meta["shape"])
                if arr.dtype != dst_np:
                    arr = arr.astype(dst_np)
                f.write(np.ascontiguousarray(arr).tobytes())
                del raw, arr
                if (idx + 1) % 300 == 0 or (idx + 1) == total:
                    logger.info("  Converted %d / %d tensors -> %s", idx + 1, total, out_sf.name)

    tmp_path.replace(out_sf)
    return out_sf


def _load_submodule_from_safetensors(module: torch.nn.Module, sf_path: Path, prefix: str, target_dtype: torch.dtype) -> None:
    """Populate a single submodule directly from safetensors via zero-mmap seek reads."""
    from accelerate.utils import set_module_tensor_to_device

    dt_map = {
        "F16": torch.float16,
        "F32": torch.float32,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    valid_names = {n for n, _ in module.named_parameters()} | {n for n, _ in module.named_buffers()}
    with open(str(sf_path), "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        plen = len(prefix)
        loaded = 0
        for key, info in header.items():
            if key == "__metadata__" or not key.startswith(prefix):
                continue
            sub_name = key[plen:]
            if sub_name not in valid_names:
                continue
            dt = dt_map[info["dtype"]]
            shape = tuple(info["shape"])
            start, end = info["data_offsets"]
            nbytes = end - start
            if nbytes == 0:
                t = torch.empty(shape, dtype=dt)
            else:
                f.seek(data_base + start)
                buf = bytearray(nbytes)
                view = memoryview(buf)
                read_total = 0
                while read_total < nbytes:
                    n = f.readinto(view[read_total:])
                    if not n:
                        raise EOFError(f"Unexpected EOF reading {key}")
                    read_total += n
                t = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
            if t.is_floating_point() and t.dtype != target_dtype:
                t = t.to(dtype=target_dtype)
            set_module_tensor_to_device(module, sub_name, "cpu", value=t)
            loaded += 1
    logger.info("Loaded %d tensors into %s (dtype=%s)", loaded, prefix.rstrip("."), target_dtype)


def resolve_device(requested_device: Optional[str] = None) -> str:
    dev = (requested_device or DEFAULT_LEFFA_CONFIG.device or "auto").strip().lower()
    if dev == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", dev)
        return "cpu"
    return dev


def _attach_sequential_gpu_hooks(model: Any, device: str) -> None:
    """
    On 4 GB VRAM GPUs:
      - Keep VAE in float32 on CPU, move to CUDA only during encode/decode (prevents GTX 16xx FP16 NaN)
      - Keep unet_encoder in float16 on CPU, move to CUDA only during its forward pass (runs once with ref_acceleration=True)
      - Keep unet resident on CUDA in float16 during denoising
    """
    exec_dev = torch.device(device)

    # 1. VAE (FP32 sequential swap)
    vae = model.vae
    try:
        vae.enable_slicing()
        vae.enable_tiling()
    except Exception:
        pass
    orig_encode = vae.encode
    orig_decode = vae.decode

    def _enc_swap(x, return_dict=True):
        in_dt = x.dtype
        vae.to(device=exec_dev, dtype=torch.float32)
        try:
            out = orig_encode(x.to(device=exec_dev, dtype=torch.float32), return_dict=return_dict)
            ld = out.latent_dist if return_dict else out[0]
            ld.parameters = ld.parameters.to(in_dt)
            ld.mean = ld.mean.to(in_dt)
            ld.logvar = ld.logvar.to(in_dt)
            ld.std = ld.std.to(in_dt)
            ld.var = ld.var.to(in_dt)
            return out
        finally:
            vae.to("cpu")
            clear_gpu_memory()

    def _dec_swap(z, return_dict=True, generator=None):
        vae.to(device=exec_dev, dtype=torch.float32)
        try:
            return orig_decode(z.to(device=exec_dev, dtype=torch.float32), return_dict=return_dict)
        finally:
            vae.to("cpu")
            clear_gpu_memory()

    vae.encode = _enc_swap
    vae.decode = _dec_swap

    # 2. Reference UNet (FP16 sequential swap — runs once with ref_acceleration=True!)
    unet_enc = model.unet_encoder
    orig_ref_fwd = unet_enc.forward

    def _ref_swap(*args, **kwargs):
        model.unet.to("cpu")
        clear_gpu_memory()
        unet_enc.to(device=exec_dev, dtype=torch.float16)
        try:
            return orig_ref_fwd(*args, **kwargs)
        finally:
            unet_enc.to("cpu")
            clear_gpu_memory()
            model.unet.to(device=exec_dev, dtype=torch.float16)

    unet_enc.forward = _ref_swap

    # 3. Generative UNet (FP16 swap onto CUDA on call; stays resident across all denoising steps!)
    unet = model.unet
    orig_unet_fwd = unet.forward

    def _unet_swap(*args, **kwargs):
        if next(unet.parameters()).device != exec_dev:
            unet.to(device=exec_dev, dtype=torch.float16)
        return orig_unet_fwd(*args, **kwargs)

    unet.forward = _unet_swap


def _build_inference(model_type: str, device: str, width: int, height: int) -> Any:
    add_leffa_repo_to_syspath()
    _ensure_diffusers_compat_shim()
    ckpt_path = ensure_leffa_weights(model_type)
    sf_path = _ensure_fp16_safetensors_from_pth(
        ckpt_path,
        LEFFA_MODELS_DIR / "_fp16_cache" / f"{ckpt_path.stem}_fp16.safetensors",
    )

    from accelerate import init_empty_weights
    from leffa.inference import LeffaInference
    from leffa.model import LeffaModel
    from leffa.pipeline import LeffaPipeline, do_repaint, latent_to_image, numpy_to_pil, rescale_noise_cfg
    import torch.nn.functional as F
    import tqdm

    class _LowVRAMLeffaPipeline(LeffaPipeline):
        """Runs official LeffaPipeline sequentially on 4 GB GPUs (VAE FP32 <-> ref UNet FP16 <-> gen UNet FP16)."""

        @torch.no_grad()
        def __call__(
            self,
            src_image,
            ref_image,
            mask,
            densepose,
            ref_acceleration=True,
            num_inference_steps=25,
            do_classifier_free_guidance=True,
            guidance_scale=2.5,
            generator=None,
            eta=1.0,
            repaint=True,
            **kwargs,
        ):
            exec_dev = torch.device(self.device)
            src_f = src_image.to(device=exec_dev, dtype=torch.float32)
            ref_f = ref_image.to(device=exec_dev, dtype=torch.float32)
            mask_f = mask.to(device=exec_dev, dtype=torch.float32)
            dp_f = densepose.to(device=exec_dev, dtype=torch.float16)
            masked_f = src_f * (mask_f < 0.5)

            # 1. Encode with FP32 VAE (on CUDA only during encode)
            masked_latent = self.vae.encode(masked_f).latent_dist.sample().to(exec_dev, dtype=torch.float16)
            ref_latent = self.vae.encode(ref_f).latent_dist.sample().to(exec_dev, dtype=torch.float16)
            masked_latent = masked_latent * self.vae.config.scaling_factor
            ref_latent = ref_latent * self.vae.config.scaling_factor

            mask_latent = F.interpolate(mask_f.to(torch.float16), size=masked_latent.shape[-2:], mode="nearest")
            dp_latent = F.interpolate(dp_f, size=masked_latent.shape[-2:], mode="nearest")

            noise = torch.randn_like(masked_latent)
            self.noise_scheduler.set_timesteps(num_inference_steps, device=exec_dev)
            timesteps = self.noise_scheduler.timesteps
            latent = noise * self.noise_scheduler.init_noise_sigma

            if do_classifier_free_guidance:
                masked_latent = torch.cat([masked_latent] * 2)
                ref_latent = torch.cat([torch.zeros_like(ref_latent), ref_latent])
                mask_latent = torch.cat([mask_latent] * 2)
                dp_latent = torch.cat([dp_latent] * 2)

            extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
            num_warmup_steps = len(timesteps) - num_inference_steps * self.noise_scheduler.order

            # 2. Reference UNet pass (once when ref_acceleration=True, then offloaded to CPU!)
            reference_features = None
            if ref_acceleration:
                _, ref_feats = self.unet_encoder(
                    ref_latent, timesteps[num_inference_steps // 2], encoder_hidden_states=None, return_dict=False
                )
                reference_features = [r.to(exec_dev, dtype=torch.float16) for r in ref_feats]

            # 3. Denoising loop (Generative UNet stays resident on CUDA in FP16!)
            with tqdm.tqdm(total=num_inference_steps) as progress_bar:
                for i, t in enumerate(timesteps):
                    _lat_in = torch.cat([latent] * 2) if do_classifier_free_guidance else latent
                    _lat_in = self.noise_scheduler.scale_model_input(_lat_in, t)
                    lat_in = torch.cat([_lat_in, mask_latent, masked_latent, dp_latent], dim=1)

                    if not ref_acceleration:
                        _, ref_feats = self.unet_encoder(
                            ref_latent, t, encoder_hidden_states=None, return_dict=False
                        )
                        reference_features = [r.to(exec_dev, dtype=torch.float16) for r in ref_feats]

                    noise_pred = self.unet(
                        lat_in,
                        t,
                        encoder_hidden_states=None,
                        cross_attention_kwargs=None,
                        added_cond_kwargs=None,
                        reference_features=reference_features,
                        return_dict=False,
                    )[0]

                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                        if guidance_scale > 0.0:
                            noise_pred = rescale_noise_cfg(noise_pred, noise_pred_cond, guidance_rescale=guidance_scale)

                    latent = self.noise_scheduler.step(
                        noise_pred, t, latent, **extra_step_kwargs, return_dict=False
                    )[0]
                    if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.noise_scheduler.order == 0):
                        progress_bar.update()

            # Free generative UNet before loading FP32 VAE to decode
            self.unet.to("cpu")
            clear_gpu_memory()
            gen_image = latent_to_image(latent.to(exec_dev, dtype=torch.float32), self.vae)

            if repaint:
                src_np = ((src_f / 2 + 0.5).clamp(0, 1)).cpu().permute(0, 2, 3, 1).float().numpy()
                src_pils = numpy_to_pil(src_np)
                msk_np = mask_f.cpu().permute(0, 2, 3, 1).float().numpy()
                msk_pils = [m.convert("RGB") for m in numpy_to_pil(msk_np)]
                gen_image = [do_repaint(s, m, g) for s, m, g in zip(src_pils, msk_pils, gen_image)]

            return (gen_image,)

    use_cuda = device.startswith("cuda")
    unet_dtype = torch.float16 if use_cuda else torch.float32
    vae_dtype = torch.float32

    logger.info(
        "Loading LeffaModel (%s) from %s | device=%s | unet_dtype=%s | size=%dx%d",
        model_type,
        sf_path.name,
        device,
        unet_dtype,
        width,
        height,
    )
    with init_empty_weights():
        model = LeffaModel(
            pretrained_model_name_or_path=str(LEFFA_SD15_CONFIG_DIR),
            pretrained_model=None,
            dtype="float32",
            width=width,
            height=height,
        )

    _load_submodule_from_safetensors(model.vae, sf_path, "vae.", vae_dtype)
    _load_submodule_from_safetensors(model.unet_encoder, sf_path, "unet_encoder.", unet_dtype)
    _load_submodule_from_safetensors(model.unet, sf_path, "unet.", unet_dtype)
    gc.collect()
    model.eval()

    if use_cuda:
        _attach_sequential_gpu_hooks(model, device)
        infer = object.__new__(LeffaInference)
        infer.device = device
        infer.model = model
        infer.pipe = _LowVRAMLeffaPipeline(model=model, device=device)
        return infer

    infer = LeffaInference(model=model)
    return infer


def load_leffa_model(
    model_type: str = "viton_hd",
    device: Optional[str] = None,
    width: int = DEFAULT_LEFFA_CONFIG.width,
    height: int = DEFAULT_LEFFA_CONFIG.height,
) -> Any:
    """Load Leffa once and reuse across requests; unloads prior variant before switching."""
    global _cached_inference, _cached_model_type, _cached_device

    target_device = resolve_device(device)
    with _state_lock:
        if (
            _cached_inference is not None
            and _cached_model_type == model_type
            and _cached_device == target_device
        ):
            return _cached_inference

    unload_leffa_model()
    set_leffa_status("Loading", error=None, model_type=model_type, device=target_device)

    try:
        try:
            infer = _build_inference(model_type, target_device, width, height)
        except Exception as exc:
            if target_device.startswith("cuda") and is_cuda_oom(exc):
                logger.warning("Leffa CUDA OOM during load (%s); falling back to CPU.", exc)
                clear_gpu_memory()
                target_device = "cpu"
                infer = _build_inference(model_type, "cpu", width, height)
            else:
                raise

        with _state_lock:
            _cached_inference = infer
            _cached_model_type = model_type
            _cached_device = target_device
            _status_info.update(
                {
                    "status": "Ready",
                    "loaded": True,
                    "model_type": model_type,
                    "device": target_device,
                    "error": None,
                }
            )
        return infer
    except Exception as exc:
        set_leffa_status("Failed", error=str(exc), loaded=False, model_type=model_type, device=target_device)
        raise


def unload_leffa_model() -> None:
    """Unload cached Leffa model and release CUDA memory."""
    global _cached_inference, _cached_model_type, _cached_device
    with _state_lock:
        old = _cached_inference
        _cached_inference = None
        _cached_model_type = None
        _cached_device = None
        _status_info["loaded"] = False
    if old is not None:
        try:
            if hasattr(old, "model") and old.model is not None:
                old.model.to("cpu")
                del old.model
        except Exception:
            pass
        del old
    clear_gpu_memory()
