"""Preprocessing adapters converting YOLOv8/SCHP/DWPose/DensePose outputs into Leffa inputs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.models.leffa.loader import add_leffa_repo_to_syspath
from app.services.image_processing import validate_and_load_rgb
from app.services.mask_refinement import MaskRefinementConfig, refine_clothing_mask

logger = logging.getLogger("tryon.models.leffa.preprocessing")


def estimate_border_color(img: Image.Image) -> Tuple[int, int, int]:
    arr = np.array(img.convert("RGB"))
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    med = np.median(border, axis=0).astype(int)
    return int(med[0]), int(med[1]), int(med[2])


def compute_letterbox_box(w: int, h: int, target_ratio: float) -> Tuple[int, int, int, int, int, int]:
    cur_ratio = w / float(h)
    if abs(cur_ratio - target_ratio) < 1e-3:
        return w, h, 0, 0, w, h
    if cur_ratio > target_ratio:
        cw = w
        ch = int(round(w / target_ratio))
    else:
        ch = h
        cw = int(round(h * target_ratio))
    px = (cw - w) // 2
    py = (ch - h) // 2
    return cw, ch, px, py, w, h


def pad_to_ratio(
    img: Image.Image,
    fill_color: Tuple[int, int, int],
    target_ratio: float,
) -> Tuple[Image.Image, Tuple[int, int, int, int, int, int]]:
    w, h = img.size
    box = compute_letterbox_box(w, h, target_ratio)
    cw, ch, px, py, _, _ = box
    if cw == w and ch == h:
        return img.copy(), box
    canvas = Image.new(img.mode, (cw, ch), fill_color if img.mode == "RGB" else 0)
    canvas.paste(img, (px, py))
    return canvas, box


def build_category_mask_from_schp_dwpose(
    human_orig: Image.Image,
    category: str,
    schp_seg_path: Optional[Path] = None,
    dwpose_json_path: Optional[Path] = None,
    enable_mask_refinement: bool = True,
    debug_dir: Optional[Path] = None,
) -> Image.Image:
    """
    Build a body-hugging agnostic mask using existing Stage 2 (SCHP LIP) and Stage 3 (DWPose).
    Supports: upper_body, lower_body, dresses.
    """
    w, h = human_orig.size
    if not (schp_seg_path and schp_seg_path.exists()):
        arr = np.zeros((h, w), dtype=np.uint8)
        if category == "lower_body":
            arr[int(h * 0.48) : int(h * 0.90), int(w * 0.25) : int(w * 0.75)] = 255
        elif category == "dresses":
            arr[int(h * 0.20) : int(h * 0.85), int(w * 0.22) : int(w * 0.78)] = 255
        else:
            arr[int(h * 0.20) : int(h * 0.62), int(w * 0.24) : int(w * 0.76)] = 255
        return Image.fromarray(arr, mode="L")

    seg_lip = np.array(Image.open(schp_seg_path))
    if seg_lip.shape[:2] != (h, w):
        seg_lip = cv2.resize(seg_lip, (w, h), interpolation=cv2.INTER_NEAREST)

    # LIP labels: 1 Hat, 2 Hair, 4 Sunglasses, 5 Upper-clothes, 6 Dress, 7 Coat, 9 Pants,
    # 10 Jumpsuits, 11 Scarf, 12 Skirt, 13 Face, 14 L-arm, 15 R-arm, 16 L-leg, 17 R-leg, 18 L-shoe, 19 R-shoe
    shoulder_px = w * 0.25
    wrist_pts = []
    elbow_pts = []
    neck_y = None
    if dwpose_json_path and dwpose_json_path.exists():
        pose = json.loads(dwpose_json_path.read_text(encoding="utf-8"))
        pw = float(pose.get("image_size", {}).get("width", w))
        ph = float(pose.get("image_size", {}).get("height", h))
        people = pose.get("people", [])
        if people:
            kps = {kp["name"]: kp for kp in people[0].get("body_keypoints_18", [])}
            ls, rs = kps.get("LShoulder"), kps.get("RShoulder")
            if ls and rs and ls.get("visible") and rs.get("visible"):
                shoulder_px = max(
                    30.0,
                    float(
                        np.hypot(
                            ls["x"] * (w / pw) - rs["x"] * (w / pw),
                            ls["y"] * (h / ph) - rs["y"] * (h / ph),
                        )
                    ),
                )
            neck = kps.get("Neck")
            if neck and neck.get("visible"):
                neck_y = float(neck["y"] * (h / ph))
            for wn, en in (("LWrist", "LElbow"), ("RWrist", "RElbow")):
                wk, ek = kps.get(wn), kps.get(en)
                if wk and wk.get("visible"):
                    wrist_pts.append((float(wk["x"] * (w / pw)), float(wk["y"] * (h / ph))))
                if ek and ek.get("visible"):
                    elbow_pts.append((float(ek["x"] * (w / pw)), float(ek["y"] * (h / ph))))

    head_fixed = np.isin(seg_lip, [1, 2, 4, 13]).astype(np.uint8)
    head_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    head_fixed = cv2.dilate(head_fixed, head_k, iterations=1)

    if category == "lower_body":
        target = np.isin(seg_lip, [9, 12, 16, 17]).astype(np.uint8)
        # Close internal leg gaps / holes for cleaner, fuller trouser silhouette
        target = cv2.morphologyEx(target, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        keep_fixed = np.logical_or(head_fixed > 0, np.isin(seg_lip, [5, 7, 11, 14, 15, 18, 19]))
        dilate_px = max(13, int(round(shoulder_px * 0.18)))
    elif category == "dresses":
        target = np.isin(seg_lip, [5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17]).astype(np.uint8)
        keep_fixed = np.logical_or(head_fixed > 0, np.isin(seg_lip, [18, 19]))
        dilate_px = max(11, int(round(shoulder_px * 0.18)))
    else:  # upper_body
        upper_clothes = np.isin(seg_lip, [5, 6, 7, 10, 11]).astype(np.uint8)
        arms = np.isin(seg_lip, [14, 15]).astype(np.uint8)
        k_c_sz = max(13, int(round(shoulder_px * 0.22)))
        k_c_sz += 1 if k_c_sz % 2 == 0 else 0
        k_a_sz = max(7, int(round(shoulder_px * 0.12)))
        k_a_sz += 1 if k_a_sz % 2 == 0 else 0
        clothes_region = cv2.dilate(upper_clothes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c_sz, k_c_sz)))
        arms_region = cv2.dilate(arms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_a_sz, k_a_sz)))
        target = np.logical_or(clothes_region > 0, arms_region > 0).astype(np.uint8)
        keep_fixed = np.logical_or(head_fixed > 0, np.isin(seg_lip, [9, 12, 16, 17, 18, 19]))
        dilate_px = 0

    if dilate_px > 0:
        dilate_px += 1 if dilate_px % 2 == 0 else 0
        target = cv2.dilate(target, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)))

    # Protect wrists/hands for upper_body and dresses WITHOUT protecting shirt cuffs/sleeves!
    if category in ("upper_body", "dresses"):
        hand_protect = np.zeros((h, w), dtype=np.uint8)
        hand_r = min(32, max(10, int(round(shoulder_px * 0.14))))
        for idx_w, (wx, wy) in enumerate(wrist_pts):
            cv2.circle(hand_protect, (int(round(wx)), int(round(wy))), hand_r, 1, -1)
            if idx_w < len(elbow_pts):
                ex, ey = elbow_pts[idx_w]
                hx = wx + 0.38 * (wx - ex)
                hy = wy + 0.38 * (wy - ey)
                cv2.circle(hand_protect, (int(round(hx)), int(round(hy))), int(round(hand_r * 1.25)), 1, -1)
        # Only protect actual bare hand/arm skin (labels 14, 15) — never shirt cuffs or sleeve borders!
        hand_skin = np.isin(seg_lip, [14, 15])
        hand_protect_clean = np.logical_and(hand_protect > 0, hand_skin)
        keep_fixed = np.logical_or(keep_fixed, hand_protect_clean)

    combined = np.logical_and(target > 0, np.logical_not(keep_fixed))
    raw_mask_u8 = combined.astype(np.uint8) * 255

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        human_orig.convert("RGB").save(str(debug_dir / "original_person.png"))
        if schp_seg_path and schp_seg_path.exists():
            Image.open(schp_seg_path).convert("RGB").save(str(debug_dir / "schp_parsing.png"))
        Image.fromarray(raw_mask_u8, mode="L").save(str(debug_dir / "original_mask.png"))

    if enable_mask_refinement:
        scale_factor = max(0.75, min(2.0, min(w, h) / 768.0))
        mask_u8 = refine_clothing_mask(
            raw_mask_u8=raw_mask_u8,
            protected_mask=keep_fixed.astype(np.uint8),
            config=MaskRefinementConfig(
                threshold=127,
                dilation_kernel=7,
                closing_kernel=9,
                feather_sigma=3.0,
            ),
            image_scale_factor=scale_factor,
        )
    else:
        mask_u8 = raw_mask_u8

    if debug_dir is not None:
        Image.fromarray(mask_u8, mode="L").save(str(debug_dir / "refined_mask.png"))
        Image.fromarray(mask_u8, mode="L").save(str(debug_dir / "final_agnostic_mask.png"))

    return Image.fromarray(mask_u8, mode="L")


def prepare_leffa_inputs(
    person_image_path: Path,
    garment_image_path: Path,
    category: str,
    model_type: str,
    width: int,
    height: int,
    schp_seg_path: Optional[Path] = None,
    dwpose_json_path: Optional[Path] = None,
    densepose_seg_black_path: Optional[Path] = None,
    densepose_map_path: Optional[Path] = None,
    enable_mask_refinement: bool = True,
    debug_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and adapt images + existing pipeline preprocessing into LeffaTransform batch."""
    add_leffa_repo_to_syspath()
    from leffa.transform import LeffaTransform

    person_orig, orig_w, orig_h = validate_and_load_rgb(person_image_path)
    garment_orig, _, _ = validate_and_load_rgb(garment_image_path)

    # Prefer Leffa's exact black-background DensePose segmentation saved by Stage 4
    if model_type == "viton_hd":
        dp_path = densepose_seg_black_path if (densepose_seg_black_path and densepose_seg_black_path.exists()) else densepose_map_path
    else:
        dp_path = densepose_seg_black_path if (densepose_seg_black_path and densepose_seg_black_path.exists()) else densepose_map_path

    if dp_path and dp_path.exists():
        densepose_orig, _, _ = validate_and_load_rgb(dp_path)
    else:
        logger.warning("DensePose image missing; using blank black DensePose fallback.")
        densepose_orig = Image.new("RGB", (orig_w, orig_h), (0, 0, 0))

    mask_orig = build_category_mask_from_schp_dwpose(
        human_orig=person_orig,
        category=category,
        schp_seg_path=schp_seg_path,
        dwpose_json_path=dwpose_json_path,
        enable_mask_refinement=enable_mask_refinement,
        debug_dir=debug_dir,
    )

    target_ratio = width / float(height)
    bg_human = estimate_border_color(person_orig)
    bg_garm = estimate_border_color(garment_orig)

    person_padded, box = pad_to_ratio(person_orig, bg_human, target_ratio)
    dp_padded, _ = pad_to_ratio(densepose_orig, (0, 0, 0), target_ratio)
    mask_padded, _ = pad_to_ratio(mask_orig, (0, 0, 0), target_ratio)
    garm_padded, _ = pad_to_ratio(garment_orig, bg_garm, target_ratio)

    src_image = person_padded.resize((width, height), Image.Resampling.LANCZOS)
    ref_image = garm_padded.resize((width, height), Image.Resampling.LANCZOS)
    mask_img = mask_padded.resize((width, height), Image.Resampling.NEAREST)
    dp_img = dp_padded.resize((width, height), Image.Resampling.NEAREST)

    transform = LeffaTransform(height=height, width=width, dataset="virtual_tryon")
    batch = transform(
        {
            "src_image": [src_image],
            "ref_image": [ref_image],
            "mask": [mask_img],
            "densepose": [dp_img],
        }
    )

    return {
        "batch": batch,
        "person_orig": person_orig,
        "mask_orig": mask_orig,
        "crop_box": box,
        "orig_size": (orig_w, orig_h),
        "inference_size": (width, height),
    }
