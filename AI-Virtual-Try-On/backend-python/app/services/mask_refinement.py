"""Advanced OpenCV mask refinement pipeline to eliminate old clothing leakage in Leffa.

Leffa mask convention (strictly preserved):
  - White (255) = Clothing replacement region
  - Black (0)   = Preserve original person region (face, hair, hands, background)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class MaskRefinementConfig:
    threshold: int = 127
    dilation_kernel: int = 7
    closing_kernel: int = 9
    feather_sigma: float = 3.0
    min_component_ratio: float = 0.02


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


def fill_internal_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill all enclosed black holes inside the white clothing replacement mask."""
    h, w = binary_mask.shape[:2]
    inv = cv2.bitwise_not(binary_mask)
    flood = inv.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 0)
    # Any pixels still 255 in `flood` were enclosed holes inside the garment mask
    holes = flood
    return cv2.bitwise_or(binary_mask, holes)


def refine_clothing_mask(
    raw_mask_u8: np.ndarray,
    protected_mask: Optional[np.ndarray] = None,
    config: Optional[MaskRefinementConfig] = None,
    image_scale_factor: float = 1.0,
) -> np.ndarray:
    """Refine a binary clothing replacement mask without eroding boundaries or inventing holes.

    Steps:
      1. Binary thresholding (MASK_THRESHOLD)
      2. Morphological closing (MASK_CLOSING_KERNEL)
      3. Small & internal hole filling (flood-fill)
      4. Controlled dilation (MASK_DILATION_KERNEL) scaled by resolution
      5. Connected component filtering (keeps main garment region)
      6. Smooth contour boundary cleanup
      7. Re-apply strict protection for face, hair, and bare hand skin
    """
    cfg = config or MaskRefinementConfig()

    # 1. Binary threshold (strictly 0 or 255)
    _, mask = cv2.threshold(raw_mask_u8.astype(np.uint8), cfg.threshold, 255, cv2.THRESH_BINARY)

    # 2. Morphological closing
    close_sz = _odd(round(cfg.closing_kernel * image_scale_factor))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)

    # 3. Fill all enclosed holes inside garment mask
    mask = fill_internal_holes(mask)

    # 4. Controlled dilation (removes old clothing edge leakage without over-expanding)
    dil_sz = _odd(round(cfg.dilation_kernel * image_scale_factor))
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz))
    mask = cv2.dilate(mask, dil_k, iterations=1)

    # 5. Connected component filtering
    num_lbls, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if num_lbls > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = float(areas.max())
        keep = np.zeros_like(mask)
        for lbl_idx in range(1, num_lbls):
            if float(stats[lbl_idx, cv2.CC_STAT_AREA]) >= max(32.0, max_area * cfg.min_component_ratio):
                keep[labels == lbl_idx] = 255
        mask = keep

    # 6. Gentle boundary smoothing (preserves binary 0/255 polarity)
    smooth_k = _odd(round(max(3.0, cfg.feather_sigma * 2.0 + 1.0)))
    blurred = cv2.GaussianBlur(mask, (smooth_k, smooth_k), cfg.feather_sigma)
    _, mask = cv2.threshold(blurred, cfg.threshold, 255, cv2.THRESH_BINARY)

    # 7. Never overwrite protected body parts (face, hair, bare hand skin, target-excluded garments)
    if protected_mask is not None:
        mask[protected_mask > 0] = 0

    return mask
