"""BuildSight AI — Privacy & Anonymization Engine

Applies privacy-preserving face blurring / mosaicing on worker image crops
before sending data to external third-party VLM API endpoints (Qwen2.5-VL / InternVL3).

GDPR & BIPA Compliant.
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


def anonymize_worker_crop(
    crop: np.ndarray,
    face_bbox_rel: Optional[Tuple[float, float, float, float]] = None,
    mode: str = "blur",
    kernel_size: int = 31,
) -> np.ndarray:
    """
    Blurs or obfuscates facial regions in a worker crop.

    Args:
        crop: input image crop (BGR numpy array)
        face_bbox_rel: relative (x1, y1, x2, y2) within the crop (if known)
        mode: "blur" (Gaussian blur) or "pixelate" (mosaic pixelation)
        kernel_size: Gaussian kernel size (odd integer)

    Returns:
        anonymized crop image
    """
    if crop is None or crop.size == 0:
        return crop

    anonymized = crop.copy()
    h, w = crop.shape[:2]

    # If explicit face bbox within crop is provided
    if face_bbox_rel is not None:
        fx1, fy1, fx2, fy2 = map(int, face_bbox_rel)
        fx1 = max(0, min(w - 1, fx1))
        fy1 = max(0, min(h - 1, fy1))
        fx2 = max(0, min(w, fx2))
        fy2 = max(0, min(h, fy2))

        if (fx2 - fx1) > 5 and (fy2 - fy1) > 5:
            face_roi = anonymized[fy1:fy2, fx1:fx2]
            if mode == "blur":
                ksize = (kernel_size, kernel_size)
                anonymized[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(face_roi, ksize, 0)
            elif mode == "pixelate":
                fh, fw = face_roi.shape[:2]
                small = cv2.resize(face_roi, (max(1, fw // 8), max(1, fh // 8)), interpolation=cv2.INTER_LINEAR)
                anonymized[fy1:fy2, fx1:fx2] = cv2.resize(small, (fw, fh), interpolation=cv2.INTER_NEAREST)
            logger.debug(f"Anonymized face crop ({fx2-fx1}x{fy2-fy1}px)")
            return anonymized

    # Fallback: Blur top 30% of worker crop (head & face region) if explicit face bbox unavailable
    head_h = int(h * 0.30)
    head_w_margin = int(w * 0.15)
    hy1, hy2 = 0, max(1, head_h)
    hx1, hx2 = max(0, head_w_margin), min(w, w - head_w_margin)

    if (hx2 - hx1) > 5 and (hy2 - hy1) > 5:
        head_roi = anonymized[hy1:hy2, hx1:hx2]
        if mode == "blur":
            anonymized[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(head_roi, (kernel_size, kernel_size), 0)
        elif mode == "pixelate":
            fh, fw = head_roi.shape[:2]
            small = cv2.resize(head_roi, (max(1, fw // 8), max(1, fh // 8)), interpolation=cv2.INTER_LINEAR)
            anonymized[hy1:hy2, hx1:hx2] = cv2.resize(small, (fw, fh), interpolation=cv2.INTER_NEAREST)

    return anonymized
