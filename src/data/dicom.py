from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pydicom


def read_dicom(path: Path) -> np.ndarray:
    """
    Read DICOM as float32 and apply RescaleSlope/Intercept.
    Handles MONOCHROME1 by inverting to MONOCHROME2 convention.
    """
    ds = pydicom.dcmread(str(path))
    img = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    img = img * slope + intercept

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photometric == "MONOCHROME1":
        # Invert so that higher values are brighter (MONOCHROME2)
        img = img.max() - img

    return img


def window_percentiles(img: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    lo, hi = np.percentile(img, [p_low, p_high])
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo + 1e-6)
    return img


def resize_hw(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    # cv2 expects (W,H)
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def preprocess_image(
    img: np.ndarray,
    target_h: int,
    target_w: int,
    p_low: float,
    p_high: float,
) -> np.ndarray:
    img = window_percentiles(img, p_low, p_high)
    img = resize_hw(img, target_h, target_w)
    return img.astype(np.float32)


def load_and_preprocess(
    path: Path,
    target_h: int,
    target_w: int,
    p_low: float,
    p_high: float,
) -> np.ndarray:
    img = read_dicom(path)
    return preprocess_image(img, target_h, target_w, p_low, p_high)
