"""Anterior prevertebral and vertebral band geometry from L1-L4 corners.

Coordinates are normalized to [0, 1] with anterior oriented to the left.
"""

import numpy as np


def anterior_band_bounds(corners: np.ndarray, anterior_width: float = 1.35, posterior_margin: float = 0.12):
    """Return vertical limits (y0, y1) and horizontal edge interpolator for L1-L4."""
    q = np.asarray(corners, dtype=float)[:4]
    front = q[:, [0, 2]].reshape(-1, 2)
    front = front[np.argsort(front[:, 1])]
    w = max(float(np.median(q[:, [1, 3], 0] - q[:, [0, 2], 0])), 0.05)
    h = max(float(np.median(q[:, 2:, 1] - q[:, :2, 1])), 0.04)
    y0, y1 = front[0, 1] - 0.25 * h, front[-1, 1] + 0.25 * h

    def edges(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.interp(y, front[:, 1], front[:, 0])
        return x - anterior_width * w, x + posterior_margin * w

    return y0, y1, edges


def vertebral_band_bounds(corners: np.ndarray, anterior_margin: float = 0.05, posterior_width: float = 1.25):
    """Return vertical limits (y0, y1) and horizontal edge interpolator for L1-L4 vertebral bodies."""
    return anterior_band_bounds(
        corners,
        anterior_width=-anterior_margin,
        posterior_margin=posterior_width,
    )


def rectify_band(image: np.ndarray, corners: np.ndarray, height: int = 448, width: int = 160, anterior: bool = True) -> np.ndarray:
    """Rectify the anterior prevertebral band or vertebral body band to (height, width)."""
    import cv2

    bounds = anterior_band_bounds if anterior else vertebral_band_bounds
    y0, y1, edges = bounds(corners)
    ys = np.linspace(y0, y1, height)
    left, right = edges(ys)
    xs = left[:, None] + (right - left)[:, None] * np.linspace(0.0, 1.0, width)
    return cv2.remap(
        image,
        (xs * image.shape[1]).astype(np.float32),
        (np.broadcast_to(ys[:, None], xs.shape) * image.shape[0]).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
