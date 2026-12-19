"""Extract area-matched shifted Gaussian blur controls (anterior, vertebral, random)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .inputs import data_root, load_biomed_encoder


def extract_shifted_controls(output_dir: Path, cohort_path: Path, landmarks_npz: Path):
    """Shift the anterior blur polygon preserving area to anterior, vertebral, and low-overlap random positions."""
    raw_dir = data_root() / "TFM/data/raw"
    cv2.setNumThreads(1)
    cohort = pd.read_pickle(cohort_path)
    ids = list(cohort.index)
    N = len(ids)

    lz = np.load(landmarks_npz)
    assert np.array_equal(ids, lz["ids"])
    q_all = lz["q_v2"]

    def make_shifted(idx_k):
        idx, k = idx_k
        im = cv2.imread(str(raw_dir / f"{k}.tiff"), -1)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        im_f = im.astype(np.float32)
        q4 = q_all[idx][:4]
        front = q4[:, [0, 2]].reshape(-1, 2)
        front = front[np.argsort(front[:, 1])]
        w_v = max(float(np.median(q4[:, [1, 3], 0] - q4[:, [0, 2], 0])), 0.05)
        h_v = max(float(np.median(q4[:, 2:, 1] - q4[:, :2, 1])), 0.04)
        y0, y1 = front[0, 1] - 0.25 * h_v, front[-1, 1] + 0.25 * h_v

        lo_g, hi_g = np.percentile(im_f, [0.5, 99.5])
        g0 = np.clip((im_f - lo_g) / max(hi_g - lo_g, 1e-5), 0.0, 1.0)
        gu8 = (cv2.resize(g0, (280, 336), interpolation=cv2.INTER_AREA) * 255.0).astype(np.uint8)
        gc1 = cv2.createCLAHE(2.0, (8, 8)).apply(gu8)
        full_rgb = np.stack([gc1, gc1, gc1], axis=-1)

        ys_norm = np.linspace(y0 - 0.1 * h_v, y1 + 0.1 * h_v, 200)
        ys_px = np.clip((ys_norm * 336).astype(int), 0, 335)
        xf = np.interp(ys_norm, front[:, 1], front[:, 0])
        xl_px = np.clip(((xf - 1.45 * w_v) * 280).astype(int), 0, 279)
        xr_px = np.clip(((xf + 0.05 * w_v) * 280).astype(int), 0, 279)
        poly = np.vstack([np.stack([xl_px, ys_px], axis=1), np.stack([xr_px[::-1], ys_px[::-1]], axis=1)]).astype(np.int32)
        mask = np.zeros((336, 280), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)

        blurred = cv2.GaussianBlur(full_rgb, (41, 41), 15)
        yy, xx = np.where(mask)
        rng = np.random.default_rng(42 + idx)
        left, right = -xx.min(), 279 - xx.max()
        bw = int(round(1.5 * w_v * 280))
        dx = int(np.clip(bw, left, right))
        options = [(max(-bw, left), 0), (dx, 0)]
        shifts = [
            (int(rng.integers(left, right + 1)), int(rng.integers(-yy.min(), 336 - yy.max())))
            for _ in range(32)
        ]
        options.append(min(shifts, key=lambda t: mask[yy + t[1], xx + t[0]].sum()))
        imgs, overlap = [], []
        for sx, sy in options:
            a, b = yy + sy, xx + sx
            z = full_rgb.copy()
            z[a, b] = blurred[a, b]
            imgs.append(Image.fromarray(z))
            overlap.append(float(mask[a, b].mean()))
        return imgs, overlap

    enc = load_biomed_encoder("cuda")
    arr = np.zeros((N, 3, 768), dtype=np.float32)
    over = np.zeros((N, 3), dtype=np.float32)

    with ThreadPoolExecutor(4) as ex, torch.inference_mode():
        for i in range(0, N, 24):
            items = list(ex.map(make_shifted, enumerate(ids[i : i + 24], i)))
            n_b = len(items)
            for j in range(3):
                arr[i : i + n_b, j] = (
                    enc.encode([{"image": t[0][j]} for t in items], batch_size=n_b, show_progress_bar=False, convert_to_tensor=True)
                    .float()
                    .cpu()
                    .numpy()
                )
            over[i : i + n_b] = [t[1] for t in items]
    np.savez(output_dir / "cache/controls.npz", ids=np.asarray(ids), x=arr, over=over)
