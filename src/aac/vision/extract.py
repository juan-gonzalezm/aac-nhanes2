"""Extract multi-view frozen EmbeddingGemma Biomed embeddings and spatial head scores."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from ..geometry import rectify_band
from .inputs import data_root, load_biomed_encoder
from .localizer import LumbarCornerLocalizer, decode_subpixel_prob, make_three_window_input
from .spatial_head import SpatialCalcificationHead


def _clahe_band_rgb(im_f: np.ndarray, corners: np.ndarray, anterior: bool) -> tuple[Image.Image, float]:
    bf = rectify_band(im_f, corners, height=448, width=160, anterior=anterior)
    lo, hi = np.percentile(bf, [0.5, 99.5])
    u8 = (np.clip((bf - lo) / max(hi - lo, 1e-5), 0.0, 1.0) * 255.0).astype(np.uint8)
    c1 = cv2.createCLAHE(2.0, (6, 10)).apply(u8)
    return Image.fromarray(c1).convert("RGB"), float(u8.std())


def build_four_views(im_f: np.ndarray, corners: np.ndarray):
    """Build anterior band, vertebral band, full radiograph, and anterior-blurred radiograph."""
    img_anterior, std_anterior = _clahe_band_rgb(im_f, corners, anterior=True)
    img_vertebral, _ = _clahe_band_rgb(im_f, corners, anterior=False)

    lo_g, hi_g = np.percentile(im_f, [0.5, 99.5])
    g0 = np.clip((im_f - lo_g) / max(hi_g - lo_g, 1e-5), 0.0, 1.0)
    gu8 = (cv2.resize(g0, (280, 336), interpolation=cv2.INTER_AREA) * 255.0).astype(np.uint8)
    gc1 = cv2.createCLAHE(2.0, (8, 8)).apply(gu8)
    full_rgb = np.stack([gc1, gc1, gc1], axis=-1)
    img_full = Image.fromarray(full_rgb)

    q4 = corners[:4]
    front = q4[:, [0, 2]].reshape(-1, 2)
    front = front[np.argsort(front[:, 1])]
    w_v = max(float(np.median(q4[:, [1, 3], 0] - q4[:, [0, 2], 0])), 0.05)
    h_v = max(float(np.median(q4[:, 2:, 1] - q4[:, :2, 1])), 0.04)
    y0, y1 = front[0, 1] - 0.25 * h_v, front[-1, 1] + 0.25 * h_v

    ys_norm = np.linspace(y0 - 0.1 * h_v, y1 + 0.1 * h_v, 200)
    ys_px = np.clip((ys_norm * 336).astype(int), 0, 335)
    xf = np.interp(ys_norm, front[:, 1], front[:, 0])
    xl_px = np.clip(((xf - 1.45 * w_v) * 280).astype(int), 0, 279)
    xr_px = np.clip(((xf + 0.05 * w_v) * 280).astype(int), 0, 279)
    poly = np.vstack([np.stack([xl_px, ys_px], axis=1), np.stack([xr_px[::-1], ys_px[::-1]], axis=1)]).astype(np.int32)
    mask = np.zeros((336, 280), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 1)

    blurred = cv2.GaussianBlur(full_rgb, (41, 41), 15)
    occ_rgb = full_rgb.copy()
    occ_rgb[mask == 1] = blurred[mask == 1]
    img_blurred = Image.fromarray(occ_rgb)
    return img_anterior, img_vertebral, img_full, img_blurred, std_anterior


def summarize_spatial_map(maps: np.ndarray) -> np.ndarray:
    """Summarize (B, H, W, 2) focal and extent maps into 12 scalar descriptors."""
    f = maps[:, :, :, 0]
    e = maps[:, :, :, 1]
    B, H, W = f.shape
    l_step = H // 4
    w_half = W // 2
    return np.column_stack(
        [
            f.mean((1, 2)),
            e.mean((1, 2)),
            np.quantile(e.reshape(B, -1), 0.90, axis=1),
            e.max((1, 2)),
            np.quantile(f.reshape(B, -1), 0.90, axis=1),
            e[:, 0 * l_step : 1 * l_step, :].mean((1, 2)),
            e[:, 1 * l_step : 2 * l_step, :].mean((1, 2)),
            e[:, 2 * l_step : 3 * l_step, :].mean((1, 2)),
            e[:, 3 * l_step : 4 * l_step, :].mean((1, 2)),
            e[:, :, :w_half].mean((1, 2)),
            e[:, :, w_half:].mean((1, 2)),
            e.max(2).mean(1),
        ]
    )


def extract_cohort_representations(output_dir: Path, cohort_path: Path, localizer_ckpt: Path, head28_ckpt: Path):
    """Run five-seed localization and frozen EmbeddingGemma Biomed extraction on a cohort."""
    raw_dir = data_root() / "TFM/data/raw"
    cv2.setNumThreads(1)
    cohort = pd.read_pickle(cohort_path)
    ids = list(cohort.index)
    N = len(ids)

    sds = torch.load(localizer_ckpt, map_location="cpu", weights_only=True)
    loc_models = []
    for sd in sds:
        net = LumbarCornerLocalizer().cuda().eval()
        net.load_state_dict(sd)
        loc_models.append(net)

    q_all = np.zeros((N, 5, 4, 2), dtype=np.float32)
    q_unc = np.zeros(N, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as ex, torch.inference_mode():
        for i in range(0, N, 64):
            bids = ids[i : i + 64]
            x = torch.from_numpy(
                np.stack(list(ex.map(lambda k: make_three_window_input(cv2.imread(str(raw_dir / f"{k}.tiff"), -1)), bids)))
            ).cuda().float()
            hms, per_seed = [], []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for net in loc_models:
                    hm = net(x).float().sigmoid()
                    hms.append(hm)
                    per_seed.append(decode_subpixel_prob(hm))
            q_all[i : i + len(bids)] = decode_subpixel_prob(torch.stack(hms).mean(0)).reshape(-1, 5, 4, 2).cpu().numpy()
            q_unc[i : i + len(bids)] = torch.stack(per_seed).std(0)[:, :16, :].norm(dim=-1).mean(-1).cpu().numpy()
    del loc_models
    torch.cuda.empty_cache()

    ck = torch.load(head28_ckpt, map_location="cuda", weights_only=True)
    heads = []
    for sd, mu, sd_t in ck["heads"]:
        net = SpatialCalcificationHead(768, 64, H=ck["H"], W=ck["W"], use_axial=ck["use_axial"]).cuda().eval()
        net.load_state_dict(sd)
        heads.append((net, mu.cuda(), sd_t.cuda()))

    encoder = load_biomed_encoder("cuda")
    last_spatial = []

    def hook_fn(mod, args, kw, out):
        last_spatial.append(out.last_hidden_state)

    for name, mod in encoder.named_modules():
        if name.endswith("vision_tower.encoder"):
            mod.register_forward_hook(hook_fn, with_kwargs=True)

    emb_anterior = np.zeros((N, 768), dtype=np.float32)
    emb_vertebral = np.zeros((N, 768), dtype=np.float32)
    emb_full = np.zeros((N, 768), dtype=np.float32)
    emb_blurred = np.zeros((N, 768), dtype=np.float32)
    spatial_feats = np.zeros((N, 12), dtype=np.float32)
    std_anterior = np.zeros(N, dtype=np.float32)

    def load_views(idx_k):
        idx, k = idx_k
        im = cv2.imread(str(raw_dir / f"{k}.tiff"), -1)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return build_four_views(im.astype(np.float32), q_all[idx])

    with ThreadPoolExecutor(max_workers=8) as ex, torch.inference_mode():
        for i in range(0, N, 24):
            batch = [(i + j, ids[i + j]) for j in range(min(24, N - i))]
            views = list(ex.map(load_views, batch))
            n_b = len(batch)
            std_anterior[i : i + n_b] = [v[4] for v in views]

            last_spatial.clear()
            emb_anterior[i : i + n_b] = encoder.encode([{"image": v[0]} for v in views], batch_size=n_b, show_progress_bar=False, convert_to_tensor=True).float().cpu().numpy()
            tok28 = last_spatial.pop().float().reshape(n_b, 84, 30, 768).reshape(n_b, 28, 3, 10, 3, 768).mean((2, 4))
            preds = []
            for net, mu, sd_t in heads:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    preds.append(net((tok28 - mu) / sd_t).float().sigmoid())
            spatial_feats[i : i + n_b] = summarize_spatial_map(torch.stack(preds).mean(0).cpu().numpy())

            for idx_view, arr in ((1, emb_vertebral), (2, emb_full), (3, emb_blurred)):
                last_spatial.clear()
                arr[i : i + n_b] = encoder.encode([{"image": v[idx_view]} for v in views], batch_size=n_b, show_progress_bar=False, convert_to_tensor=True).float().cpu().numpy()

    np.savez(
        output_dir / "cache/representations.npz",
        ids=np.asarray(ids),
        emb_aorta=emb_anterior,
        emb_spine=emb_vertebral,
        emb_full=emb_full,
        emb_occ=emb_blurred,
        aac28=spatial_feats,
        loc_unc=q_unc,
        std_aorta=std_anterior,
    )
