"""Train and 5x5 cross-validate the spatial calcification head on frozen vision tokens."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from ..geometry import rectify_band
from .inputs import data_root, load_biomed_encoder, vertebral_labels
from .spatial_head import SpatialCalcificationHead


def balanced_bce(logits: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    return (positive * F.softplus(-logits) + negative * F.softplus(logits)).mean()


def train_spatial_heads(
    output_dir: Path,
    points_npz: Path,
    masks_json: Path,
    cv_folds_npz: Path,
    landmarks_json: Path,
):
    """Extract 84x30 frozen tokens on the 348 development radiographs and fit 28x10 and 84x30 heads."""
    raw_dir = data_root() / "TFM/data/raw"
    cv2.setNumThreads(1)
    label_root, labels = vertebral_labels()

    snap = json.loads(masks_json.read_text())
    pts_data = np.load(points_npz)
    ids = list(pts_data["ids"])
    mask_ix = [ids.index(snap[str(i)]["id"]) for i in range(40)]
    order = np.r_[mask_ix, np.setdiff1d(np.arange(348), mask_ix)]
    ordered_ids = [ids[i] for i in order]

    g = np.array([list(snap[str(i)]["mask"]) for i in range(40)], dtype=int)
    g_280 = g.reshape(40, 28, 4, 10, 4).transpose(0, 1, 3, 2, 4).reshape(40, 280, 16)
    g_112 = g.reshape(40, 112, 40)
    valid_112 = (g_112 != 4).astype(np.float32)
    bin_112 = np.isin(g_112, [2, 3]).astype(np.float32)
    valid_84 = np.stack([cv2.resize(v, (30, 84), interpolation=cv2.INTER_AREA) for v in valid_112])
    bin_84 = np.minimum(np.stack([cv2.resize(v, (30, 84), interpolation=cv2.INTER_AREA) for v in bin_112]), valid_84)

    pts_28 = (pts_data["H"][order] > 0).astype(np.float32).reshape(348, 28, 10)
    pts_84 = np.repeat(np.repeat(pts_28, 3, axis=1), 3, axis=2)
    cv_folds = np.load(cv_folds_npz)["folds"]
    dev_corners = json.loads(landmarks_json.read_text())

    def read_gray(k: str) -> np.ndarray:
        p = raw_dir / f"{k}.tiff"
        im = cv2.imread(str(p), -1) if p.exists() else None
        if im is None and k in labels:
            im = cv2.imread(str(label_root / "images" / labels[k].parent.name / f"{k}.png"), 0)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return im.astype(np.float32)

    def rectify_rgb(k: str) -> Image.Image:
        bf = rectify_band(read_gray(k), np.array(dev_corners[k]), height=448, width=160, anterior=True)
        lo, hi = np.percentile(bf, [0.5, 99.5])
        u8 = (np.clip((bf - lo) / max(hi - lo, 1e-5), 0.0, 1.0) * 255.0).astype(np.uint8)
        return Image.fromarray(cv2.createCLAHE(2.0, (6, 10)).apply(u8)).convert("RGB")

    enc = load_biomed_encoder("cuda")
    buf = []

    def hook(mod, args, kw, out):
        buf.append(out.last_hidden_state.to(torch.float16).reshape(-1, 84, 30, 768).cpu().numpy())

    for name, mod in enc.named_modules():
        if name.endswith("vision_tower.encoder"):
            mod.register_forward_hook(hook, with_kwargs=True)

    for i in range(0, 348, 12):
        imgs = [{"image": rectify_rgb(k)} for k in ordered_ids[i : i + 12]]
        with torch.inference_mode():
            enc.encode(imgs, batch_size=12, show_progress_bar=False, convert_to_tensor=True)
    X84 = np.concatenate(buf, axis=0)
    del enc
    torch.cuda.empty_cache()
    X28 = X84.astype(np.float32).reshape(348, 28, 3, 10, 3, 768).mean((2, 4))

    valid_28 = np.ones((348, 28, 10), dtype=np.float32)
    valid_28[:40] = (g_280 != 4).mean(-1).reshape(40, 28, 10)
    y_pts_28 = pts_28 * valid_28
    y_bin_28 = np.isin(g_280, [2, 3]).mean(-1).reshape(40, 28, 10).astype(np.float32)

    valid_84_all = np.ones((348, 84, 30), dtype=np.float32)
    valid_84_all[:40] = valid_84
    y_pts_84 = pts_84 * valid_84_all

    def eval_maps(mean_map: np.ndarray, H: int):
        map_280 = mean_map.reshape(40, 28, 3, 10, 3).mean((2, 4)).reshape(40, 280) if H == 84 else mean_map.reshape(40, 280)
        y = np.isin(g_280, [2, 3]).sum(2)
        v = (g_280 != 4).sum(2)
        has = y.sum(1) > 0
        aps = np.array(
            [
                average_precision_score(np.r_[np.ones(280), np.zeros(280)], np.tile(a_i, 2), sample_weight=np.r_[b_i, c_i - b_i])
                for a_i, b_i, c_i in zip(map_280[has], y[has], v[has])
            ]
        )
        r10 = float(np.mean([b_i[np.argsort(-a_i)[:28]].sum() / max(b_i.sum(), 1) for a_i, b_i in zip(map_280[has], y[has])]))
        rho = float(spearmanr((map_280 * v).sum(1) / v.sum(1), y.sum(1) / v.sum(1)).statistic)
        up_112 = np.stack([cv2.resize(m, (40, 112), interpolation=cv2.INTER_LINEAR) for m in mean_map])
        has_m = bin_112.sum((1, 2)) > 0
        ap_pix = float(np.mean([average_precision_score(bin_112[i][valid_112[i] > 0.5], up_112[i][valid_112[i] > 0.5]) for i in np.flatnonzero(has_m)]))
        return float(aps.mean()), r10, rho, ap_pix

    def run_variant(name: str, X_np: np.ndarray, yp, yb, va, H: int, W: int, use_axial: bool, epochs: int):
        oof = np.zeros((5, 40, H, W, 2), dtype=np.float32)
        X_cpu = torch.from_numpy(X_np)

        def fit_seed(point_rows, mask_rows, seed: int):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            sub = X_np[point_rows].astype(np.float32)
            mu = torch.tensor(sub.mean((0, 1, 2)), device="cuda").view(1, 1, 1, 768)
            sd = torch.tensor(sub.std((0, 1, 2)), device="cuda").clamp_min(1e-3).view(1, 1, 1, 768)

            def norm_batch(rows):
                return (X_cpu[rows].cuda().float() - mu) / sd

            def bal(target, rows):
                y = target[rows]
                return [torch.tensor(w / w.mean(), device="cuda", dtype=torch.float32) for w in (y, va[rows] - y)]

            net = SpatialCalcificationHead(768, 64, H=H, W=W, use_axial=use_axial).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            pw, nw = bal(yp, point_rows)
            mw, rw = bal(yb, mask_rows)
            for _ in range(epochs):
                net.train()
                for bi, bj in zip(
                    np.array_split(rng.permutation(len(point_rows)), 8),
                    np.array_split(rng.permutation(len(mask_rows)), 8),
                    strict=True,
                ):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        of = net(norm_batch(point_rows[bi]))[:, :, :, 0]
                        oe = net(norm_batch(mask_rows[bj]))[:, :, :, 1]
                    loss = 0.5 * balanced_bce(of.float(), pw[bi], nw[bi]) + 0.5 * balanced_bce(oe.float(), mw[bj], rw[bj])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            return net, mu, sd

        for s, f in enumerate(cv_folds[:5]):
            for j in range(5):
                tr, te = np.flatnonzero(f != j), np.flatnonzero(f == j)
                net, mu, sd = fit_seed(np.r_[tr, 40:348], tr, 25100 + 10 * s + j)
                net.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    oof[s, te] = net((X_cpu[te].cuda().float() - mu) / sd).float().sigmoid().cpu().numpy()

        metrics_row = eval_maps(oof[:, :, :, :, 1].mean(0), H)
        heads = []
        for seed in range(5):
            net, mu, sd = fit_seed(np.arange(348), np.arange(40), 30000 + seed)
            heads.append(({k: v.cpu() for k, v in net.state_dict().items()}, mu.cpu(), sd.cpu()))
        (output_dir / "cache").mkdir(parents=True, exist_ok=True)
        torch.save({"H": H, "W": W, "use_axial": use_axial, "heads": heads}, output_dir / f"cache/spatial_head_{H}x{W}.pt")
        return [name, H, W, *metrics_row]

    r28 = run_variant("spatial_axial_28x10", X28, y_pts_28, y_bin_28, valid_28, 28, 10, True, 30)
    r84 = run_variant("spatial_hires_84x30", X84, y_pts_84, bin_84, valid_84_all, 84, 30, False, 25)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r28, r84], columns=["model", "H", "W", "AP280", "R10", "rho", "PixAP112"]).to_csv(
        output_dir / "results/spatial_head_ablation.csv", index=False
    )
