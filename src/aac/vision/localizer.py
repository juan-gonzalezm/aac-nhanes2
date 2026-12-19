"""Five-seed ResNet-18 feature pyramid for 20 lumbar vertebral corner heatmaps."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .inputs import (
    bounding_box,
    data_root,
    extract_corners,
    load_polygons,
    min_l1_l4_iou,
    vertebral_labels,
)

H_IN, W_IN = 464, 384
H_OUT, W_OUT = 116, 96


def conv_block(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False),
        nn.BatchNorm2d(co),
        nn.GELU(),
    )


class LumbarCornerLocalizer(nn.Module):
    """ResNet-18 encoder with bilinear FPN decoder predicting 20 corner heatmaps (L1-L5)."""

    def __init__(self, pretrained_weights: Path | None = None):
        super().__init__()
        from torchvision.models import resnet18

        backbone = resnet18()
        if pretrained_weights is not None:
            backbone.load_state_dict(
                torch.load(pretrained_weights, map_location="cpu", weights_only=True)
            )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.a = nn.Sequential(*list(backbone.children())[:5])
        self.b = backbone.layer2
        self.c = backbone.layer3
        self.d = backbone.layer4
        self.u = conv_block(768, 160)
        self.v = conv_block(288, 128)
        self.w = nn.Sequential(
            conv_block(192, 96),
            nn.Dropout2d(0.15),
            conv_block(96, 64),
            nn.Conv2d(64, 20, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std

        def join(low, high):
            return torch.cat(
                [low, F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)],
                dim=1,
            )

        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        d = self.d(c)
        return self.w(join(a, self.v(join(b, self.u(join(c, d))))))


def decode_subpixel_prob(hm: torch.Tensor) -> torch.Tensor:
    """Local 7x7 centroid decoding around the peak of each probability heatmap."""
    B, K, H, W = hm.shape
    idx = hm.flatten(2).argmax(-1)
    cx = idx % W
    cy = idx // W
    offs = torch.arange(-3, 4, device=hm.device)
    ox = (cx.unsqueeze(-1) + offs).clamp(0, W - 1)
    oy = (cy.unsqueeze(-1) + offs).clamp(0, H - 1)
    b_i = torch.arange(B, device=hm.device)[:, None, None, None]
    k_i = torch.arange(K, device=hm.device)[None, :, None, None]
    patch = hm[b_i, k_i, oy[:, :, :, None], ox[:, :, None, :]]
    w_sum = patch.sum((2, 3)).clamp_min(1e-6)
    px = (patch.sum(2) * (ox.float() + 0.5)).sum(-1) / w_sum / W
    py = (patch.sum(3) * (oy.float() + 0.5)).sum(-1) / w_sum / H
    return torch.stack([px, py], dim=-1)


def make_three_window_input(image: np.ndarray) -> np.ndarray:
    """Create 3-channel [linear, CLAHE(2), CLAHE(4)] input resized to 464x384."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    im_f = image.astype(np.float32)
    lo, hi = np.percentile(im_f, [1.0, 99.5])
    im0 = np.clip((im_f - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    im0 = cv2.resize(im0, (W_IN, H_IN), interpolation=cv2.INTER_AREA)
    u8 = (im0 * 255.0).astype(np.uint8)
    c1 = cv2.createCLAHE(2.0, (8, 8)).apply(u8).astype(np.float32) / 255.0
    c2 = cv2.createCLAHE(4.0, (8, 8)).apply(u8).astype(np.float32) / 255.0
    return np.stack([im0, c1, c2], axis=0)


def evaluate_predictions(study_ids: list[str], coords_np: np.ndarray):
    vals = []
    for study_id, q in zip(study_ids, coords_np):
        v = min_l1_l4_iou(study_id, [bounding_box(c) for c in q.reshape(5, 4, 2)])
        if v is not None:
            vals.append(v)
    arr = np.asarray(vals, dtype=float)
    return int((arr >= 0.5).sum()), len(arr), float(np.median(arr)), float(arr.mean())


def train_five_seed_localizer(output_dir: Path, pretrained_weights: Path | None = None):
    raw_dir = data_root() / "TFM/data/raw"
    cv2.setNumThreads(1)
    label_root, labels = vertebral_labels()

    def read_input(study_id: str) -> np.ndarray:
        p = raw_dir / f"{study_id}.tiff"
        im = cv2.imread(str(p), -1) if p.exists() else None
        if im is None and study_id in labels:
            im = cv2.imread(str(label_root / "images" / labels[study_id].parent.name / f"{study_id}.png"), 0)
        if im is None:
            raise FileNotFoundError(p)
        return make_three_window_input(im)

    splits = {}
    for sp in ("train", "val", "test"):
        ks = sorted(k for k, p in labels.items() if p.parent.name == sp)
        imgs = np.stack([read_input(k) for k in ks])
        pts = np.array(
            [
                [
                    extract_corners(load_polygons(k)[i])
                    if i in load_polygons(k)
                    else np.full((4, 2), -2.0)
                    for i in range(5)
                ]
                for k in ks
            ],
            dtype=np.float32,
        ).reshape(-1, 20, 2)
        splits[sp] = (ks, torch.tensor(imgs, dtype=torch.float32), torch.tensor(pts, dtype=torch.float32))

    _, x_tr, p_tr = splits["train"]
    ks_va, x_va, _ = splits["val"]
    ks_te, x_te, _ = splits["test"]
    x_tr, p_tr = x_tr.cuda(), p_tr.cuda()
    x_va, x_te = x_va.cuda(), x_te.cuda()

    yy, xx = torch.meshgrid(torch.arange(H_OUT, device="cuda"), torch.arange(W_OUT, device="cuda"), indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).float() + 0.5
    wh = torch.tensor([W_OUT, H_OUT], device="cuda", dtype=torch.float32)

    weights_list, hm_va_list, hm_te_list = [], [], []
    for seed in (42, 137, 2026, 777, 999):
        torch.manual_seed(seed)
        model = LumbarCornerLocalizer(pretrained_weights).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        epochs = 65
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best_score = -1.0
        best_sd = None
        for ep in range(epochs):
            model.train()
            for ix in torch.randperm(len(x_tr), device="cuda").split(16):
                n_b = len(ix)
                A = torch.eye(2, 3, device="cuda").repeat(n_b, 1, 1)
                A[:, :, :2] += torch.randn(n_b, 2, 2, device="cuda") * 0.06
                A[:, :, 2].uniform_(-0.10, 0.10)
                u = F.grid_sample(x_tr[ix], F.affine_grid(A, x_tr[ix].shape, align_corners=False), align_corners=False)
                u = (u * (1.0 + torch.randn(n_b, 1, 1, 1, device="cuda") * 0.12) + torch.randn(n_b, 1, 1, 1, device="cuda") * 0.05).clamp(0, 1)
                pts = ((p_tr[ix] * 2 - 1 - A[:, None, :, 2]) @ torch.linalg.inv(A[:, :, :2]).transpose(1, 2) + 1) / 2
                dist = ((grid - pts[:, :, None, None, :] * wh) ** 2).sum(-1)
                target = torch.exp(-dist / 12.0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(u)
                vis = p_tr[ix, :, 0] > 0
                loss = F.binary_cross_entropy_with_logits(
                    z.float()[vis] - 4.0,
                    target[vis],
                    pos_weight=torch.tensor(35.0, device="cuda"),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if ep >= 30 and (ep % 5 == 4 or ep == epochs - 1):
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    zv = torch.cat([model(t).float() for t in x_va.split(20)])
                passed, tot, _, mean_i = evaluate_predictions(ks_va, decode_subpixel_prob(zv.sigmoid()).cpu().numpy())
                score = passed / tot + 0.5 * mean_i
                if score > best_score:
                    best_score = score
                    best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_sd)
        model.eval()
        weights_list.append(best_sd)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hm_va_list.append(torch.cat([model(t).float() for t in x_va.split(20)]).sigmoid())
            hm_te_list.append(torch.cat([model(t).float() for t in x_te.split(20)]).sigmoid())

    r_va = evaluate_predictions(ks_va, decode_subpixel_prob(torch.stack(hm_va_list).mean(0)).cpu().numpy())
    r_te = evaluate_predictions(ks_te, decode_subpixel_prob(torch.stack(hm_te_list).mean(0)).cpu().numpy())
    (output_dir / "cache").mkdir(parents=True, exist_ok=True)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    torch.save(weights_list, output_dir / "cache/localizer_5seeds.pt")
    pd.DataFrame(
        [
            ["resnet18_fpn_5ens", "val", *r_va],
            ["resnet18_fpn_5ens", "test", *r_te],
        ],
        columns=["model", "split", "pass_ge_05", "total", "median_min_iou", "mean_min_iou"],
    ).round(4).to_csv(output_dir / "results/localizer_metrics.csv", index=False)
