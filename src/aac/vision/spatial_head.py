"""Spatial convolutional head with vertical axial attention over frozen vision tokens."""

import torch
from torch import nn


class SpatialCalcificationHead(nn.Module):
    """Predict focal and extent probability maps from (B, H, W, C) frozen encoder tokens."""

    def __init__(self, in_ch: int = 768, hidden: int = 64, H: int = 28, W: int = 10, use_axial: bool = True):
        super().__init__()
        self.use_axial = use_axial
        ry = torch.linspace(-1, 1, H)[:, None].expand(H, W)
        cx = torch.linspace(-1, 1, W)[None, :].expand(H, W)
        self.register_buffer("coords", torch.stack([ry, cx, ry**2, cx**2], dim=0))
        self.drop = nn.Dropout(0.30)
        self.proj = nn.Conv2d(in_ch, hidden, 1)
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=(5, 3), padding=(2, 1), groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Dropout2d(0.20),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden + 4, hidden, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Dropout2d(0.20),
        )
        self.conv_dil = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=(5, 3), padding=(4, 1), dilation=(2, 1), groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        if use_axial:
            self.axial = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=4,
                dim_feedforward=hidden * 2,
                dropout=0.20,
                batch_first=True,
                norm_first=True,
            )
        self.out = nn.Conv2d(hidden, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.permute(0, 3, 1, 2)
        h = self.proj(self.drop(h))
        h = h + self.conv1(h)
        c = self.coords.unsqueeze(0).expand(h.size(0), -1, -1, -1)
        h = h + self.conv2(torch.cat([h, c], dim=1))
        h = h + self.conv_dil(h)
        if self.use_axial:
            B, C, H, W = h.shape
            ht = h.permute(0, 3, 2, 1).reshape(B * W, H, C)
            ht = self.axial(ht)
            h = h + 0.5 * ht.reshape(B, W, H, C).permute(0, 3, 2, 1)
        return self.out(h).permute(0, 2, 3, 1)
