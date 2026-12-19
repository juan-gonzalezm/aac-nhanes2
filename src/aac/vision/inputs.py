"""Paths, vertebral landmark helpers, and frozen EmbeddingGemma Biomed loader."""

import os
from functools import cache
from pathlib import Path

import numpy as np


def data_root() -> Path:
    return Path(os.environ["AAC_DATA_ROOT"]).resolve(strict=True)


def visual_root() -> Path:
    default = data_root() / "aac-lab-v2"
    return Path(os.environ.get("AAC_VISUAL_ROOT", default)).resolve(strict=True)


@cache
def vertebral_labels() -> tuple[Path, dict[str, Path]]:
    if "AAC_LABELS" in os.environ:
        path = Path(os.environ["AAC_LABELS"]).resolve(strict=True)
    else:
        matches = list(data_root().glob("NHANESII_*/legacy/vertebrae_yolo_v2"))
        if len(matches) != 1:
            raise ValueError("Set AAC_LABELS to the vertebral polygon directory")
        path = matches[0]
    labels = {p.stem: p for p in sorted(path.glob("labels/*/L*.txt"))}
    if not labels:
        raise FileNotFoundError("No vertebral landmark files found")
    return path, labels


def load_polygons(study_id: str) -> dict[int, np.ndarray]:
    _, labels = vertebral_labels()
    return {
        int(line.split()[0]): np.array(line.split()[1:], dtype=float).reshape(-1, 2)
        for line in labels[study_id].read_text().splitlines()
        if line.strip()
    }


def extract_corners(poly: np.ndarray) -> np.ndarray:
    q = (poly - poly.mean(0)) / np.maximum(np.ptp(poly, axis=0), 1e-6)
    dirs = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=float)
    return poly[(q @ dirs.T).argmax(0)]


def bounding_box(pts: np.ndarray) -> np.ndarray:
    return np.r_[pts.min(0), pts.max(0)]


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    def area(v):
        return float(np.maximum(v, 0.0).prod())

    inter = area(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return inter / max(1e-10, area(a[2:] - a[:2]) + area(b[2:] - b[:2]) - inter)


def min_l1_l4_iou(study_id: str, pred_boxes: list[np.ndarray]) -> float | None:
    truth = load_polygons(study_id)
    if not all(i in truth for i in range(4)):
        return None
    return min(box_iou(bounding_box(truth[i]), pred_boxes[i]) for i in range(4))


def load_biomed_encoder(device: str = "cuda"):
    import torch
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        "google/embeddinggemma-biomed",
        revision="a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56",
        model_kwargs={"dtype": torch.bfloat16},
        config_kwargs={"audio_config": None},
        device=device,
    )
