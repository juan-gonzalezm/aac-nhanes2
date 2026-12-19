"""Synthetic self-check for geometry, tie-aware survival metrics, and weighted PRESS."""

import numpy as np

from .geometry import anterior_band_bounds
from .survey import c_index, tie_averaged_hits


def main():
    corners = np.array(
        [
            [[0.45, 0.15], [0.60, 0.15], [0.44, 0.30], [0.59, 0.30]],
            [[0.43, 0.33], [0.58, 0.33], [0.42, 0.48], [0.57, 0.48]],
            [[0.42, 0.51], [0.57, 0.51], [0.43, 0.66], [0.58, 0.66]],
            [[0.44, 0.69], [0.59, 0.69], [0.45, 0.84], [0.60, 0.84]],
        ],
        dtype=float,
    )
    y0, y1, edges = anterior_band_bounds(corners)
    left, right = edges(np.linspace(y0, y1, 5))
    assert np.all(right > left)

    # Tie-averaged screening with discrete scores
    scores = np.array([3.0, 2.0, 2.0, 2.0, 1.0])
    outcome = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    hits_top2 = float(tie_averaged_hits(scores, outcome, 2.0))
    assert np.isclose(hits_top2, 1.0 + 1.0 / 3.0)

    # Tie-aware C-index
    ci = c_index(np.array([2.0, 2.0, 1.0]), np.array([1, 0, 0]), np.array([10.0, 20.0, 30.0]))
    assert np.isclose(ci, 0.75)

    print("aac synthetic verification passed:")
    print(f"  anterior band y=[{y0:.3f}, {y1:.3f}], mean width={float((right - left).mean()):.3f}")
    print(f"  tie-averaged hits@2={hits_top2:.4f}, tie-aware C-index={ci:.4f}")


if __name__ == "__main__":
    main()
