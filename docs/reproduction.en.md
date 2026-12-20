# Reproduction and Verification

[Español](reproduction.md) · English

## 1. Public Checks (No Participant Data Required)

From the repository root using Python 3.11 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m aac
python -m aac.verify results
python -m unittest discover -s tests -v
```

- `python -m aac` runs a synthetic self-check covering anterior-band geometry, tie-aware C-index, and tie-averaged fixed-budget hits.
- `python -m aac.verify results` validates all 20 aggregate tables under `results/`: exact quotas, consistency between `screening.csv` and `brr.csv`, arithmetic consistency of intervals in `survival_contrasts.csv`, `ablation_weak_supervision.csv`, and `multimodal_fusion.csv`, valid metric ranges, and absence of participant-level identifiers.
- `tests/test_press_and_nested.py` verifies numerically that unique-participant weighted `PRESS` matches brute-force leave-participant-out refitting under BRR and bootstrap weights.

## 2. Full Regeneration on Private NHANES II Data

This repository does not distribute radiographs, individual NCHS records, annotations, or trained weights. To regenerate the statistical tables from pre-extracted frozen representations, run to a private output directory outside the repository:

```bash
python -m aac.run \
  --data-root /private/path/to/data \
  --output /private/path/to/output
```

Required inputs under `--data-root`:

- `aac-lab-v2/cache/cohort_v2.pkl`: linked cohort of 5,814 adults.
- `aac-lab-v2/cache/dualstream_biomed_5814.npz`: frozen EmbeddingGemma Biomed representations (`emb_full`, `emb_aorta`, `emb_spine`, `emb_occ`, `zone_aorta`) and `28 × 10` spatial-head outputs (`aac28`) for the ablation.
- `aac-residual/cache/controls.npz`: representations for the three shifted blur controls (`anterior_shift`, `vertebral_shift`, `random_shift`).
- `aac-residual/cache/nh2ecg.dat`, `aac-lab/local/k15/5252.txt`, and `aac-lab/local/k15/5020.txt`: NCHS public-use tapes for ECG, chest radiograph readings, and smoking history.
- `aac-lab/local/k13/{data,labels}.npz`, `aac-lab/local/k07/tokens.npz`, and `aac-lab/local/ranking/pending.npz`: Kauppila labels and tokens for the 348 development radiographs, used solely to reproduce the weak-supervision ablation.

Vision training and extraction modules (`src/aac/vision/localizer.py`, `train_head.py`, `extract.py`, `controls.py`) require PyTorch with CUDA (`pip install -e ".[vision]"`) along with the original NHANES II TIFF files and access to `google/embeddinggemma-biomed`.
