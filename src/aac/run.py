"""End-to-end statistical regeneration runner on private NHANES II data."""

import argparse
import hashlib
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing private NHANES II inputs")
    parser.add_argument("--visual-root", type=Path, help="Optional path containing cohort_v2.pkl and frozen representations")
    parser.add_argument("--output", type=Path, required=True, help="Fresh private output directory for aggregate CSVs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    os.environ["AAC_DATA_ROOT"] = str(args.data_root.resolve(strict=True))
    if args.visual_root:
        os.environ["AAC_VISUAL_ROOT"] = str(args.visual_root.resolve(strict=True))
    if args.device != "auto":
        os.environ["AAC_DEVICE"] = args.device

    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    vision_dir = out_root / "vision"
    prog_dir = out_root / "prognosis"
    spec_dir = out_root / "specificity"
    vision_dir.mkdir(exist_ok=True)
    prog_dir.mkdir(exist_ok=True)
    spec_dir.mkdir(exist_ok=True)

    from .prognosis.ablation import run_weak_supervision_ablation
    from .prognosis.data import export_cohort_summary
    from .prognosis.fusion import run_multimodal_fusion
    from .prognosis.screen import run_all_screening
    from .prognosis.survival import run_all_survival
    from .specificity.residual import run_all_specificity
    from .verify import verify_results_tree

    print("1/6 Exporting cohort summary...", flush=True)
    export_cohort_summary(prog_dir)
    print("2/6 Running annotation-free screening, BRR (64), and stability (30)...", flush=True)
    run_all_screening(prog_dir)
    print("3/6 Running annotation-free survival contrasts and jackknife (64)...", flush=True)
    run_all_survival(prog_dir)
    print("4/6 Running anatomical specificity, age-gap contrasts, and mask recoverability...", flush=True)
    run_all_specificity(spec_dir)
    print("5/6 Running strictly additive weak-supervision ablation (Kauppila 0-24 and 28x10)...", flush=True)
    run_weak_supervision_ablation(vision_dir, prog_dir, spec_dir)
    print("6/6 Running direct multimodal fusion (0 vs 1 vs 3 vs 768 dims)...", flush=True)
    run_multimodal_fusion(prog_dir)

    verify_results_tree(out_root, require_vision=False)
    sums = []
    for p in sorted(out_root.rglob("*.csv")):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  {p.relative_to(out_root).as_posix()}")
    (out_root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Completed cleanly: {len(sums)} aggregate CSVs written to {out_root}", flush=True)


if __name__ == "__main__":
    main()
