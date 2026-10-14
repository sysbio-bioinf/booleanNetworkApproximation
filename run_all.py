from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args: str) -> None:
    cmd = [sys.executable, *args]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reproduce the Boolean translation analysis in Python."
    )
    ap.add_argument(
        "--skip-dynamics",
        action="store_true",
        help=(
            "Reuse the included dynamics result tables instead of rerunning the "
            "computationally expensive complete state-space analysis."
        ),
    )
    ap.add_argument(
        "--max-variables",
        type=int,
        default=23,
        help="Maximum model size for exact synchronous state-space analysis (default: 23).",
    )
    ap.add_argument(
        "--robustness-samples",
        type=int,
        default=10000,
        help="Number of samples for transition-robustness analysis (default: 10000).",
    )
    args = ap.parse_args()

    run("analysis/test_translation_semantics.py")
    run("analysis/equation_analysis.py")
    run("analysis/sensitivity_analysis.py")
    run("analysis/enhanced_analysis.py", "--results", "results")
    run("analysis/overview_figures.py", "--results", "results")

    if not args.skip_dynamics:
        run("analysis/dynamics_analysis.py")

        # These are intermediate files; remove them so the extension step
        # always rebuilds them consistently from the just-computed dynamics.
        for rel in (
            "results/tables/dynamics_pre_dp_augmented.csv",
            "results/tables/dynamics_attractors_all_variants.csv",
        ):
            p = ROOT / rel
            if p.exists():
                p.unlink()

        run(
            "analysis/dynamics_extensions.py",
            "--data",
            "data/biological_equations.tsv",
            "--results",
            "results",
            "--max-variables",
            str(args.max_variables),
            "--robustness-samples",
            str(args.robustness_samples),
        )

    run("analysis/final_postprocess.py", "--results", "results")

    print("\nDone. CSV tables are in results/tables and figures are in results/figures.")


if __name__ == "__main__":
    main()
