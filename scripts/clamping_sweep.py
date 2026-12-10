"""CLI entrypoint for series-resistance FoM and 1D Newman ASR clamping sensitivity sweeps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.data import default_project_root
from porousdiff_workflows.clamping import run_clamping_sweep_from_args

__all__ = ["build_clamping_parser", "main"]


def build_clamping_parser() -> argparse.ArgumentParser:
    """Build argument parser for clamping-pressure sensitivity evaluation."""
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Evaluate clamping-pressure sensitivity (FoM and 1D Newman ASR) across Real XCT and PorousDiff"
    )
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--states", nargs="*", default=None)
    parser.add_argument("--version", default="carbon_calibrated_v1")
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--voxel-size-um", type=float, default=1.0)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--beamline", default=None)
    parser.add_argument("--use-stress-kpa", action="store_true")
    parser.add_argument("--max-real-samples", type=int, default=20)
    parser.add_argument("--openimpala-csv", type=Path, default=None)
    parser.add_argument("--run-openimpala", action="store_true")
    parser.add_argument("--allow-mixed-dense-estimator", action="store_true")
    parser.add_argument("--weights", default="0.35,0.35,0.30")
    parser.add_argument("--dense-sweep-points", type=int, default=0)
    parser.add_argument("--dense-samples-per-load", type=int, default=4)
    parser.add_argument("--uncompressed-thickness-cm", type=float, default=0.30)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_clamping_parser().parse_args()
    run_clamping_sweep_from_args(args)


if __name__ == "__main__":
    main()
