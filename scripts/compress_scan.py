"""CLI entrypoint to virtually compress a low-load 3D scan across target loads."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.data import default_project_root
from porousdiff_workflows.evaluation import run_virtual_compression_from_args

__all__ = ["build_compress_parser", "main"]


def build_compress_parser() -> argparse.ArgumentParser:
    """Build argument parser for DDIM / Lagrangian virtual scan compression."""
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Transfer a low-load 3D XCT scan across target loads via DDIM inversion or Lagrangian slabs"
    )
    parser.add_argument("--input", type=Path, required=True, help="Input 3D segmented .npy, .tif, or .ome.zarr scan")
    parser.add_argument("--experiment", default="carbon_conditional_96_v2")
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--source-load", type=float, required=True)
    parser.add_argument("--target-loads", required=True, help="Comma-separated target loads or stresses")
    parser.add_argument(
        "--mode",
        choices=["eulerian_ddim", "lagrangian_slab"],
        default="eulerian_ddim",
    )
    parser.add_argument("--target-compression-ratios", default="")
    parser.add_argument(
        "--material",
        default="virgin_carbon",
        choices=["virgin_carbon", "tio2_anode", "cuhcf_cathode"],
    )
    parser.add_argument("--voxel-size-um", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--invert-strength", type=float, default=0.60)
    parser.add_argument("--refine-strength", type=float, default=0.35)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--export-openimpala", action="store_true")
    parser.add_argument("--export-ome-zarr", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> None:
    args = build_compress_parser().parse_args()
    run_virtual_compression_from_args(args)


if __name__ == "__main__":
    main()
