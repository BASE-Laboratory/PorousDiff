"""CLI entrypoint to sample load-conditioned 3D microstructures via DDIM or DDPM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.data import default_project_root
from porousdiff_workflows.evaluation import (
    generate_batch,
    run_sampling_from_args,
    save_orthoview_figure,
    save_sweep_panel,
)

__all__ = [
    "build_sample_parser",
    "generate_batch",
    "main",
    "save_orthoview_figure",
    "save_sweep_panel",
]


def build_sample_parser() -> argparse.ArgumentParser:
    """Build argument parser for 3D microstructure sampling."""
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Sample load-conditioned 3D microstructures across discrete and interpolated loads"
    )
    parser.add_argument("--experiment", default="carbon_conditional_96_v2")
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-states", nargs="+", default=None)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--beamline", default="")
    parser.add_argument(
        "--material",
        default="auto",
        choices=["auto", "virgin_carbon", "tio2_anode", "cuhcf_cathode"],
    )
    parser.add_argument("--voxel-size-um", type=float, default=0.0)
    parser.add_argument(
        "--sweep-loads",
        default="0.008,0.015,0.022,0.028,0.035,0.044,0.053",
        help="Comma-separated load values for shared-noise trajectory figure (empty string skips)",
    )
    parser.add_argument("--tiled-shape", default="", help="Optional 'D,H,W' >= patch_size for MultiDiffusion tiling")
    parser.add_argument("--tiled-overlap", type=float, default=0.5)
    parser.add_argument("--tile-batch-size", type=int, default=4)
    parser.add_argument("--samples-subdir", default="", help="Custom subdirectory under results/<experiment>/")
    parser.add_argument("--export-openimpala", action="store_true")
    parser.add_argument("--run-rev-study", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_sample_parser().parse_args()
    run_sampling_from_args(args)


if __name__ == "__main__":
    main()
