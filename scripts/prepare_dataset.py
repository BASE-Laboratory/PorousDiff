"""CLI entrypoint to segment raw XCT TIFF folders into 3D patch bundles and `bundle_manifest.json`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.preprocessing import (
    build_dataset_bundle,
    discover_scan_folders,
    stream_bundle_single_scan,
)

SPYDER_DRIVE_ROOT = Path("D:/dry_samples")
SPYDER_OUTPUT_DIR = Path("D:/porousdiff_upload_bundle")
build_bundle = build_dataset_bundle

__all__ = [
    "SPYDER_DRIVE_ROOT",
    "SPYDER_OUTPUT_DIR",
    "build_bundle",
    "build_dataset_bundle",
    "build_prepare_parser",
    "discover_scan_folders",
    "main",
    "stream_bundle_single_scan",
]


def build_prepare_parser() -> argparse.ArgumentParser:
    """Build argument parser for XCT dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Segment raw XCT scans into 3D train/val patch bundles and bundle_manifest.json"
    )
    parser.add_argument("--drive-root", type=Path, required=True, help="Root folder of raw XCT scans")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output bundle directory")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of scan folders")
    parser.add_argument("--version", default="carbon_calibrated_v1")
    parser.add_argument(
        "--material",
        default="auto",
        choices=["auto", "virgin_carbon", "tio2_anode", "cuhcf_cathode"],
    )
    parser.add_argument("--num-phases", type=int, default=2, choices=[2, 3])
    parser.add_argument("--auto-multiphase", action="store_true")
    parser.add_argument("--auto-calibrate-carbon", action="store_true")
    parser.add_argument("--delta-threshold", type=float, default=5500.0)
    parser.add_argument("--delta-coating-threshold", type=float, default=0.0)
    parser.add_argument("--loads-csv", type=Path, default=None)
    parser.add_argument("--sigma", type=float, default=32.0)
    parser.add_argument("--roi-radius-fraction", type=float, default=0.70)
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--spatial-bin", type=int, default=1)
    parser.add_argument("--stride-xy", type=int, default=96)
    parser.add_argument("--stride-z", type=int, default=32)
    parser.add_argument("--max-patches", type=int, default=1200)
    parser.add_argument("--min-interval-length", type=int, default=96)
    parser.add_argument("--seam-margin", type=int, default=12)
    parser.add_argument("--voxel-size-um", type=float, default=1.0)
    parser.add_argument("--kpa-per-mvv", type=float, default=None)
    parser.add_argument("--punch-diameter-mm", type=float, default=None)
    parser.add_argument("--beamline", default="primary")
    parser.add_argument("--strip-halo-px", type=int, default=1)
    parser.add_argument("--split-mode", default="auto", choices=["auto", "z", "xy"])
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--zip", action="store_true")
    return parser


def main() -> None:
    if len(sys.argv) == 1 and SPYDER_DRIVE_ROOT.exists():
        build_dataset_bundle(
            drive_root=SPYDER_DRIVE_ROOT,
            output_dir=SPYDER_OUTPUT_DIR,
            auto_multiphase=True,
            spatial_bin=2,
            resume=True,
            make_zip=True,
        )
        return

    args = build_prepare_parser().parse_args()
    build_dataset_bundle(
        drive_root=args.drive_root,
        output_dir=args.output_dir,
        datasets=args.datasets,
        version=args.version,
        material=args.material,
        num_phases=args.num_phases,
        auto_multiphase=args.auto_multiphase,
        auto_calibrate_carbon=args.auto_calibrate_carbon,
        delta_threshold=args.delta_threshold,
        delta_coating_threshold=args.delta_coating_threshold,
        loads_csv=args.loads_csv,
        sigma=args.sigma,
        roi_radius_fraction=args.roi_radius_fraction,
        patch_size=args.patch_size,
        spatial_bin=args.spatial_bin,
        stride_xy=args.stride_xy,
        stride_z=args.stride_z,
        max_patches=args.max_patches,
        min_interval_length=args.min_interval_length,
        seam_margin=args.seam_margin,
        voxel_size_um=args.voxel_size_um,
        kpa_per_mvv=args.kpa_per_mvv,
        punch_diameter_mm=args.punch_diameter_mm,
        beamline=args.beamline,
        strip_halo_px=args.strip_halo_px,
        split_mode=args.split_mode,
        preview_only=args.preview_only,
        append=args.append,
        resume=args.resume,
        make_zip=args.zip,
    )


if __name__ == "__main__":
    main()
