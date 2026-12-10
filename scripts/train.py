"""CLI entrypoint for load- and stress-conditioned 3D diffusion training."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.data import (
    ScanSpec,
    default_project_root,
    load_scan_specs,
    parse_state_entries,
)
from porousdiff.training import (
    DEFAULT_CARBON_STATES,
    atomic_torch_save,
    compute_lr_multiplier,
    evaluate_sample_validation_score,
    run_training_from_args,
    validate_resume_config,
)

__all__ = [
    "DEFAULT_CARBON_STATES",
    "atomic_torch_save",
    "build_train_parser",
    "compute_lr_multiplier",
    "evaluate_sample_validation_score",
    "load_manifest_specs",
    "main",
    "parse_states_arg",
    "validate_resume_config",
]


def parse_states_arg(entries: list[str] | None, states_json: Path | None) -> dict[str, float]:
    """Parse `--states` or `--states-json` into `{state: load_value}`."""
    return parse_state_entries(entries, states_json=states_json, default_states=DEFAULT_CARBON_STATES)


def load_manifest_specs(
    manifest_path: Path,
    data_root: Path,
    include_states: set[str] | None = None,
    exclude_states: set[str] | None = None,
    include_repeats: bool = False,
    use_stress_kpa: bool = False,
) -> tuple[list[ScanSpec], int, float]:
    """Load training `ScanSpec` entries from `bundle_manifest.json`."""
    specs, max_phases, ref_vox, _ = load_scan_specs(
        manifest_json=manifest_path,
        data_root=data_root,
        include_states=include_states,
        exclude_states=exclude_states,
        include_repeats=include_repeats,
        use_stress_kpa=use_stress_kpa,
        min_scans=2,
    )
    return specs, max_phases, ref_vox


def build_train_parser() -> argparse.ArgumentParser:
    """Build argument parser for 3D conditional diffusion training."""
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Train continuous load/stress-conditioned 3D diffusion model (PorousDiff)"
    )
    parser.add_argument("--experiment", default="carbon_conditional_96_v2")
    parser.add_argument("--data-root", type=Path, default=proj_root / "data" / "carbon_virgin")
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--version", default="carbon_calibrated_v1")
    parser.add_argument("--states", nargs="+", default=None, help="Dataset=load pairs or folder names")
    parser.add_argument("--states-json", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None, help="Dataset bundle_manifest.json")
    parser.add_argument("--include-states", nargs="*", default=None)
    parser.add_argument("--exclude-states", nargs="*", default=None)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--use-stress-kpa", action="store_true")
    parser.add_argument("--num-phases", type=int, default=0, choices=[0, 2, 3])
    parser.add_argument("--balanced-sampling", action="store_true")

    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--channels", default="32,64,128")
    parser.add_argument("--attention-levels", default="0,0,1")
    parser.add_argument("--num-res-blocks", type=int, default=2)
    parser.add_argument("--norm-groups", type=int, default=16)

    parser.add_argument("--schedule", default="zero_snr_scaled_linear")
    parser.add_argument("--prediction-type", default="v_prediction", choices=["v_prediction", "epsilon"])
    parser.add_argument(
        "--conditioning-mode",
        default="multiscale_fourier",
        choices=["multiscale_fourier", "smooth_mlp", "legacy_crossattn"],
    )
    parser.add_argument("--fourier-max-period", type=float, default=1.5)
    parser.add_argument("--use-z-coord-channel", action="store_true")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--cfg-drop-prob", type=float, default=0.10)
    parser.add_argument("--cfg-mode", default="auto", choices=["auto", "load_only", "all"])
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--physics-loss", action="store_true")
    parser.add_argument("--snr-gamma", type=float, default=5.0)
    parser.add_argument("--interface-weight", type=float, default=0.05)
    parser.add_argument("--support-weight", type=float, default=0.05)
    parser.add_argument("--loading-weight", type=float, default=0.05)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--lr-schedule", choices=["auto", "cosine", "constant"], default="auto")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--allow-z-flip", action="store_true")
    parser.add_argument("--no-z-flip", action="store_true")
    parser.add_argument("--no-xy-rot90", action="store_true")
    parser.add_argument("--ordinal-material-channel", action="store_true")
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--allow-cpu", action="store_true")

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--sample-val-every-steps", type=int, default=0)
    parser.add_argument("--sample-val-count", type=int, default=4)
    parser.add_argument("--sample-val-ddim-steps", type=int, default=20)
    parser.add_argument("--sample-val-guidance", type=float, default=1.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-config-mismatch", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-val-steps", type=int, default=0)
    return parser


def main() -> None:
    parser = build_train_parser()
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.experiment):
        parser.error("Invalid --experiment name")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        parser.error("--epochs, --batch-size, and --grad-accum must be >= 1")
    if args.max_train_steps < 0:
        parser.error("--max-train-steps must be >= 0")
    if not 0.0 <= args.cfg_drop_prob < 1.0:
        parser.error("--cfg-drop-prob must be in [0, 1)")
    run_training_from_args(args, raw_argv=sys.argv)


if __name__ == "__main__":
    main()
