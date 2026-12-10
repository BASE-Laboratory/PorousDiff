"""CLI entrypoint to evaluate generated 3D volumes against real XCT, baselines, and OpenImpala."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.data import default_project_root
from porousdiff_workflows.evaluation import (
    evaluate_gate1_verdict,
    evaluate_tiled_vs_tall_reference,
    resolve_campaign_arms,
    run_evaluation_from_args,
    save_orthoslice_comparison_panel,
    select_best_gate1_guidance,
    summarize_interior_loo_reports,
)
from porousdiff_workflows.transport import (
    has_openimpala_python,
    parse_and_plot_openimpala_suite,
)

__all__ = [
    "build_evaluate_parser",
    "evaluate_gate1_verdict",
    "evaluate_tiled_vs_tall_reference",
    "main",
    "save_orthoslice_comparison_panel",
    "summarize_interior_loo_reports",
]


def build_evaluate_parser() -> argparse.ArgumentParser:
    """Build argument parser for held-out evaluation and campaign helpers."""
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Evaluate PorousDiff against real held-out XCT patches and morphological baselines"
    )
    parser.add_argument("--experiments", nargs="+", default=None)
    parser.add_argument("--data-root", type=Path, default=proj_root / "data" / "carbon_virgin")
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--version", default="carbon_calibrated_v1")
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--states", nargs="*", default=None)
    parser.add_argument("--heldout-states", nargs="*", default=None)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--beamline", default=None)
    parser.add_argument("--use-stress-kpa", action="store_true")
    parser.add_argument("--samples-subdir", default="samples")
    parser.add_argument("--tiled-samples-subdir", default="")
    parser.add_argument("--max-real-samples", type=int, default=20)
    parser.add_argument("--max-openimpala-per-method", type=int, default=5)
    parser.add_argument("--voxel-size-um", type=float, default=1.0)
    parser.add_argument("--export-real-openimpala", action="store_true")
    parser.add_argument("--generate-openimpala-suite", action="store_true")
    parser.add_argument("--run-openimpala", action="store_true")
    parser.add_argument("--openimpala-template-ini", type=Path, default=None)
    parser.add_argument("--xrd-csv", type=Path, default=None)
    parser.add_argument("--include-virtual-compression", action="store_true")
    parser.add_argument("--include-lagrangian-slab", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--virtual-steps", type=int, default=40)
    parser.add_argument("--invert-strength", type=float, default=0.60)
    parser.add_argument("--refine-strength", type=float, default=0.35)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--assert-gate1", action="store_true")
    parser.add_argument("--gate1-method", default="")
    parser.add_argument("--gate1-max-rel-sf-err", type=float, default=0.20)
    parser.add_argument("--gate1-max-rel-aniso-err", type=float, default=0.35)
    parser.add_argument("--gate1-max-rel-tau-err", type=float, default=0.30)
    parser.add_argument("--no-gate1-beat-affine", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    # Campaign and OpenImpala utility flags
    parser.add_argument("--check-openimpala", action="store_true")
    parser.add_argument("--parse-openimpala-dir", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--print-campaign-arms", choices=["env", "virgin", "arms"], default=None)
    parser.add_argument("--summarize-loo", nargs="+", default=None, help="<loo_root> <state1> [state2 ...]")
    parser.add_argument(
        "--select-best-guidance",
        nargs="+",
        default=None,
        help="<eval_base_dir> <heldout_state> <w1> [w2 ...]",
    )
    return parser


def main() -> None:
    parser = build_evaluate_parser()
    args = parser.parse_args()

    if args.check_openimpala:
        sys.exit(0 if has_openimpala_python() else 1)

    if args.parse_openimpala_dir is not None:
        parse_and_plot_openimpala_suite(suite_dir=args.parse_openimpala_dir, out_csv=args.out_csv)
        return

    if args.print_campaign_arms is not None:
        if args.manifest_json is None:
            parser.error("--print-campaign-arms requires --manifest-json")
        arms = resolve_campaign_arms(
            manifest_path=args.manifest_json,
            mode=args.print_campaign_arms,
            explicit_heldout=os.environ.get("HELDOUT_STATES", "").split(),
            explicit_sparse=os.environ.get("SPARSE_COATED_ENDPOINTS", "").split(),
        )
        for k, v in arms.items():
            print(f"{k}={v}", flush=True)
        return

    if args.summarize_loo is not None:
        if len(args.summarize_loo) < 2:
            parser.error("--summarize-loo expects <loo_root> <state1> [state2 ...]")
        loo_root = Path(args.summarize_loo[0])
        states = args.summarize_loo[1:]
        mapping = {st: loo_root / st / "evaluation_report.json" for st in states}
        target_m = args.gate1_method.strip() or "porousdiff"
        summarize_interior_loo_reports(mapping, loo_root, target_method=target_m)
        print(f"Saved interior LOO summary & plots -> {loo_root}", flush=True)
        return

    if args.select_best_guidance is not None:
        if len(args.select_best_guidance) < 3:
            parser.error("--select-best-guidance expects <eval_base_dir> <heldout_state> <w1> [w2 ...]")
        best_w = select_best_gate1_guidance(
            bench_base=Path(args.select_best_guidance[0]),
            heldout_state=args.select_best_guidance[1],
            guidance_values=args.select_best_guidance[2:],
        )
        print(best_w, flush=True)
        return

    if not args.experiments:
        parser.error("--experiments is required when running evaluation")
    run_evaluation_from_args(args)


if __name__ == "__main__":
    main()
