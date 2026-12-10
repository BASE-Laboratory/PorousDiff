"""CLI entrypoint to check `bundle_manifest.json` units, patch arrays, Z splits, and monotonicity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff_workflows.evaluation import audit_manifest_bundle

__all__ = ["audit_manifest_bundle", "build_check_parser", "main"]


def build_check_parser() -> argparse.ArgumentParser:
    """Build argument parser for dataset readiness checks."""
    parser = argparse.ArgumentParser(
        description="Check dataset manifest units, train/val patches, non-overlapping splits, and phi_s monotonicity"
    )
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--monotonic-slack", type=float, default=0.015)
    parser.add_argument("--require-tall-reference", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_check_parser().parse_args()
    report = audit_manifest_bundle(
        manifest_path=args.manifest_json,
        data_root=args.data_root,
        version=args.version,
        patch_size=args.patch_size,
        include_repeats=args.include_repeats,
        monotonic_slack=args.monotonic_slack,
        require_tall_reference=args.require_tall_reference,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))

    warnings_list = report["warnings"]
    errors_list = report["errors"]
    groups_map = report["groups"]
    assert isinstance(warnings_list, list)
    assert isinstance(errors_list, list)
    assert isinstance(groups_map, dict)

    for w in warnings_list:
        print(f"WARNING: {w}", flush=True)
    if not report["passed"]:
        for err in errors_list:
            print(f"ERROR: {err}", file=sys.stderr, flush=True)
        sys.exit(1)

    print(
        f"Dataset check PASSED: {report['num_scans']} scans across {len(groups_map)} group(s) "
        f"(unit={report['load_unit_resolved']}, patch_size={report['patch_size']}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
