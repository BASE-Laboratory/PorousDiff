"""Compatibility wrapper delegating to `porousdiff_workflows.transport.parse_and_plot_openimpala_suite`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff_workflows.transport import parse_and_plot_openimpala_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse completed OpenImpala outputs into parity CSV and plot")
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()
    parse_and_plot_openimpala_suite(suite_dir=args.suite_dir, out_csv=args.out_csv)


if __name__ == "__main__":
    main()
