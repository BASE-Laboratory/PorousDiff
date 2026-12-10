"""Compatibility re-exports from `porousdiff_workflows.transport` and `porousdiff_workflows.xrd`."""

from porousdiff_workflows.transport import (
    compute_openimpala_volume_transport,
    generate_openimpala_job_suite,
    has_openimpala_python,
    parse_and_plot_openimpala_suite,
    parse_openimpala_results,
    run_openimpala_python_suite,
    run_openimpala_rev_convergence,
    write_openimpala_ini,
)
from porousdiff_workflows.xrd import correlate_xrd_with_microstructure

__all__ = [
    "compute_openimpala_volume_transport",
    "correlate_xrd_with_microstructure",
    "generate_openimpala_job_suite",
    "has_openimpala_python",
    "parse_and_plot_openimpala_suite",
    "parse_openimpala_results",
    "run_openimpala_python_suite",
    "run_openimpala_rev_convergence",
    "write_openimpala_ini",
]
