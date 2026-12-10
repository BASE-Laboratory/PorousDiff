"""Compatibility re-exports from `porousdiff_workflows.clamping`."""

from porousdiff_workflows.clamping import (
    NEWMAN_REGIMES,
    SIMPLEX_WEIGHT_GRID,
    compute_transport_and_fom_record,
    evaluate_newman_asr_curve,
    find_optimal_clamping_pressure,
    load_openimpala_lookup,
    load_openimpala_records,
)

__all__ = [
    "NEWMAN_REGIMES",
    "SIMPLEX_WEIGHT_GRID",
    "compute_transport_and_fom_record",
    "evaluate_newman_asr_curve",
    "find_optimal_clamping_pressure",
    "load_openimpala_lookup",
    "load_openimpala_records",
]
