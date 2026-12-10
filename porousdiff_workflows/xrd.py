"""DLS K11 DIAD co-registered XRD and 3D microstructure correlation helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

_RESERVED_XRD_COLS = {
    "state",
    "folder",
    "dataset",
    "material",
    "beamline",
    "load",
    "load_value",
    "stress_kpa",
    "load_mv_per_v",
}

_MICRO_KEYS = (
    "solid_fraction",
    "coating_fraction",
    "ssa_pore_coating",
    "tpb_density",
    "wired_coating_fraction",
    "geodesic_tortuosity_z",
    "geodesic_solid_tortuosity_z",
    "z_pinch_contact_density",
    "specific_z_pinch_excess",
    "coating_pinch_fraction",
    "mean_coating_coordination",
)


def _match_xrd_row_to_state(
    xrow: Mapping[str, str | None],
    benchmark_report: Mapping[str, Any],
) -> str | None:
    raw_st = (xrow.get("state") or xrow.get("folder") or xrow.get("dataset") or "").strip()
    if raw_st and raw_st in benchmark_report:
        return raw_st
    if raw_st:
        for cand_st in benchmark_report:
            if str(cand_st).endswith(raw_st):
                return str(cand_st)

    raw_lv = xrow.get("load_value") or xrow.get("stress_kpa") or xrow.get("load_mv_per_v") or xrow.get("load")
    raw_mat = (xrow.get("material") or "").strip()
    if raw_lv is None or not str(raw_lv).strip():
        return None

    target_lv = float(str(raw_lv).strip())
    best_st: str | None = None
    best_diff = float("inf")
    for cand_st, entry in benchmark_report.items():
        if not isinstance(entry, Mapping):
            continue
        if raw_mat and str(entry.get("material", "")) != raw_mat:
            continue
        diff = abs(float(entry.get("load_value", 0.0)) - target_lv)
        if diff < best_diff and diff <= max(1e-4, 0.05 * max(abs(target_lv), 1e-3)):
            best_diff = diff
            best_st = str(cand_st)
    return best_st


def _ols_residual(vec: np.ndarray, cov: np.ndarray) -> np.ndarray:
    if np.std(cov) < 1e-12:
        return vec - np.mean(vec)
    slope, inter = np.polyfit(cov, vec, 1)
    return vec - (slope * cov + inter)


def _compute_xrd_correlations(
    merged_rows: list[dict[str, object]],
    xrd_cols: list[str],
    all_fieldnames: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    correlations: dict[str, dict[str, dict[str, float]]] = {}
    for xc in xrd_cols:
        x_vals = np.asarray([float(str(r.get(f"xrd_{xc}", "nan"))) for r in merged_rows], dtype=np.float64)
        correlations[xc] = {}
        for prefix in ("real", "pred"):
            sf_col = f"{prefix}_solid_fraction"
            sf_vals = (
                np.asarray([float(str(r.get(sf_col, "nan"))) for r in merged_rows], dtype=np.float64)
                if sf_col in all_fieldnames
                else np.full_like(x_vals, float("nan"))
            )
            for mk in _MICRO_KEYS:
                col_key = f"{prefix}_{mk}"
                if col_key not in all_fieldnames:
                    continue
                y_vals = np.asarray([float(str(r.get(col_key, "nan"))) for r in merged_rows], dtype=np.float64)
                mask = np.isfinite(x_vals) & np.isfinite(y_vals)
                if int(mask.sum()) < 3 or np.std(x_vals[mask]) <= 1e-12 or np.std(y_vals[mask]) <= 1e-12:
                    continue
                pr, pp = pearsonr(x_vals[mask], y_vals[mask])
                sr, sp = spearmanr(x_vals[mask], y_vals[mask])
                slope, intercept = np.polyfit(x_vals[mask], y_vals[mask], 1)

                part_r = float("nan")
                part_p = float("nan")
                pmask = mask & np.isfinite(sf_vals)
                if mk != "solid_fraction" and int(pmask.sum()) >= 4 and np.std(sf_vals[pmask]) > 1e-12:
                    rx = _ols_residual(x_vals[pmask], sf_vals[pmask])
                    ry = _ols_residual(y_vals[pmask], sf_vals[pmask])
                    if np.std(rx) > 1e-12 and np.std(ry) > 1e-12:
                        pr_c, pp_c = pearsonr(rx, ry)
                        part_r, part_p = float(pr_c), float(pp_c)
                    else:
                        part_r, part_p = 0.0, 1.0

                correlations[xc][col_key] = {
                    "n": int(mask.sum()),
                    "pearson_r": float(pr),
                    "pearson_p": float(pp),
                    "spearman_rho": float(sr),
                    "spearman_p": float(sp),
                    "partial_pearson_r_given_sf": part_r,
                    "partial_pearson_p_given_sf": part_p,
                    "linear_slope": float(slope),
                    "linear_intercept": float(intercept),
                }
    return correlations


def correlate_xrd_with_microstructure(
    xrd_csv_path: Path,
    benchmark_report: Mapping[str, Any],
    out_dir: Path,
    preferred_method: str | None = None,
) -> dict[str, object]:
    """Correlate DLS K11 DIAD XRD observables against real XCT and PorousDiff metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with xrd_csv_path.open("r", newline="") as f:
        xrd_rows = list(csv.DictReader(f))
    if not xrd_rows:
        raise ValueError(f"XRD CSV {xrd_csv_path} is empty")

    xrd_cols = [c for c in xrd_rows[0].keys() if c and c.strip().lower() not in _RESERVED_XRD_COLS]
    merged_rows: list[dict[str, object]] = []

    for xrow in xrd_rows:
        st_match = _match_xrd_row_to_state(xrow, benchmark_report)
        if st_match is None:
            continue
        entry = benchmark_report[st_match]
        methods_dict = entry.get("methods", {})
        chosen_method = preferred_method
        if chosen_method is None or chosen_method not in methods_dict:
            non_base = [m for m in methods_dict if m not in ("affine_z_squash", "pillar_pore_deletion")]
            chosen_method = non_base[0] if non_base else next(iter(methods_dict), None)

        merged: dict[str, object] = {
            "state": st_match,
            "material": entry.get("material", ""),
            "load_value": float(entry.get("load_value", 0.0)),
            "pred_method": chosen_method or "",
        }
        for xc in xrd_cols:
            try:
                merged[f"xrd_{xc}"] = float(str(xrow[xc]).strip())
            except (TypeError, ValueError):
                merged[f"xrd_{xc}"] = float("nan")

        real_m = entry["real"]["metrics"]
        for mk in _MICRO_KEYS:
            if mk in real_m:
                merged[f"real_{mk}"] = float(real_m[mk]["mean"])

        if chosen_method and chosen_method in methods_dict:
            pred_m = methods_dict[chosen_method]["metrics"]
            for mk in _MICRO_KEYS:
                if mk in pred_m:
                    merged[f"pred_{mk}"] = float(pred_m[mk]["mean"])
        merged_rows.append(merged)

    if not merged_rows:
        raise ValueError("No rows in XRD CSV matched states or loads in benchmark_report")

    all_fieldnames: list[str] = []
    for row_d in merged_rows:
        for k in row_d:
            if k not in all_fieldnames:
                all_fieldnames.append(k)

    merged_csv = out_dir / "xrd_microstructure_merged.csv"
    with merged_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

    correlations = _compute_xrd_correlations(merged_rows, xrd_cols, all_fieldnames)
    summary_payload: dict[str, object] = {
        "num_matched_states": len(merged_rows),
        "xrd_columns": xrd_cols,
        "merged_csv": str(merged_csv),
        "correlations": correlations,
    }
    (out_dir / "xrd_microstructure_correlation.json").write_text(json.dumps(summary_payload, indent=2))

    if xrd_cols:
        primary_xrd = xrd_cols[0]
        candidate_targets = [
            ("ssa_pore_coating", "Active Coating EASA (1/µm)"),
            ("tpb_density", "Triple-Phase Boundary (1/µm²)"),
            ("geodesic_tortuosity_z", "Through-Plane Tortuosity τ_Z"),
            ("coating_pinch_fraction", "Pinched Coating Fraction"),
        ]
        plot_targets = [(mk, lbl) for mk, lbl in candidate_targets if f"real_{mk}" in all_fieldnames]
        if plot_targets:
            fig, axes = plt.subplots(1, len(plot_targets), figsize=(4.2 * len(plot_targets), 4.0), squeeze=False)
            xv = np.asarray([float(str(r.get(f"xrd_{primary_xrd}", "nan"))) for r in merged_rows], dtype=np.float64)
            for ax, (mk, label) in zip(axes[0], plot_targets):
                ry = np.asarray([float(str(r.get(f"real_{mk}", "nan"))) for r in merged_rows], dtype=np.float64)
                ax.scatter(xv, ry, color="black", s=42, label="Real XCT")
                if f"pred_{mk}" in all_fieldnames:
                    py = np.asarray([float(str(r.get(f"pred_{mk}", "nan"))) for r in merged_rows], dtype=np.float64)
                    ax.scatter(xv, py, color="tab:blue", marker="^", s=46, label="PorousDiff")
                ax.set_xlabel(f"DIAD XRD: {primary_xrd}")
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            fig.suptitle("DLS K11 DIAD Co-Registered XRD vs. 3D Microstructure & Pinch-Points", fontsize=12)
            fig.tight_layout()
            fig.savefig(out_dir / "diad_xrd_microstructure_correlation.png", dpi=220, bbox_inches="tight")
            plt.close(fig)

    return summary_payload
