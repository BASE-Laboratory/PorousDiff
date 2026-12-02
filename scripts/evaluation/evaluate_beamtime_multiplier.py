"""Head-to-head benchmark: Real Held-Out XCT vs. Numerical Z-Compression Baselines vs. PorousDiff.

Evaluates the core scientific claims of the Beamtime Multiplier paper:
  1. Non-affine compression fidelity: Compares PorousDiff against standard literature heuristics
     (`affine_z_compress_to_target` and `pillar_pore_deletion_compress` computed from each
     material's uncompressed/lowest-load XCT scan) on held-out real synchrotron loads.
  2. Multi-phase coated-electrode electrochemistry: Evaluates 3-phase EASA (`ssa_pore_coating`),
     triple-phase boundary density (`tpb_density`), wired coating fraction, chord anisotropy,
     two-point correlation `S_2(r)` RMSE, percolation, and geodesic pore tortuosity.
  3. Synchrotron Beamtime Multiplier: Compares single-material sparse models, Few-Shot
     Virgin-transferred models (`2` or `3` coated loads), and Full Oracle models side by side.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from porousdiff.baselines import (
    affine_z_compress_to_target,
    compute_mirror_tiled_fraction,
    pillar_pore_deletion_compress,
)
from porousdiff.data import (
    default_project_root,
    load_split_patches,
    load_tall_or_split_patches,
    resolve_checkpoint_path,
    resolve_manifest_state_subset,
    resolve_material_id,
    resolve_patch_split_dir,
    resolve_scan_load_value,
    resolve_use_stress_kpa_from_checkpoints,
)
from porousdiff.losses import compute_coating_retention_diagnostics
from porousdiff.metrics import (
    compute_ensemble_distribution_distances,
    directional_two_point_correlation,
    evaluate_multiphase_physics,
    export_openimpala_tiff,
    summarize_metric_records,
)
from porousdiff.models import (
    build_noise_scheduler,
    build_trained_unet_from_payload,
    load_checkpoint_payload,
)
from porousdiff.preprocessing import infer_material_name, parse_load_value
from porousdiff_workflows.optimization import load_openimpala_lookup
from porousdiff_workflows.transport_and_xrd import (
    correlate_xrd_with_microstructure,
    generate_openimpala_job_suite,
    has_openimpala_python,
    parse_openimpala_results,
    run_openimpala_python_suite,
)
from porousdiff.virtual_compression import (
    check_load_extrapolation,
    compute_virtual_compression_fidelity,
    virtual_compress_lagrangian_slab,
    virtual_compress_volumes,
)

from matplotlib.colors import ListedColormap

PHASE_CMAP = ListedColormap(["#0b0e14", "#38bdf8", "#facc15"])


def _load_generated_volumes(samples_dir: Path, state_name: str) -> np.ndarray:
    state_dir = samples_dir / state_name
    stacked = state_dir / "generated_samples.npy"
    if stacked.is_file():
        return np.load(stacked)
    files = sorted(state_dir.glob("sample_*_binary.npy"))
    if not files:
        raise FileNotFoundError(f"No generated samples found in {state_dir}")
    return np.stack([np.load(p) for p in files], axis=0)


def _mean_s2_curves(volumes: np.ndarray, max_lag: int) -> dict[str, np.ndarray]:
    per_vol = [directional_two_point_correlation(v >= 1, max_lag=max_lag) for v in volumes]
    return {
        "lags": per_vol[0]["lags"],
        "s2_z": np.mean([c["s2_z"] for c in per_vol], axis=0),
        "s2_xy": np.mean([0.5 * (c["s2_x"] + c["s2_y"]) for c in per_vol], axis=0),
    }


def _s2_rmse(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    dz = float(np.sqrt(np.mean((a["s2_z"] - b["s2_z"]) ** 2)))
    dxy = float(np.sqrt(np.mean((a["s2_xy"] - b["s2_xy"]) ** 2)))
    return 0.5 * (dz + dxy)


def _parse_experiments(entries: list[str]) -> dict[str, list[str]]:
    """Parse `label=exp_s1,exp_s2,...` (or `+`-separated) or bare `experiment_name`."""
    out: dict[str, list[str]] = {}
    for item in entries:
        if "=" in item:
            lbl, exp_raw = item.split("=", 1)
            exps = [x.strip() for x in exp_raw.replace("+", ",").split(",") if x.strip()]
            out[lbl.strip()] = exps
        else:
            exps = [x.strip() for x in item.replace("+", ",").split(",") if x.strip()]
            if exps:
                out[exps[0]] = exps
    return out


def save_orthoslice_comparison_panel(
    out_path: Path,
    state_name: str,
    load_val: float,
    unit_label: str,
    num_phases: int,
    named_volumes: list[tuple[str, np.ndarray]],
) -> None:
    """Save side-by-side orthogonal (`XY`, `XZ`, `YZ`) slices comparing Real XCT vs Baselines vs PorousDiff."""
    if not named_volumes:
        return
    n_rows = len(named_volumes)
    fig, axes = plt.subplots(n_rows, 3, figsize=(10.5, 3.0 * n_rows), squeeze=False)
    cmap = PHASE_CMAP if num_phases == 3 else "gray"
    vmax = 2 if num_phases == 3 else 1

    for r_i, (label_str, vol) in enumerate(named_volumes):
        mz, my, mx = (s // 2 for s in vol.shape)
        sf = float((vol >= 1).mean())
        slices = [
            (vol[mz, :, :], "XY (In-Plane)"),
            (vol[:, my, :], "XZ (Compression Z)"),
            (vol[:, :, mx], "YZ (Compression Z)"),
        ]
        for c_i, (slc, plane_lbl) in enumerate(slices):
            ax = axes[r_i, c_i]
            ax.imshow(slc, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            if r_i == 0:
                ax.set_title(plane_lbl, fontsize=10)
            if c_i == 0:
                ax.set_ylabel(f"{label_str}\n(φ_s={sf:.3f})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Orthogonal Slice Comparison — {state_name} ({load_val:g} {unit_label})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_tiled_vs_tall_reference(
    tall_real_vols: np.ndarray,
    tiled_pred_vols: np.ndarray,
    voxel_size_um: float,
) -> dict[str, object]:
    """Compare MultiDiffusion `>patch_size^3` volumes directly against real `val/tall_patches.npy` columns."""
    r_recs = [evaluate_multiphase_physics(v, voxel_size=voxel_size_um) for v in tall_real_vols]
    p_recs = [evaluate_multiphase_physics(v, voxel_size=voxel_size_um) for v in tiled_pred_vols]
    r_sum = summarize_metric_records(r_recs)
    p_sum = summarize_metric_records(p_recs)
    compare_keys = (
        "solid_fraction",
        "geodesic_tortuosity_z",
        "solid_connected_fraction_6",
        "solid_connected_fraction_26",
        "pore_anisotropy_xy_over_z",
        "ssa_total_mc",
    )
    deltas: dict[str, dict[str, float]] = {}
    for k in compare_keys:
        if k in r_sum and k in p_sum:
            rm = float(r_sum[k]["mean"])
            pm = float(p_sum[k]["mean"])
            rel = abs(pm - rm) / max(abs(rm), 1e-6) if (np.isfinite(rm) and np.isfinite(pm)) else float("nan")
            deltas[k] = {
                "real_tall_mean": round(rm, 6) if np.isfinite(rm) else float("nan"),
                "tiled_pred_mean": round(pm, 6) if np.isfinite(pm) else float("nan"),
                "rel_err": round(rel, 6) if np.isfinite(rel) else float("nan"),
            }
    return {
        "real_tall_shape": list(tall_real_vols.shape),
        "tiled_pred_shape": list(tiled_pred_vols.shape),
        "comparison": deltas,
    }


def evaluate_gate1_verdict(
    report: dict[str, object],
    heldout_states: set[str],
    target_method: str,
    oi_lookup: dict[tuple[str, str], dict[str, float]] | None = None,
    max_rel_sf_err: float = 0.20,
    max_rel_aniso_err: float = 0.35,
    max_rel_tau_err: float = 0.30,
    require_beat_affine_pchip: bool = True,
) -> dict[str, object]:
    """Evaluate strict Go/No-Go Gate 1 assertions on held-out states.

    Checks:
      1. `s2_rmse(target) < s2_rmse(noop_uncompressed)`
      2. `s2_rmse(target) < s2_rmse(affine_z_squash_pchip)` (blind-to-blind comparison)
      3. Relative solid-fraction error `|pred_sf - real_sf| / real_sf <= max_rel_sf_err`
      4. Relative XY/Z pore chord anisotropy error `<= max_rel_aniso_err`
      5. Relative through-plane tortuosity `tau_Z` error (from OpenImpala PDE `D_eff,Z` when
         present, else 26-connected geodesic `tau_Z`) `<= max_rel_tau_err`
    """
    verdicts_by_state: dict[str, object] = {}
    failures: list[str] = []

    def _oi_tau_z(method_key: str, st_key: str, porosity_val: float) -> float | None:
        if not oi_lookup:
            return None
        entry = oi_lookup.get((method_key, st_key))
        if not entry or "pore_d_eff_z" not in entry:
            return None
        deff = float(entry["pore_d_eff_z"])
        if not np.isfinite(deff) or deff <= 1e-8 or porosity_val <= 1e-6:
            return None
        return float(np.sqrt(max(porosity_val / deff, 1.0)))

    for st in sorted(heldout_states):
        if st not in report:
            failures.append(f"[{st}] Held-out state missing from benchmark report.")
            continue
        st_rep = report[st]  # type: ignore[index]
        methods = st_rep["methods"]  # type: ignore[index]
        if target_method not in methods:
            failures.append(f"[{st}] Method {target_method!r} missing from evaluated methods {list(methods)}.")
            continue

        real_m = st_rep["real"]["metrics"]  # type: ignore[index]
        pd_entry = methods[target_method]
        pd_m = pd_entry["metrics"]
        noop_s2 = float(methods["noop_uncompressed"]["s2_rmse"])
        aff_key = "affine_z_squash_pchip" if "affine_z_squash_pchip" in methods else "affine_z_squash"
        aff_s2 = float(methods[aff_key]["s2_rmse"])
        pd_s2 = float(pd_entry["s2_rmse"])

        real_sf = float(real_m["solid_fraction"]["mean"])
        pred_sf = float(pd_m["solid_fraction"]["mean"])
        rel_sf_err = abs(pred_sf - real_sf) / max(real_sf, 1e-4)

        real_aniso = float(real_m["pore_anisotropy_xy_over_z"]["mean"])
        pred_aniso = float(pd_m["pore_anisotropy_xy_over_z"]["mean"])
        rel_aniso_err = (
            abs(pred_aniso - real_aniso) / max(real_aniso, 1e-4)
            if (np.isfinite(real_aniso) and np.isfinite(pred_aniso) and real_aniso > 0)
            else 0.0
        )

        oi_real_tau = _oi_tau_z("real", st, max(0.0, 1.0 - real_sf))
        oi_pred_tau = _oi_tau_z(target_method, st, max(0.0, 1.0 - pred_sf))
        if oi_real_tau is not None and oi_pred_tau is not None:
            real_tau = oi_real_tau
            pred_tau = oi_pred_tau
            tau_source = "openimpala_pde"
        else:
            real_tau = float(real_m["geodesic_tortuosity_z"]["mean"])
            pred_tau = float(pd_m["geodesic_tortuosity_z"]["mean"])
            tau_source = "geodesic_26"

        if np.isfinite(real_tau) and np.isfinite(pred_tau) and real_tau > 0:
            rel_tau_err = abs(pred_tau - real_tau) / max(real_tau, 1e-4)
            tau_ok = rel_tau_err <= max_rel_tau_err
        elif not np.isfinite(real_tau) and not np.isfinite(pred_tau):
            rel_tau_err = 0.0
            tau_ok = True
        else:
            rel_tau_err = float("inf")
            tau_ok = False

        beat_noop = pd_s2 < noop_s2
        beat_aff = (pd_s2 < aff_s2) if require_beat_affine_pchip else True
        sf_ok = rel_sf_err <= max_rel_sf_err
        aniso_ok = rel_aniso_err <= max_rel_aniso_err

        if not beat_noop:
            failures.append(
                f"[{st}] {target_method} s2_rmse ({pd_s2:.5f}) did not beat noop_uncompressed ({noop_s2:.5f})."
            )
        if not beat_aff:
            failures.append(
                f"[{st}] {target_method} s2_rmse ({pd_s2:.5f}) did not beat blind {aff_key} ({aff_s2:.5f})."
            )
        if not sf_ok:
            failures.append(
                f"[{st}] Relative solid_fraction error ({rel_sf_err:.3f}) exceeded max_rel_sf_err ({max_rel_sf_err:.3f}); "
                f"pred={pred_sf:.4f} vs real={real_sf:.4f}."
            )
        if not aniso_ok:
            failures.append(
                f"[{st}] Relative XY/Z chord anisotropy error ({rel_aniso_err:.3f}) exceeded {max_rel_aniso_err:.3f}; "
                f"pred={pred_aniso:.3f} vs real={real_aniso:.3f}."
            )
        if not tau_ok:
            failures.append(
                f"[{st}] Relative tau_Z error ({rel_tau_err:.3f}, source={tau_source}) exceeded {max_rel_tau_err:.3f}; "
                f"pred={pred_tau:.3f} vs real={real_tau:.3f}."
            )

        verdicts_by_state[st] = {
            "passed": bool(beat_noop and beat_aff and sf_ok and aniso_ok and tau_ok),
            "s2_rmse_porousdiff": round(pd_s2, 6),
            "s2_rmse_noop": round(noop_s2, 6),
            f"s2_rmse_{aff_key}": round(aff_s2, 6),
            "beat_noop_s2": beat_noop,
            "beat_blind_affine_s2": beat_aff,
            "real_solid_fraction": round(real_sf, 6),
            "pred_solid_fraction": round(pred_sf, 6),
            "rel_solid_fraction_err": round(rel_sf_err, 6),
            "real_anisotropy_xy_over_z": round(real_aniso, 6),
            "pred_anisotropy_xy_over_z": round(pred_aniso, 6),
            "rel_anisotropy_err": round(rel_aniso_err, 6),
            "tau_z_source": tau_source,
            "real_tau_z": round(real_tau, 6) if np.isfinite(real_tau) else None,
            "pred_tau_z": round(pred_tau, 6) if np.isfinite(pred_tau) else None,
            "rel_tau_z_err": round(rel_tau_err, 6) if np.isfinite(rel_tau_err) else None,
        }

    return {
        "passed": len(failures) == 0 and len(verdicts_by_state) > 0,
        "target_method": target_method,
        "thresholds": {
            "max_rel_sf_err": max_rel_sf_err,
            "max_rel_aniso_err": max_rel_aniso_err,
            "max_rel_tau_err": max_rel_tau_err,
            "require_beat_affine_pchip": require_beat_affine_pchip,
        },
        "states": verdicts_by_state,
        "failures": failures,
    }


def summarize_interior_loo_reports(
    heldout_to_report_json: Mapping[str, Path],
    out_dir: Path,
    target_method: str = "porousdiff",
) -> dict[str, object]:
    """Aggregate per-state Leave-One-Out benchmark JSONs and plot predicted vs. real across load."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    unit_label = "kPa"
    for st, r_path in heldout_to_report_json.items():
        rep = json.loads(Path(r_path).read_text())
        if st not in rep:
            continue
        entry = rep[st]
        unit_label = str(entry.get("load_unit", unit_label))
        lv = float(entry["load_value"])
        rm = entry["real"]["metrics"]
        methods = entry["methods"]
        pm = methods[target_method]["metrics"]
        aff_key = "affine_z_squash_pchip" if "affine_z_squash_pchip" in methods else "affine_z_squash"
        am = methods[aff_key]["metrics"]
        nm = methods["noop_uncompressed"]["metrics"]
        rows.append(
            {
                "state": st,
                "load_value": lv,
                "s2_rmse_porousdiff": float(methods[target_method]["s2_rmse"]),
                "s2_rmse_affine_pchip": float(methods[aff_key]["s2_rmse"]),
                "s2_rmse_noop": float(methods["noop_uncompressed"]["s2_rmse"]),
                "real_solid_fraction": float(rm["solid_fraction"]["mean"]),
                "pred_solid_fraction": float(pm["solid_fraction"]["mean"]),
                "affine_solid_fraction": float(am["solid_fraction"]["mean"]),
                "noop_solid_fraction": float(nm["solid_fraction"]["mean"]),
                "real_anisotropy_xy_over_z": float(rm["solid_anisotropy_xy_over_z"]["mean"]),
                "pred_anisotropy_xy_over_z": float(pm["solid_anisotropy_xy_over_z"]["mean"]),
                "affine_anisotropy_xy_over_z": float(am["solid_anisotropy_xy_over_z"]["mean"]),
                "real_ssa_mc": float(rm.get("ssa_total_mc", rm["ssa_total_cc"])["mean"]),
                "pred_ssa_mc": float(pm.get("ssa_total_mc", pm["ssa_total_cc"])["mean"]),
                "affine_ssa_mc": float(am.get("ssa_total_mc", am["ssa_total_cc"])["mean"]),
                "real_tau_z": float(rm["geodesic_tortuosity_z"]["mean"]),
                "pred_tau_z": float(pm["geodesic_tortuosity_z"]["mean"]),
                "affine_tau_z": float(am["geodesic_tortuosity_z"]["mean"]),
            }
        )

    rows.sort(key=lambda r: float(r["load_value"]))  # type: ignore[arg-type]
    summary = {
        "target_method": target_method,
        "load_unit": unit_label,
        "num_interior_heldout_loads": len(rows),
        "heldout_rows": rows,
    }
    (out_dir / "loo_summary.json").write_text(json.dumps(summary, indent=2))

    if rows:
        xs = [float(r["load_value"]) for r in rows]  # type: ignore[arg-type]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        panels = [
            ("solid_fraction", "Solid Fraction φ_s", axes[0, 0]),
            ("anisotropy_xy_over_z", "Solid Chord Anisotropy (XY / Z)", axes[0, 1]),
            ("ssa_mc", "Specific Surface Area (MC, 1/µm)", axes[1, 0]),
            ("tau_z", "Through-Plane Tortuosity τ_Z", axes[1, 1]),
        ]
        for suffix, title, ax in panels:
            ax.plot(xs, [r[f"real_{suffix}"] for r in rows], "-o", color="black", lw=2.0, label="Real Held-Out XCT")
            ax.plot(xs, [r[f"pred_{suffix}"] for r in rows], "-^", color="tab:blue", lw=1.8, label=f"Blind {target_method}")
            ax.plot(xs, [r[f"affine_{suffix}"] for r in rows], "--s", color="tab:orange", lw=1.5, label="Blind affine_z_squash_pchip")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(f"Held-Out Load / Stress ({unit_label})")
            ax.grid(True, alpha=0.3)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Leave-One-Out Interpolation Across Every Interior Load", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / "loo_predicted_vs_real.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    return summary


def main() -> None:
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Benchmark PorousDiff vs. Affine & Pillar Z-Compression Baselines on Real Held-Out XCT"
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        required=True,
        help="Experiment(s) to evaluate; pass comma-separated seeds for error bars (e.g. porousdiff=exp_s42,exp_s43,exp_s44)",
    )
    parser.add_argument("--data-root", type=Path, default=proj_root / "data" / "carbon_virgin")
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--version", default="carbon_calibrated_v1")
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--states", nargs="*", default=None, help="Fallback state=load list if no --manifest-json")
    parser.add_argument("--heldout-states", nargs="*", default=None)
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--beamline", default=None, help="Optional beamline filter (e.g. DLS_K11_DIAD)")
    parser.add_argument(
        "--use-stress-kpa",
        action="store_true",
        help="Fallback load unit when no checkpoint exists under --output-root (otherwise read from checkpoint config)",
    )
    parser.add_argument("--samples-subdir", default="samples", help="Subdirectory under results/<exp>/ containing generated samples")
    parser.add_argument("--tiled-samples-subdir", default="", help="Optional >patch_size^3 MultiDiffusion subdir to compare against val/tall_patches.npy")
    parser.add_argument("--max-real-samples", type=int, default=20)
    parser.add_argument("--max-openimpala-per-method", type=int, default=5)
    parser.add_argument("--voxel-size-um", type=float, default=1.0)
    parser.add_argument("--export-real-openimpala", action="store_true")
    parser.add_argument(
        "--generate-openimpala-suite",
        action="store_true",
        help="Generate OpenImpala INI configs and run_openimpala_batch.sh across Real, Baselines & PorousDiff",
    )
    parser.add_argument(
        "--run-openimpala",
        action="store_true",
        help="Execute OpenImpala v5.2 PDE transport directly in-process and write openimpala_transport_parity.csv",
    )
    parser.add_argument(
        "--openimpala-template-ini",
        type=Path,
        default=None,
        help="Optional user OpenImpala INI template with {tiff_path}, {phase}, {transport_phase}, {output_prefix}",
    )
    parser.add_argument(
        "--xrd-csv",
        type=Path,
        default=None,
        help="Optional DLS K11 DIAD co-registered XRD CSV to correlate against 3D microstructural observables",
    )
    parser.add_argument(
        "--include-virtual-compression",
        action="store_true",
        help="Virtually compress real lowest-load XCT patches via deterministic DDIM ODE inversion + target-stress denoising",
    )
    parser.add_argument(
        "--include-lagrangian-slab",
        action="store_true",
        help="Virtually compress tall uncompressed real XCT slabs via mass-conserving Lagrangian prewarping + MultiDiffusion DDIM",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint override for virtual compression")
    parser.add_argument("--virtual-steps", type=int, default=40)
    parser.add_argument("--invert-strength", type=float, default=0.60)
    parser.add_argument("--refine-strength", type=float, default=0.35)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--assert-gate1", action="store_true", help="Enforce strict Gate 1 Go/No-Go checks on --heldout-states")
    parser.add_argument("--gate1-method", default="", help="Method key to evaluate for Gate 1 (defaults to first --experiments label)")
    parser.add_argument("--gate1-max-rel-sf-err", type=float, default=0.20)
    parser.add_argument("--gate1-max-rel-aniso-err", type=float, default=0.35)
    parser.add_argument("--gate1-max-rel-tau-err", type=float, default=0.30)
    parser.add_argument("--no-gate1-beat-affine", action="store_true", help="Relax Gate 1 S2 check against blind affine_z_squash_pchip")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exp_map = _parse_experiments(args.experiments)
    all_exp_names = [e for exps in exp_map.values() for e in exps]
    first_exp = all_exp_names[0]
    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else (args.output_root / "results" / first_exp / "beamtime_benchmark")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    heldout_set = set(args.heldout_states or [])

    use_kpa, _ = resolve_use_stress_kpa_from_checkpoints(
        output_root=args.output_root,
        experiments=all_exp_names,
        explicit_checkpoint=args.checkpoint,
        default=args.use_stress_kpa,
    )
    unit_label = "kPa" if use_kpa else "mV/V"

    # Build state specification list grouped by (material, beamline)
    state_specs: list[dict[str, object]] = []
    if args.manifest_json is not None:
        manifest = json.loads(args.manifest_json.read_text())
        all_manifest_scans = list(manifest.get("scans", []))
        if all_manifest_scans and args.patch_size == 96 and "patch_size" in all_manifest_scans[0]:
            args.patch_size = int(all_manifest_scans[0]["patch_size"])
        if args.heldout_states:
            resolved_held = resolve_manifest_state_subset(
                all_manifest_scans, args.heldout_states, "--heldout-states"
            )
            assert resolved_held is not None
            heldout_set = resolved_held
        for sc in all_manifest_scans:
            if not args.include_repeats and bool(sc.get("is_repeat_or_secondary", False)):
                continue
            sc_beam = str(sc.get("beamline", "primary"))
            if args.beamline and sc_beam != args.beamline:
                continue
            lv_resolved = resolve_scan_load_value(sc, use_kpa)
            state_specs.append(
                {
                    "state": str(sc["state"]),
                    "material": str(sc.get("material", "virgin_carbon")),
                    "beamline": sc_beam,
                    "load_value": lv_resolved,
                    "voxel_size_um": float(sc.get("effective_voxel_size_um", args.voxel_size_um)),
                    "num_phases": int(sc.get("num_phases", 2)),
                    "patch_dir_name": sc.get("patch_dir_name"),
                    "strain_z": sc.get("strain_z"),
                }
            )
    elif args.states:
        for item in args.states:
            if "=" in item:
                st, lv_s = item.split("=", 1)
                st, lv = st.strip(), float(lv_s.strip())
            else:
                st = item.strip()
                lv = parse_load_value(st)
            state_specs.append(
                {
                    "state": st,
                    "material": infer_material_name(st),
                    "beamline": args.beamline or "primary",
                    "load_value": lv,
                    "voxel_size_um": args.voxel_size_um,
                    "num_phases": 3 if infer_material_name(st) != "virgin_carbon" else 2,
                    "patch_dir_name": None,
                    "strain_z": None,
                }
            )
    else:
        raise ValueError("Provide either --manifest-json or --states")

    state_specs.sort(
        key=lambda s: (str(s["material"]), str(s["beamline"]), float(s["load_value"]))  # type: ignore[arg-type]
    )

    # Identify lowest-load reference real validation patches per (material, beamline)
    rng = np.random.default_rng(args.seed)
    expected_shape = (args.patch_size, args.patch_size, args.patch_size)
    real_cache: dict[str, np.ndarray] = {}
    tall_ref_cache: dict[str, np.ndarray] = {}
    lowest_state_by_group: dict[tuple[str, str], str] = {}
    lowest_load_by_group: dict[tuple[str, str], float] = {}
    manifest_fallback_root = args.manifest_json.parent if args.manifest_json is not None else None

    for spec in state_specs:
        st = str(spec["state"])
        mat = str(spec["material"])
        beam = str(spec["beamline"])
        lv = float(spec["load_value"])  # type: ignore[arg-type]
        pdir_hint = str(spec["patch_dir_name"]) if spec.get("patch_dir_name") else None
        split_dir = resolve_patch_split_dir(
            args.data_root,
            st,
            args.patch_size,
            args.version,
            "val",
            patch_dir_name=pdir_hint,
            fallback_root=manifest_fallback_root,
        )
        vols = load_split_patches(split_dir, expected_shape=expected_shape)
        if vols.shape[0] > args.max_real_samples:
            idx = np.sort(rng.choice(vols.shape[0], size=args.max_real_samples, replace=False))
            vols = vols[idx]
        real_cache[st] = vols
        tall_vols = load_tall_or_split_patches(split_dir, vols)
        if tall_vols.shape[0] > args.max_real_samples:
            tall_vols = tall_vols[: args.max_real_samples]
        tall_ref_cache[st] = tall_vols
        if (mat, beam) not in lowest_state_by_group:
            lowest_state_by_group[(mat, beam)] = st
            lowest_load_by_group[(mat, beam)] = lv

    # Build strictly non-heldout PCHIP solid-fraction curves per (material, beamline) for blind affine_z_squash_pchip
    specs_by_group_all: dict[tuple[str, str], list[dict[str, object]]] = {}
    for sp in state_specs:
        specs_by_group_all.setdefault((str(sp["material"]), str(sp["beamline"])), []).append(sp)

    blind_pchip_sf_by_state: dict[str, float] = {}
    for (mat, beam), grp_specs in specs_by_group_all.items():
        ref_st_g = lowest_state_by_group[(mat, beam)]
        ref_lv_g = lowest_load_by_group[(mat, beam)]
        non_held_pairs: dict[float, float] = {}
        for sp_g in grp_specs:
            st_g = str(sp_g["state"])
            if st_g not in heldout_set:
                lv_g = float(sp_g["load_value"])  # type: ignore[arg-type]
                non_held_pairs[lv_g] = float((real_cache[st_g] >= 1).mean())
        if not non_held_pairs:
            non_held_pairs[ref_lv_g] = float((real_cache[ref_st_g] >= 1).mean())
        nh_lvs = np.asarray(sorted(non_held_pairs.keys()), dtype=np.float64)
        nh_sfs = np.asarray([non_held_pairs[k] for k in nh_lvs], dtype=np.float64)
        for sp_g in grp_specs:
            st_g = str(sp_g["state"])
            lv_g = float(sp_g["load_value"])  # type: ignore[arg-type]
            if nh_lvs.size >= 2:
                pred_nh_sf = float(PchipInterpolator(nh_lvs, nh_sfs)(lv_g))
            else:
                pred_nh_sf = float(nh_sfs[0])
            blind_pchip_sf_by_state[st_g] = float(np.clip(pred_nh_sf, 1e-3, 0.95))

    # Optional: Virtual compression of real lowest-load scans via DDIM ODE inversion and/or Lagrangian slab DDIM
    virtual_cache_by_state: dict[str, np.ndarray] = {}
    vc_same_load_by_group: dict[tuple[str, str], np.ndarray] = {}
    vc_extrap_by_group: dict[tuple[str, str], dict[str, object]] = {}
    lagrangian_cache_by_state: dict[str, np.ndarray] = {}
    lagrangian_info_by_state: dict[str, dict[str, object]] = {}
    if args.include_virtual_compression or args.include_lagrangian_slab:
        if torch.cuda.is_available():
            vc_device = torch.device("cuda")
        elif args.allow_cpu:
            vc_device = torch.device("cpu")
        else:
            raise RuntimeError(
                "CUDA GPU required for --include-virtual-compression / --include-lagrangian-slab (or pass --allow-cpu)"
            )

        ckpt_path = resolve_checkpoint_path(args.output_root, first_exp, args.checkpoint)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"Checkpoint not found for virtual compression: experiment={first_exp!r}, requested={args.checkpoint}"
            )

        saved_ckpt = load_checkpoint_payload(ckpt_path, map_location="cpu")
        vc_cfg = saved_ckpt["config"]  # type: ignore[assignment]
        vc_num_materials = int(vc_cfg.get("num_materials", 1))  # type: ignore[union-attr]
        vc_active, _ = build_trained_unet_from_payload(saved_ckpt, device=vc_device, prefer_ema=True)

        vc_sched = build_noise_scheduler(
            sampler="ddim",
            num_train_timesteps=int(vc_cfg["timesteps"]),  # type: ignore[index]
            schedule=str(vc_cfg["schedule"]),  # type: ignore[index]
            prediction_type=str(vc_cfg["prediction_type"]),  # type: ignore[index]
        )
        vc_use_amp = vc_device.type == "cuda"
        vc_amp_dtype = (
            torch.bfloat16
            if (vc_device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        first_lbl = next(iter(exp_map.keys()))
        first_exp_list = exp_map[first_lbl]

        for (mat, beam), grp_specs in specs_by_group_all.items():
            ref_st = lowest_state_by_group[(mat, beam)]
            ref_lv = lowest_load_by_group[(mat, beam)]
            ref_vols = real_cache[ref_st]
            target_lvs = list(
                dict.fromkeys([ref_lv, *[float(sp["load_value"]) for sp in grp_specs]])  # type: ignore[arg-type]
            )
            vc_extrap_by_group[(mat, beam)] = check_load_extrapolation(
                target_lvs, float(vc_cfg["load_min"]), float(vc_cfg["load_max"])  # type: ignore[index]
            )
            mat_id = resolve_material_id(mat) if vc_num_materials > 1 else 0
            vox_um = float(grp_specs[0]["voxel_size_um"])  # type: ignore[arg-type]
            if args.include_virtual_compression:
                vc_map = virtual_compress_volumes(
                    model=vc_active,
                    alphas_cumprod=vc_sched.alphas_cumprod,
                    source_volumes=ref_vols,
                    source_load=ref_lv,
                    target_loads=target_lvs,
                    prediction_type=str(vc_cfg["prediction_type"]),  # type: ignore[index]
                    num_steps=args.virtual_steps,
                    invert_strength=args.invert_strength,
                    guidance_scale=args.guidance_scale,
                    material_id=mat_id,
                    voxel_size_um=vox_um,
                    batch_size=min(4, int(ref_vols.shape[0])),
                    use_amp=vc_use_amp,
                    amp_dtype=vc_amp_dtype,
                )
                vc_same_load_by_group[(mat, beam)] = vc_map[ref_lv]
                for sp in grp_specs:
                    st_k = str(sp["state"])
                    lv_k = float(sp["load_value"])  # type: ignore[arg-type]
                    virtual_cache_by_state[st_k] = vc_map[lv_k]

            if args.include_lagrangian_slab:
                tall_src = tall_ref_cache[ref_st]
                for sp in grp_specs:
                    st_k = str(sp["state"])
                    lv_k = float(sp["load_value"])  # type: ignore[arg-type]
                    raw_sz = sp.get("strain_z")
                    gen_sfs = [
                        float(
                            (
                                _load_generated_volumes(
                                    args.output_root / "results" / e_n / args.samples_subdir, st_k
                                )
                                >= 1
                            ).mean()
                        )
                        for e_n in first_exp_list
                        if (args.output_root / "results" / e_n / args.samples_subdir / st_k).is_dir()
                    ]
                    target_sf_k: float | None = None
                    comp_ratio_k: float | None = None
                    if st_k == ref_st:
                        comp_ratio_k = 1.0
                        target_source = "reference_uncompressed"
                    elif gen_sfs:
                        target_sf_k = float(np.clip(np.mean(gen_sfs), 1e-3, 0.95))
                        target_source = "porousdiff_blind"
                    elif raw_sz is not None and np.isfinite(float(raw_sz)) and 0.0 <= float(raw_sz) < 0.90:  # type: ignore[arg-type]
                        comp_ratio_k = max(0.15, 1.0 - float(raw_sz))  # type: ignore[arg-type]
                        target_source = "mechanical_strain_z"
                    else:
                        target_sf_k = blind_pchip_sf_by_state[st_k]
                        target_source = "non_heldout_interp"

                    lag_vols: list[np.ndarray] = []
                    lag_infos: list[dict[str, float]] = []
                    for s_idx, rv in enumerate(tall_src):
                        lv_vol, lv_info = virtual_compress_lagrangian_slab(
                            model=vc_active,
                            alphas_cumprod=vc_sched.alphas_cumprod,
                            source_volume=rv,
                            target_load=lv_k,
                            patch_size=args.patch_size,
                            target_solid_fraction=target_sf_k,
                            compression_ratio=comp_ratio_k,
                            output_depth=args.patch_size,
                            prediction_type=str(vc_cfg["prediction_type"]),  # type: ignore[index]
                            num_steps=args.virtual_steps,
                            refine_strength=args.refine_strength,
                            guidance_scale=args.guidance_scale,
                            material_id=mat_id,
                            voxel_size_um=vox_um,
                            use_amp=vc_use_amp,
                            amp_dtype=vc_amp_dtype,
                            seed=args.seed + s_idx,
                        )
                        lag_vols.append(lv_vol)
                        lag_infos.append(lv_info)
                    lagrangian_cache_by_state[st_k] = np.stack(lag_vols, axis=0)
                    agg_lag_info: dict[str, object] = {
                        k: round(float(np.mean([inf[k] for inf in lag_infos])), 6)
                        for k in lag_infos[0]
                    }
                    agg_lag_info["target_source"] = target_source
                    agg_lag_info["uses_heldout_oracle_porosity"] = False
                    lagrangian_info_by_state[st_k] = agg_lag_info

    max_lag = min(32, args.patch_size // 2)
    report: dict[str, object] = {}
    csv_rows: list[dict[str, object]] = []
    openimpala_entries: list[dict[str, object]] = []
    tiled_audit_by_state: dict[str, object] = {}
    want_openimpala = (
        args.export_real_openimpala or args.generate_openimpala_suite or args.run_openimpala
    )

    key_metrics = [
        "solid_fraction",
        "coating_fraction",
        "ssa_pore_coating",
        "ssa_pore_coating_mc",
        "ssa_total_mc",
        "tpb_density",
        "wired_coating_fraction",
        "coating_pinch_fraction",
        "pore_anisotropy_xy_over_z",
        "geodesic_tortuosity_z",
    ]

    orthoslices_dir = out_dir / "orthoslices"
    orthoslices_dir.mkdir(parents=True, exist_ok=True)

    for spec in state_specs:
        st = str(spec["state"])
        mat = str(spec["material"])
        beam = str(spec["beamline"])
        lv = float(spec["load_value"])  # type: ignore[arg-type]
        vox = float(spec["voxel_size_um"])  # type: ignore[arg-type]
        n_ph = int(spec["num_phases"])  # type: ignore[arg-type]
        is_heldout = st in heldout_set

        real_vols = real_cache[st]
        if want_openimpala:
            for r_i, rv in enumerate(real_vols[: args.max_openimpala_per_method], start=1):
                tif_p = out_dir / "openimpala_real" / st / f"real_val_{r_i:03d}.tif"
                export_openimpala_tiff(rv, tif_p, preserve_multiphase=(n_ph == 3))
                openimpala_entries.append(
                    {
                        "method": "real",
                        "state": st,
                        "material": mat,
                        "beamline": beam,
                        "load_value": lv,
                        "tiff_path": tif_p,
                        "num_phases": n_ph,
                        "voxel_size_um": vox,
                    }
                )

        real_recs = [evaluate_multiphase_physics(v, voxel_size=vox) for v in real_vols]
        real_sum = summarize_metric_records(real_recs)
        real_s2 = _mean_s2_curves(real_vols, max_lag=max_lag)
        target_sf = float(real_sum["solid_fraction"]["mean"])
        blind_sf = blind_pchip_sf_by_state[st]

        # Construct literature Z-compression baselines from tall clean uncompressed real sub-volumes
        ref_st = lowest_state_by_group[(mat, beam)]
        base_src_vols = tall_ref_cache[ref_st]
        phi_0_src = float((base_src_vols >= 1).mean())
        mirror_frac = compute_mirror_tiled_fraction(
            source_depth=int(base_src_vols.shape[1]),
            output_depth=args.patch_size,
            initial_solid_fraction=phi_0_src,
            target_solid_fraction=max(target_sf, 1e-3),
        )
        affine_pchip_vols = np.stack(
            [
                affine_z_compress_to_target(
                    rv, target_solid_fraction=max(blind_sf, 1e-3), output_depth=args.patch_size
                )
                for rv in base_src_vols
            ],
            axis=0,
        )
        affine_vols = np.stack(
            [
                affine_z_compress_to_target(
                    rv, target_solid_fraction=max(target_sf, 1e-3), output_depth=args.patch_size
                )
                for rv in base_src_vols
            ],
            axis=0,
        )
        pillar_vols = np.stack(
            [
                pillar_pore_deletion_compress(
                    rv,
                    target_solid_fraction=max(target_sf, 1e-3),
                    output_depth=args.patch_size,
                    rng=np.random.default_rng(args.seed + i),
                )
                for i, rv in enumerate(base_src_vols)
            ],
            axis=0,
        )

        methods_vols: dict[str, np.ndarray] = {
            "noop_uncompressed": real_cache[ref_st],
            "affine_z_squash_pchip": affine_pchip_vols,
            "affine_z_squash": affine_vols,
            "pillar_pore_deletion": pillar_vols,
        }
        if st in virtual_cache_by_state:
            methods_vols["virtual_compression"] = virtual_cache_by_state[st]
        if st in lagrangian_cache_by_state:
            methods_vols["lagrangian_slab"] = lagrangian_cache_by_state[st]

        per_seed_vols_by_method: dict[str, list[np.ndarray]] = {}
        provenance_by_method: dict[str, dict[str, object]] = {}
        for lbl, exp_list in exp_map.items():
            seed_vols: list[np.ndarray] = []
            weight_sources: list[str] = []
            for exp_name in exp_list:
                samples_dir = args.output_root / "results" / exp_name / args.samples_subdir
                if (samples_dir / st).is_dir():
                    seed_vols.append(_load_generated_volumes(samples_dir, st))
                prov_path = samples_dir / "sampling_provenance.json"
                if prov_path.is_file():
                    prov = json.loads(prov_path.read_text())
                    weight_sources.append(str(prov.get("weight_source", "unknown")))

                # Optional: check >patch_size^3 tiled MultiDiffusion samples against real val/tall_patches.npy
                exp_res_dir = args.output_root / "results" / exp_name
                tiled_dirs = (
                    [exp_res_dir / args.tiled_samples_subdir]
                    if args.tiled_samples_subdir.strip()
                    else sorted(exp_res_dir.glob("samples_tiled_*"))
                )
                for t_dir in tiled_dirs:
                    if (t_dir / st).is_dir() and int(tall_ref_cache[st].shape[1]) > args.patch_size:
                        tiled_vols = _load_generated_volumes(t_dir, st)
                        tiled_audit_by_state[f"{lbl}__{st}"] = evaluate_tiled_vs_tall_reference(
                            tall_real_vols=tall_ref_cache[st],
                            tiled_pred_vols=tiled_vols,
                            voxel_size_um=vox,
                        )
            if seed_vols:
                methods_vols[lbl] = np.concatenate(seed_vols, axis=0)
                per_seed_vols_by_method[lbl] = seed_vols
                provenance_by_method[lbl] = {
                    "experiments": exp_list,
                    "num_seeds": len(seed_vols),
                    "weight_sources": weight_sources,
                    "used_non_ema_debug_weights": any(ws.lower() == "raw" for ws in weight_sources),
                }

        # Render side-by-side orthogonal slice visual check on held-out states (or compact runs)
        if is_heldout or len(state_specs) <= 8:
            panel_rows: list[tuple[str, np.ndarray]] = [
                ("Real XCT (Val)", real_vols[0]),
                ("noop_uncompressed", methods_vols["noop_uncompressed"][0]),
                ("affine_z_squash_pchip", methods_vols["affine_z_squash_pchip"][0]),
            ]
            for lbl in exp_map:
                if lbl in methods_vols:
                    panel_rows.append((lbl, methods_vols[lbl][0]))
            if "lagrangian_slab" in methods_vols:
                panel_rows.append(("lagrangian_slab", methods_vols["lagrangian_slab"][0]))
            save_orthoslice_comparison_panel(
                out_path=orthoslices_dir / f"orthoslices_{st}.png",
                state_name=st,
                load_val=lv,
                unit_label=unit_label,
                num_phases=n_ph,
                named_volumes=panel_rows,
            )

        if want_openimpala:
            for m_name, m_vols in methods_vols.items():
                if m_name == "noop_uncompressed":
                    continue  # Identical to real_cache[ref_st], already exported under openimpala_real/
                for b_i, mv_vol in enumerate(m_vols[: args.max_openimpala_per_method], start=1):
                    tif_p = out_dir / "openimpala_methods" / m_name / st / f"{m_name}_{b_i:03d}.tif"
                    export_openimpala_tiff(mv_vol, tif_p, preserve_multiphase=(n_ph == 3))
                    openimpala_entries.append(
                        {
                            "method": m_name,
                            "state": st,
                            "material": mat,
                            "beamline": beam,
                            "load_value": lv,
                            "tiff_path": tif_p,
                            "num_phases": n_ph,
                            "voxel_size_um": vox,
                        }
                    )

        noop_s2_err = _s2_rmse(real_s2, _mean_s2_curves(methods_vols["noop_uncompressed"], max_lag=max_lag))
        methods_summary: dict[str, object] = {}
        for m_name, m_vols in methods_vols.items():
            m_recs = [evaluate_multiphase_physics(v, voxel_size=vox) for v in m_vols]
            m_sum = summarize_metric_records(m_recs)
            dist_d = compute_ensemble_distribution_distances(real_recs, m_recs, keys=key_metrics)

            seed_vols_list = per_seed_vols_by_method.get(m_name, [])
            per_seed_s2: list[float] = []
            if len(seed_vols_list) >= 2:
                per_seed_sums = []
                for sv in seed_vols_list:
                    sv_recs = [evaluate_multiphase_physics(v, voxel_size=vox) for v in sv]
                    per_seed_sums.append(summarize_metric_records(sv_recs))
                    per_seed_s2.append(_s2_rmse(real_s2, _mean_s2_curves(sv, max_lag=max_lag)))
                s2_err = float(np.mean(per_seed_s2))
                s2_std = float(np.std(per_seed_s2, ddof=1))
                for mk, md in m_sum.items():
                    s_means = [ps[mk]["mean"] for ps in per_seed_sums if np.isfinite(ps[mk]["mean"])]
                    md["seed_std"] = float(np.std(s_means, ddof=1)) if len(s_means) >= 2 else 0.0
            else:
                m_s2 = _mean_s2_curves(m_vols, max_lag=max_lag)
                s2_err = _s2_rmse(real_s2, m_s2)
                s2_std = 0.0

            s2_gain_vs_noop = round(noop_s2_err - s2_err, 6)
            is_oracle_baseline = m_name in ("affine_z_squash", "pillar_pore_deletion")
            m_entry: dict[str, object] = {
                "num_volumes": int(m_vols.shape[0]),
                "num_seeds": max(1, len(seed_vols_list)),
                "uses_heldout_oracle_porosity": is_oracle_baseline,
                "s2_rmse": s2_err,
                "s2_rmse_std": s2_std,
                "s2_improvement_over_noop": s2_gain_vs_noop,
                "metrics": m_sum,
                "distribution_distances": dist_d,
            }
            if per_seed_s2:
                m_entry["per_seed_s2_rmse"] = [round(v, 6) for v in per_seed_s2]
            if m_name in provenance_by_method:
                m_entry["provenance"] = provenance_by_method[m_name]
            methods_summary[m_name] = m_entry

            row: dict[str, object] = {
                "state": st,
                "material": mat,
                "beamline": beam,
                "load_value": lv,
                "load_unit": unit_label,
                "is_heldout": is_heldout,
                "method": m_name,
                "uses_heldout_oracle_porosity": is_oracle_baseline,
                "num_seeds": max(1, len(seed_vols_list)),
                "s2_rmse": round(s2_err, 6),
                "s2_rmse_std": round(s2_std, 6),
                "s2_improvement_over_noop": s2_gain_vs_noop,
                "baseline_mirror_tiled_fraction": (
                    round(mirror_frac, 6)
                    if m_name in ("affine_z_squash", "affine_z_squash_pchip", "pillar_pore_deletion", "lagrangian_slab")
                    else 0.0
                ),
            }
            for km in key_metrics:
                r_mu = real_sum[km]["mean"]
                m_mu = m_sum[km]["mean"]
                w1_val = dist_d.get(km, {}).get("wasserstein_1", float("nan"))
                row[f"real_{km}"] = round(r_mu, 6) if np.isfinite(r_mu) else float("nan")
                row[f"pred_{km}"] = round(m_mu, 6) if np.isfinite(m_mu) else float("nan")
                row[f"abs_err_{km}"] = (
                    round(abs(m_mu - r_mu), 6)
                    if (np.isfinite(r_mu) and np.isfinite(m_mu))
                    else float("nan")
                )
                row[f"w1_{km}"] = round(w1_val, 6) if np.isfinite(w1_val) else float("nan")
            csv_rows.append(row)

        st_entry: dict[str, object] = {
            "material": mat,
            "beamline": beam,
            "load_value": lv,
            "load_unit": unit_label,
            "voxel_size_um": vox,
            "is_heldout": is_heldout,
            "reference_uncompressed_state": ref_st,
            "blind_pchip_solid_fraction": round(blind_sf, 6),
            "baseline_source_depth": int(base_src_vols.shape[1]),
            "baseline_mirror_tiled_fraction": round(mirror_frac, 6),
            "baseline_oracle_porosity_note": (
                "affine_z_squash and pillar_pore_deletion receive the held-out oracle solid_fraction; "
                "affine_z_squash_pchip uses zero-leakage PCHIP interpolation from non-heldout states; "
                "noop_uncompressed evaluates the unmodified lowest-load scan directly."
            ),
            "real": {"num_volumes": int(real_vols.shape[0]), "metrics": real_sum},
            "methods": methods_summary,
        }
        if st in virtual_cache_by_state:
            vc_diag = dict(
                compute_virtual_compression_fidelity(
                    source_volumes=real_cache[ref_st],
                    compressed_volumes=virtual_cache_by_state[st],
                    same_load_reconstructions=vc_same_load_by_group.get((mat, beam)),
                    is_target_same_as_source=(st == ref_st),
                )
            )
            vc_diag.update(vc_extrap_by_group.get((mat, beam), {}))
            vc_diag["noop_s2_rmse"] = round(noop_s2_err, 6)
            vc_diag["s2_improvement_over_noop"] = methods_summary["virtual_compression"][  # type: ignore[index]
                "s2_improvement_over_noop"
            ]
            st_entry["virtual_compression_diagnostics"] = vc_diag
        if st in lagrangian_cache_by_state:
            lag_diag: dict[str, object] = dict(
                compute_virtual_compression_fidelity(
                    source_volumes=base_src_vols,
                    compressed_volumes=lagrangian_cache_by_state[st],
                    same_load_reconstructions=lagrangian_cache_by_state.get(ref_st),
                    is_target_same_as_source=(st == ref_st),
                )
            )
            lag_diag.update(lagrangian_info_by_state.get(st, {}))
            lag_diag.update(vc_extrap_by_group.get((mat, beam), {}))
            lag_diag["noop_s2_rmse"] = round(noop_s2_err, 6)
            lag_diag["s2_improvement_over_noop"] = methods_summary["lagrangian_slab"][  # type: ignore[index]
                "s2_improvement_over_noop"
            ]
            st_entry["lagrangian_slab_diagnostics"] = lag_diag
        report[st] = st_entry
        print(
            f"[{st} | {mat} ({beam}) | heldout={is_heldout}] real φ_s={target_sf:.4f} | "
            + " | ".join(
                f"{m}: s2_rmse={methods_summary[m]['s2_rmse']:.4f}"  # type: ignore[index]
                for m in methods_summary
            ),
            flush=True,
        )

    retention_diag = compute_coating_retention_diagnostics(report)
    with (out_dir / "coating_retention_diagnostics.json").open("w") as f:
        json.dump(retention_diag, f, indent=2)

    if tiled_audit_by_state:
        with (out_dir / "tiled_vs_tall_reference_audit.json").open("w") as f:
            json.dump(tiled_audit_by_state, f, indent=2)

    with (out_dir / "beamtime_multiplier_report.json").open("w") as f:
        json.dump(report, f, indent=2)

    if csv_rows:
        with (out_dir / "baseline_vs_porousdiff_table.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    oi_parity_csv = out_dir / "openimpala_transport_parity.csv"
    if want_openimpala and openimpala_entries:
        suite_info = generate_openimpala_job_suite(
            tiff_entries=openimpala_entries,
            suite_dir=out_dir / "openimpala_suite",
            template_ini=args.openimpala_template_ini,
            include_hetero_solid=True,
        )
        print(
            f"Generated OpenImpala batch suite ({suite_info['num_jobs']} jobs) -> {suite_info['script_path']}",
            flush=True,
        )
        if args.run_openimpala:
            if not has_openimpala_python():
                raise RuntimeError(
                    "--run-openimpala requested, but the 'openimpala' Python package is not installed."
                )
            oi_rows = run_openimpala_python_suite(
                tiff_entries=openimpala_entries,
                suite_dir=out_dir / "openimpala_suite",
                out_csv=oi_parity_csv,
                include_hetero_solid=True,
            )
            print(
                f"Executed OpenImpala v5.2 in-process ({len(oi_rows)} phase solves) -> {oi_parity_csv}",
                flush=True,
            )
        elif (out_dir / "openimpala_suite" / "outputs").is_dir():
            parse_openimpala_results(
                suite_dir=out_dir / "openimpala_suite",
                out_csv=oi_parity_csv,
            )

    if args.xrd_csv is not None:
        xrd_summary = correlate_xrd_with_microstructure(
            xrd_csv_path=args.xrd_csv,
            benchmark_report=report,
            out_dir=out_dir / "diad_xrd_analysis",
        )
        print(
            f"Saved DIAD XRD correlation ({xrd_summary['num_matched_states']} states) -> {out_dir / 'diad_xrd_analysis'}",
            flush=True,
        )

    # Plot Real XCT vs Baselines vs PorousDiff across loads per material
    materials = sorted({str(s["material"]) for s in state_specs})
    fig, axes = plt.subplots(len(materials), 3, figsize=(14, 4.0 * len(materials)), squeeze=False)
    plot_Specs = [
        ("pore_anisotropy_xy_over_z", "Pore Chord Anisotropy (XY / Z)"),
        ("geodesic_tortuosity_z", "Through-Plane Geodesic Tortuosity τ_Z"),
        ("ssa_pore_coating_mc", "Active Coating EASA (Marching Cubes, 1/µm)"),
    ]

    for r_idx, mat in enumerate(materials):
        mat_states = [str(s["state"]) for s in state_specs if str(s["material"]) == mat]
        loads = [float(report[st]["load_value"]) for st in mat_states]  # type: ignore[index]

        for c_idx, (m_key, m_label) in enumerate(plot_Specs):
            ax = axes[r_idx, c_idx]
            real_y = [report[st]["real"]["metrics"][m_key]["mean"] for st in mat_states]  # type: ignore[index]
            ax.plot(loads, real_y, "-o", color="black", lw=2.0, label="Real XCT (Val)")

            all_methods = list(report[mat_states[0]]["methods"].keys())  # type: ignore[index]
            palette = ["tab:purple", "tab:cyan", "tab:gray", "tab:orange", "tab:blue", "tab:green", "tab:red"]
            for m_i, m_name in enumerate(all_methods):
                my = [
                    report[st]["methods"][m_name]["metrics"][m_key]["mean"]  # type: ignore[index]
                    for st in mat_states
                    if m_name in report[st]["methods"]  # type: ignore[index]
                ]
                my_err = [
                    float(report[st]["methods"][m_name]["metrics"][m_key].get("seed_std", 0.0))  # type: ignore[index]
                    for st in mat_states
                    if m_name in report[st]["methods"]  # type: ignore[index]
                ]
                mx = [
                    float(report[st]["load_value"])  # type: ignore[index]
                    for st in mat_states
                    if m_name in report[st]["methods"]  # type: ignore[index]
                ]
                is_base = m_name in (
                    "noop_uncompressed",
                    "affine_z_squash_pchip",
                    "affine_z_squash",
                    "pillar_pore_deletion",
                )
                fmt = ":d" if m_name == "noop_uncompressed" else ("--s" if is_base else "-^")
                col = palette[m_i % len(palette)]
                if any(e > 0.0 for e in my_err):
                    ax.errorbar(mx, my, yerr=my_err, fmt=fmt, color=col, lw=1.5, capsize=3, label=m_name)
                else:
                    ax.plot(mx, my, fmt, color=col, lw=1.5, label=m_name)

            ax.set_title(f"{mat} — {m_label}", fontsize=10)
            ax.set_xlabel(f"Compressive Load / Stress ({unit_label})")
            ax.grid(True, alpha=0.3)
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=8)

    fig.suptitle("Real Held-Out Synchrotron XCT vs. Numerical Z-Compression vs. PorousDiff", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "beamtime_multiplier_comparison.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / "beamtime_multiplier_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    if heldout_set:
        target_m = args.gate1_method.strip() if args.gate1_method.strip() else next(iter(exp_map.keys()))
        oi_lkp = load_openimpala_lookup(oi_parity_csv) if oi_parity_csv.is_file() else None
        g1_verdict = evaluate_gate1_verdict(
            report=report,
            heldout_states=heldout_set,
            target_method=target_m,
            oi_lookup=oi_lkp,
            max_rel_sf_err=args.gate1_max_rel_sf_err,
            max_rel_aniso_err=args.gate1_max_rel_aniso_err,
            max_rel_tau_err=args.gate1_max_rel_tau_err,
            require_beat_affine_pchip=(not args.no_gate1_beat_affine),
        )
        (out_dir / "gate1_verdict.json").write_text(json.dumps(g1_verdict, indent=2))
        if args.assert_gate1:
            if not bool(g1_verdict["passed"]):
                for fail_msg in g1_verdict["failures"]:  # type: ignore[attr-defined]
                    print(f"Gate 1 FAILED: {fail_msg}", file=sys.stderr, flush=True)
                sys.exit(1)
            print(f"Gate 1 PASSED on held-out states {sorted(heldout_set)}.", flush=True)

    print(f"Saved Beamtime Multiplier benchmark -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
