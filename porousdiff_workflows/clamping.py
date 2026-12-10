"""Series-resistance FoM and 1D Newman-Tobias ASR clamping sensitivity workflows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from porousdiff.baselines import affine_z_compress_to_target, pillar_pore_deletion_compress
from porousdiff.data import (
    ScanSpec,
    decode_channels_to_phases,
    load_scan_specs,
    load_split_patches,
    load_tall_or_split_patches,
    resolve_checkpoint_path,
    resolve_material_id,
    resolve_patch_split_dir,
    resolve_use_stress_kpa_from_checkpoints,
)
from porousdiff.metrics import CAUCHY_CROFTON_3D_FACTOR, evaluate_multiphase_physics
from porousdiff.models import (
    ContinuousLoadConditionedUNet,
    build_noise_scheduler,
    build_trained_unet_from_payload,
    load_checkpoint_payload,
)
from porousdiff.preprocessing import infer_material_name
from porousdiff_workflows.transport import (
    compute_openimpala_volume_transport,
    has_openimpala_python,
)

NEWMAN_REGIMES: dict[str, dict[str, float]] = {
    "kinetics_limited": {
        "kappa_bulk_s_cm": 0.08,
        "sigma_bulk_s_cm": 2.0,
        "r_ct_ohm_cm2": 6.0,
        "r_mt_ohm_cm2": 0.01,
        "pump_penalty_ohm_cm2_um2_cm": 0.0,
    },
    "balanced": {
        "kappa_bulk_s_cm": 0.05,
        "sigma_bulk_s_cm": 2.0,
        "r_ct_ohm_cm2": 2.5,
        "r_mt_ohm_cm2": 0.05,
        "pump_penalty_ohm_cm2_um2_cm": 0.0,
    },
    "mass_transport_limited": {
        "kappa_bulk_s_cm": 0.025,
        "sigma_bulk_s_cm": 2.0,
        "r_ct_ohm_cm2": 0.8,
        "r_mt_ohm_cm2": 0.22,
        "pump_penalty_ohm_cm2_um2_cm": 0.0,
    },
    "flow_pumped_sensitivity": {
        "kappa_bulk_s_cm": 0.05,
        "sigma_bulk_s_cm": 2.0,
        "r_ct_ohm_cm2": 2.5,
        "r_mt_ohm_cm2": 0.05,
        "pump_penalty_ohm_cm2_um2_cm": 1.5e-3,
    },
}

SIMPLEX_WEIGHT_GRID: tuple[tuple[float, float, float], ...] = (
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.35, 0.35, 0.30),
    (0.60, 0.20, 0.20),
    (0.20, 0.60, 0.20),
    (0.20, 0.20, 0.60),
    (0.50, 0.35, 0.15),
    (0.50, 0.15, 0.35),
    (0.35, 0.50, 0.15),
    (0.15, 0.50, 0.35),
    (0.35, 0.15, 0.50),
    (0.15, 0.35, 0.50),
)


def parse_experiment_specs(entries: Sequence[str]) -> dict[str, list[str]]:
    """Parse `label=exp_s1,exp_s2` CLI tokens into `{label: [exp_names]}`."""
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


def load_openimpala_records(
    csv_path: Path,
) -> dict[tuple[str, str], list[dict[str, float]]]:
    """Group `openimpala_transport_parity.csv` rows by `(method, state)` into per-realization dicts."""
    if not csv_path.is_file():
        return {}
    per_stem: dict[tuple[str, str], dict[str, dict[str, list[float]]]] = {}
    fallback_counters: dict[tuple[str, str, str], int] = {}

    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            method = str(row.get("method", "")).strip()
            state = str(row.get("state", "")).strip()
            phase = str(row.get("transport_phase", "")).strip().lower()
            raw_deff = row.get("d_eff_z")
            if not method or not state or raw_deff is None or not str(raw_deff).strip():
                continue
            try:
                val = float(str(raw_deff).strip())
            except ValueError:
                continue
            if not np.isfinite(val):
                continue

            if "pore" in phase or "ion" in phase:
                slot = "pore_d_eff_z"
            elif "hetero" in phase:
                slot = "solid_hetero_sigma_eff_z"
            elif "carbon" in phase or "solid" in phase or "elec" in phase:
                slot = "solid_sigma_eff_z"
            else:
                continue

            job_id = str(row.get("job_id", "")).strip()
            parts = job_id.split("__") if job_id else []
            if len(parts) >= 4 and parts[0] == method and parts[1] == state:
                stem = "__".join(parts[2:-1])
            else:
                cnt_key = (method, state, slot)
                seq_i = fallback_counters.get(cnt_key, 0) + 1
                fallback_counters[cnt_key] = seq_i
                stem = f"sample_{seq_i:04d}"

            state_map = per_stem.setdefault((method, state), {})
            stem_bucket = state_map.setdefault(
                stem,
                {"pore_d_eff_z": [], "solid_sigma_eff_z": [], "solid_hetero_sigma_eff_z": []},
            )
            stem_bucket[slot].append(val)

    out: dict[tuple[str, str], list[dict[str, float]]] = {}
    for key, stem_map in per_stem.items():
        recs: list[dict[str, float]] = []
        for stem in sorted(stem_map.keys()):
            vals = stem_map[stem]
            rec: dict[str, float] = {}
            for slot_k in ("pore_d_eff_z", "solid_hetero_sigma_eff_z", "solid_sigma_eff_z"):
                if vals[slot_k]:
                    rec[slot_k] = float(np.mean(vals[slot_k]))
            if rec:
                recs.append(rec)
        if recs:
            out[key] = recs
    return out


def load_openimpala_lookup(
    csv_path: Path,
) -> dict[tuple[str, str], dict[str, float]]:
    """Group `openimpala_transport_parity.csv` rows by `(method, state)` into mean transport dicts."""
    records_map = load_openimpala_records(csv_path)
    lookup: dict[tuple[str, str], dict[str, float]] = {}
    for key, recs in records_map.items():
        agg: dict[str, float] = {}
        for field in ("pore_d_eff_z", "solid_hetero_sigma_eff_z", "solid_sigma_eff_z"):
            fvals = [r[field] for r in recs if field in r and np.isfinite(r[field])]
            if fvals:
                agg[field] = float(np.mean(fvals))
        if agg:
            lookup[key] = agg
    return lookup


def _carman_kozeny_permeability(
    chord_voxels: float,
    voxel_size_um: float,
    porosity: float,
    tortuosity: float,
) -> float:
    chord_um = chord_voxels * voxel_size_um
    if np.isfinite(tortuosity) and tortuosity >= 1.0 and porosity > 1e-4 and chord_um > 0.0:
        denom = 180.0 * max((1.0 - porosity) ** 2, 1e-5) * (tortuosity**2)
        return float((porosity**3) * (chord_um**2) / denom)
    return 0.0


def compute_transport_and_fom_record(
    phys_metrics: Mapping[str, float],
    openimpala_metrics: Mapping[str, float] | None = None,
    voxel_size_um: float = 1.0,
    strain_z: float | None = None,
    ssa_mode: str = "marching_cubes",
    use_cauchy_crofton_ssa: bool | None = None,
    tpb_ribbon_weight: float = 0.0,
) -> dict[str, float]:
    """Compute ionic, electronic, hydraulic, and active-area observables for one 3D realization."""
    eff_ssa_mode = (
        ("cauchy_crofton" if use_cauchy_crofton_ssa else "raw")
        if use_cauchy_crofton_ssa is not None
        else ssa_mode
    )
    if eff_ssa_mode not in ("marching_cubes", "cauchy_crofton", "raw"):
        raise ValueError(f"ssa_mode must be 'marching_cubes', 'cauchy_crofton', or 'raw', got {eff_ssa_mode!r}")

    sf = float(phys_metrics.get("solid_fraction", 0.0))
    porosity = float(phys_metrics.get("porosity", max(0.0, 1.0 - sf)))
    coat_frac = float(phys_metrics.get("coating_fraction", 0.0))
    tau_pore_z = float(phys_metrics.get("geodesic_tortuosity_z", float("nan")))
    tau_pore_y = float(phys_metrics.get("geodesic_tortuosity_y", float("nan")))
    tau_pore_x = float(phys_metrics.get("geodesic_tortuosity_x", float("nan")))
    tau_solid_z = float(phys_metrics.get("geodesic_solid_tortuosity_z", float("nan")))

    if openimpala_metrics and "pore_d_eff_z" in openimpala_metrics and np.isfinite(openimpala_metrics["pore_d_eff_z"]):
        d_eff_pore_z = float(max(0.0, openimpala_metrics["pore_d_eff_z"]))
        used_openimpala = 1.0
    elif np.isfinite(tau_pore_z) and tau_pore_z >= 1.0:
        d_eff_pore_z = float(porosity / (tau_pore_z**2))
        used_openimpala = 0.0
    else:
        d_eff_pore_z = 0.0
        used_openimpala = 0.0

    if used_openimpala > 0.5 and porosity > 1e-6:
        variational_bound_ok = float(d_eff_pore_z <= porosity + 1e-3)
        if np.isfinite(tau_pore_z) and tau_pore_z >= 1.0:
            constriction_factor_z = float(d_eff_pore_z * (tau_pore_z**2) / porosity)
        else:
            constriction_factor_z = 0.0 if d_eff_pore_z == 0.0 else float("nan")
    else:
        variational_bound_ok = float("nan")
        constriction_factor_z = float("nan")

    is_coated = coat_frac > 1e-6 or float(phys_metrics.get("ssa_pore_coating", 0.0)) > 1e-6
    wired_frac = float(phys_metrics.get("wired_coating_fraction", phys_metrics.get("solid_connected_fraction", 1.0)))
    solid_conn = float(phys_metrics.get("solid_connected_fraction", 1.0))
    elec_factor = wired_frac if is_coated else solid_conn

    if (
        openimpala_metrics
        and "solid_hetero_sigma_eff_z" in openimpala_metrics
        and np.isfinite(openimpala_metrics["solid_hetero_sigma_eff_z"])
    ):
        sigma_eff_solid_z = float(max(0.0, openimpala_metrics["solid_hetero_sigma_eff_z"]))
    elif (
        openimpala_metrics
        and "solid_sigma_eff_z" in openimpala_metrics
        and np.isfinite(openimpala_metrics["solid_sigma_eff_z"])
    ):
        sigma_eff_solid_z = float(max(0.0, openimpala_metrics["solid_sigma_eff_z"]))
    elif np.isfinite(tau_solid_z) and tau_solid_z >= 1.0:
        sigma_eff_solid_z = float(sf * elec_factor / (tau_solid_z**2))
    else:
        sigma_eff_solid_z = float((sf**1.8) * elec_factor * 0.25)

    vox_safe = max(float(voxel_size_um), 1e-4)
    perm_ck_um2 = _carman_kozeny_permeability(float(phys_metrics.get("pore_chord_z", 0.0)), vox_safe, porosity, tau_pore_z)
    kx = _carman_kozeny_permeability(float(phys_metrics.get("pore_chord_x", 0.0)), vox_safe, porosity, tau_pore_x)
    ky = _carman_kozeny_permeability(float(phys_metrics.get("pore_chord_y", 0.0)), vox_safe, porosity, tau_pore_y)
    xy_vals = [v for v in (kx, ky) if v > 0.0]
    perm_ck_xy_um2 = float(np.mean(xy_vals)) if xy_vals else perm_ck_um2

    ssa_coat_raw = float(phys_metrics.get("ssa_pore_coating", 0.0))
    ssa_coat_cc = float(phys_metrics.get("ssa_pore_coating_cc", ssa_coat_raw * CAUCHY_CROFTON_3D_FACTOR))
    ssa_coat_mc = float(phys_metrics.get("ssa_pore_coating_mc", ssa_coat_cc))
    tpb = float(phys_metrics.get("tpb_density", 0.0))
    ssa_total_raw = float(phys_metrics.get("ssa_total", 0.0))
    ssa_total_cc = float(phys_metrics.get("ssa_total_cc", ssa_total_raw * CAUCHY_CROFTON_3D_FACTOR))
    ssa_total_mc = float(phys_metrics.get("ssa_total_mc", ssa_total_cc))
    tpb_add = float(tpb_ribbon_weight) * vox_safe * tpb * wired_frac

    if is_coated:
        active_interface_raw = float(ssa_coat_raw * wired_frac + tpb_add)
        active_interface_cc = float(ssa_coat_cc * wired_frac + tpb_add)
        active_interface_mc = float(ssa_coat_mc * wired_frac + tpb_add)
    else:
        active_interface_raw = float(ssa_total_raw * solid_conn)
        active_interface_cc = float(ssa_total_cc * solid_conn)
        active_interface_mc = float(ssa_total_mc * solid_conn)

    active_by_mode = {
        "marching_cubes": active_interface_mc,
        "cauchy_crofton": active_interface_cc,
        "raw": active_interface_raw,
    }
    raw_sz = strain_z if strain_z is not None else phys_metrics.get("strain_z", float("nan"))
    strain_val = float(raw_sz) if (raw_sz is not None and np.isfinite(raw_sz)) else float("nan")

    return {
        "solid_fraction": sf,
        "porosity": porosity,
        "strain_z": strain_val,
        "d_eff_pore_z": d_eff_pore_z,
        "constriction_factor_z": constriction_factor_z,
        "variational_bound_ok": variational_bound_ok,
        "sigma_eff_solid_z": sigma_eff_solid_z,
        "permeability_ck_um2": perm_ck_um2,
        "permeability_ck_xy_um2": perm_ck_xy_um2,
        "active_wired_interface": active_by_mode[eff_ssa_mode],
        "active_wired_interface_mc": active_interface_mc,
        "active_wired_interface_cc": active_interface_cc,
        "active_wired_interface_raw": active_interface_raw,
        "wired_coating_fraction": wired_frac if is_coated else solid_conn,
        "tpb_density": tpb,
        "z_pinch_contact_density": float(phys_metrics.get("z_pinch_contact_density", 0.0)),
        "coating_pinch_fraction": float(phys_metrics.get("coating_pinch_fraction", 0.0)),
        "used_openimpala": used_openimpala,
    }


def _evaluate_harmonic_fom_curve(
    loads: np.ndarray,
    d_eff: np.ndarray,
    sigma_eff: np.ndarray,
    active_if: np.ndarray,
    grid_loads: np.ndarray,
    weights: tuple[float, float, float],
    norm_scales: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    w_ion, w_elec, w_kin = weights
    w_sum = max(w_ion + w_elec + w_kin, 1e-8)
    w_ion, w_elec, w_kin = w_ion / w_sum, w_elec / w_sum, w_kin / w_sum

    scales = (
        (
            float(max(np.max(d_eff), 1e-8)),
            float(max(np.max(sigma_eff), 1e-8)),
            float(max(np.max(active_if), 1e-8)),
        )
        if norm_scales is None
        else norm_scales
    )

    ion_n = np.clip(d_eff / scales[0], 0.0, None)
    elec_n = np.clip(sigma_eff / scales[1], 0.0, None)
    kin_n = np.clip(active_if / scales[2], 0.0, None)

    if loads.size >= 2:
        ion_g = np.clip(PchipInterpolator(loads, ion_n)(grid_loads), 0.0, None)
        elec_g = np.clip(PchipInterpolator(loads, elec_n)(grid_loads), 0.0, None)
        kin_g = np.clip(PchipInterpolator(loads, kin_n)(grid_loads), 0.0, None)
    else:
        ion_g = np.full_like(grid_loads, ion_n[0])
        elec_g = np.full_like(grid_loads, elec_n[0])
        kin_g = np.full_like(grid_loads, kin_n[0])

    eps = 1e-4
    fom_grid = 1.0 / (w_ion / (ion_g + eps) + w_elec / (elec_g + eps) + w_kin / (kin_g + eps))
    return fom_grid, ion_g, elec_g, kin_g, scales


def evaluate_newman_asr_curve(
    loads: np.ndarray,
    d_eff: np.ndarray,
    sigma_eff: np.ndarray,
    active_if_um: np.ndarray,
    solid_frac: np.ndarray,
    perm_um2: np.ndarray,
    z_pinch: np.ndarray,
    strain_z: np.ndarray,
    grid_loads: np.ndarray,
    uncompressed_thickness_cm: float = 0.30,
    kappa_bulk_s_cm: float = 0.05,
    sigma_bulk_s_cm: float = 2.0,
    r_ct_ohm_cm2: float = 2.5,
    r_mt_ohm_cm2: float = 0.05,
    r_contact_base_ohm_cm2: float = 0.04,
    contact_mode: str = "heuristic_pinch",
    pump_penalty_ohm_cm2_um2_cm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Newman & Tobias porous-electrode ASR (`Ohm * cm^2`) on `grid_loads`."""
    if contact_mode not in ("heuristic_pinch", "constant", "zero"):
        raise ValueError(f"contact_mode must be 'heuristic_pinch', 'constant', or 'zero', got {contact_mode!r}")
    l0_cm = max(float(uncompressed_thickness_cm), 1e-3)
    ref_sf = float(max(np.min(solid_frac), 1e-3))

    thick_discrete = np.empty_like(loads, dtype=np.float64)
    for i in range(loads.size):
        sz = float(strain_z[i])
        if np.isfinite(sz) and 0.0 <= sz < 0.90:
            thick_discrete[i] = l0_cm * (1.0 - sz)
        else:
            thick_discrete[i] = l0_cm * np.clip(ref_sf / max(float(solid_frac[i]), 1e-3), 0.20, 1.0)

    def _interp(vals: np.ndarray, floor: float) -> np.ndarray:
        if loads.size >= 2:
            return np.clip(PchipInterpolator(loads, vals)(grid_loads), floor, None)
        return np.full_like(grid_loads, max(float(vals[0]), floor), dtype=np.float64)

    d_g = _interp(d_eff, 1e-6)
    s_g = _interp(sigma_eff, 1e-6)
    a_cm_inv = _interp(active_if_um * 1e4, 1e-2)
    sf_g = _interp(solid_frac, 1e-3)
    k_g = _interp(perm_um2, 1e-5)
    zp_g = _interp(z_pinch, 0.0)
    l_cm = np.clip(_interp(thick_discrete, 0.05 * l0_cm), 0.05 * l0_cm, l0_cm)

    r_ion = 1.0 / np.maximum(kappa_bulk_s_cm * d_g, 1e-6)
    r_elec = 1.0 / np.maximum(sigma_bulk_s_cm * s_g, 1e-6)
    r_kin = r_ct_ohm_cm2 / np.maximum(a_cm_inv, 1e-2)

    r_sum = r_ion + r_elec
    nu = l_cm * np.sqrt(r_sum / np.maximum(r_kin, 1e-12))

    r_tl = np.empty_like(grid_loads, dtype=np.float64)
    small = nu < 1e-3
    if np.any(small):
        r_tl[small] = r_kin[small] / np.maximum(l_cm[small], 1e-6) + l_cm[small] * r_sum[small] / 3.0
    if np.any(~small):
        nu_b = nu[~small]
        ri_b, re_b, rk_b, rs_b, l_b = r_ion[~small], r_elec[~small], r_kin[~small], r_sum[~small], l_cm[~small]
        e1 = np.exp(-nu_b)
        e2 = e1 * e1
        denom = np.maximum(1.0 - e2, 1e-15)
        coth_nu = (1.0 + e2) / denom
        csch_nu = 2.0 * e1 / denom
        r_tl[~small] = (l_b * ri_b * re_b) / rs_b + (
            np.sqrt(rk_b) * ((ri_b**2 + re_b**2) * coth_nu + 2.0 * ri_b * re_b * csch_nu)
        ) / (rs_b**1.5)

    r_mt = r_mt_ohm_cm2 * (l_cm / l0_cm) / np.maximum(d_g, 1e-6)
    if contact_mode == "heuristic_pinch":
        r_contact = r_contact_base_ohm_cm2 / np.maximum(sf_g + 2.0 * zp_g, 0.02)
    elif contact_mode == "constant":
        r_contact = np.full_like(grid_loads, float(r_contact_base_ohm_cm2), dtype=np.float64)
    else:
        r_contact = np.zeros_like(grid_loads, dtype=np.float64)
    r_pump = (
        pump_penalty_ohm_cm2_um2_cm / np.maximum(k_g * l_cm, 1e-4)
        if pump_penalty_ohm_cm2_um2_cm > 0.0
        else np.zeros_like(grid_loads, dtype=np.float64)
    )
    return r_tl + r_mt + r_contact + r_pump, l_cm


def _aggregate_load_means(
    records_by_load: Mapping[float, Sequence[Mapping[str, float]]],
    sorted_loads: list[float],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    loads_arr = np.asarray(sorted_loads, dtype=np.float64)
    mean_d_eff = np.asarray([np.mean([float(r["d_eff_pore_z"]) for r in records_by_load[lv]]) for lv in sorted_loads])
    mean_sigma = np.asarray([np.mean([float(r["sigma_eff_solid_z"]) for r in records_by_load[lv]]) for lv in sorted_loads])
    mean_active = np.asarray([np.mean([float(r["active_wired_interface"]) for r in records_by_load[lv]]) for lv in sorted_loads])
    mean_perm = np.asarray([np.mean([float(r["permeability_ck_um2"]) for r in records_by_load[lv]]) for lv in sorted_loads])
    mean_perm_xy = np.asarray(
        [
            np.mean([float(r.get("permeability_ck_xy_um2", r["permeability_ck_um2"])) for r in records_by_load[lv]])
            for lv in sorted_loads
        ]
    )
    mean_sf = np.asarray([np.mean([float(r.get("solid_fraction", 0.15)) for r in records_by_load[lv]]) for lv in sorted_loads])
    mean_zpinch = np.asarray(
        [np.mean([float(r.get("z_pinch_contact_density", 0.0)) for r in records_by_load[lv]]) for lv in sorted_loads]
    )
    mean_strain = np.empty_like(loads_arr)
    for i, lv in enumerate(sorted_loads):
        fin = [float(r.get("strain_z", float("nan"))) for r in records_by_load[lv]]
        fin = [v for v in fin if np.isfinite(v)]
        mean_strain[i] = float(np.mean(fin)) if fin else float("nan")
    return loads_arr, mean_d_eff, mean_sigma, mean_active, mean_perm, mean_perm_xy, mean_sf, mean_zpinch, mean_strain


def _bootstrap_clamping_curves(
    *,
    records_by_load: Mapping[float, Sequence[Mapping[str, float]]],
    sorted_loads: list[float],
    loads_arr: np.ndarray,
    mean_strain: np.ndarray,
    grid_loads: np.ndarray,
    weights: tuple[float, float, float],
    scales: tuple[float, float, float],
    uncompressed_thickness_cm: float,
    n_bootstrap: int,
    seed: int,
    fom_grid: np.ndarray,
    asr_grid: np.ndarray,
    opt_load: float,
    opt_load_asr: float,
) -> tuple[float, float, np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    can_bootstrap = any(len(records_by_load[lv]) > 1 for lv in sorted_loads) and n_bootstrap > 0
    if not can_bootstrap:
        return (
            opt_load,
            opt_load,
            fom_grid.copy(),
            fom_grid.copy(),
            opt_load_asr,
            opt_load_asr,
            asr_grid.copy(),
            asr_grid.copy(),
        )

    boot_opt_loads: list[float] = []
    boot_curves: list[np.ndarray] = []
    boot_opt_loads_asr: list[float] = []
    boot_asr_curves: list[np.ndarray] = []

    for _ in range(int(n_bootstrap)):
        b_deff = np.empty_like(loads_arr)
        b_sig = np.empty_like(loads_arr)
        b_act = np.empty_like(loads_arr)
        b_sf = np.empty_like(loads_arr)
        b_perm = np.empty_like(loads_arr)
        b_zp = np.empty_like(loads_arr)
        for i, lv in enumerate(sorted_loads):
            recs = records_by_load[lv]
            n_r = len(recs)
            pick = rng.integers(0, n_r, size=n_r)
            b_deff[i] = np.mean([float(recs[j]["d_eff_pore_z"]) for j in pick])
            b_sig[i] = np.mean([float(recs[j]["sigma_eff_solid_z"]) for j in pick])
            b_act[i] = np.mean([float(recs[j]["active_wired_interface"]) for j in pick])
            b_sf[i] = np.mean([float(recs[j].get("solid_fraction", 0.15)) for j in pick])
            b_perm[i] = np.mean(
                [float(recs[j].get("permeability_ck_xy_um2", recs[j].get("permeability_ck_um2", 1.0))) for j in pick]
            )
            b_zp[i] = np.mean([float(recs[j].get("z_pinch_contact_density", 0.0)) for j in pick])

        b_fom, _, _, _, _ = _evaluate_harmonic_fom_curve(
            loads_arr, b_deff, b_sig, b_act, grid_loads, weights=weights, norm_scales=scales
        )
        boot_opt_loads.append(float(grid_loads[int(np.argmax(b_fom))]))
        boot_curves.append(b_fom)

        b_asr, _ = evaluate_newman_asr_curve(
            loads_arr,
            b_deff,
            b_sig,
            b_act,
            b_sf,
            b_perm,
            b_zp,
            mean_strain,
            grid_loads,
            uncompressed_thickness_cm=uncompressed_thickness_cm,
        )
        boot_opt_loads_asr.append(float(grid_loads[int(np.argmin(b_asr))]))
        boot_asr_curves.append(b_asr)

    curve_stack = np.stack(boot_curves, axis=0)
    asr_stack = np.stack(boot_asr_curves, axis=0)
    return (
        float(np.percentile(boot_opt_loads, 2.5)),
        float(np.percentile(boot_opt_loads, 97.5)),
        np.percentile(curve_stack, 2.5, axis=0),
        np.percentile(curve_stack, 97.5, axis=0),
        float(np.percentile(boot_opt_loads_asr, 2.5)),
        float(np.percentile(boot_opt_loads_asr, 97.5)),
        np.percentile(asr_stack, 2.5, axis=0),
        np.percentile(asr_stack, 97.5, axis=0),
    )


def _grid_resolution_stats(loads_arr: np.ndarray, target_lv: float) -> tuple[float, float]:
    if loads_arr.size <= 1:
        return float(loads_arr[0]), 0.0
    idx_near = int(np.argmin(np.abs(loads_arr - target_lv)))
    gaps: list[float] = []
    if idx_near > 0:
        gaps.append(float(loads_arr[idx_near] - loads_arr[idx_near - 1]))
    if idx_near + 1 < loads_arr.size:
        gaps.append(float(loads_arr[idx_near + 1] - loads_arr[idx_near]))
    return float(loads_arr[idx_near]), 0.5 * max(gaps)


def find_optimal_clamping_pressure(
    records_by_load: Mapping[float, Sequence[Mapping[str, float]]],
    weights: tuple[float, float, float] = (0.35, 0.35, 0.30),
    grid_points: int = 201,
    n_bootstrap: int = 200,
    seed: int = 42,
    norm_scales: tuple[float, float, float] | None = None,
    uncompressed_thickness_cm: float = 0.30,
    allow_mixed_estimators: bool = False,
) -> dict[str, object]:
    """Evaluate clamping-pressure `sigma*` curves and regime sensitivities across discrete loads."""
    sorted_loads = sorted(float(k) for k in records_by_load.keys() if records_by_load[k])
    if not sorted_loads:
        raise ValueError("records_by_load must contain at least one non-empty load level")

    oi_per_load = [
        float(np.mean([float(r.get("used_openimpala", 0.0)) for r in records_by_load[lv]]))
        for lv in sorted_loads
    ]
    n_oi_loads = sum(1 for v in oi_per_load if v > 0.5)
    if 0 < n_oi_loads < len(sorted_loads) and not allow_mixed_estimators:
        raise ValueError(
            f"Refusing to mix OpenImpala ({n_oi_loads}/{len(sorted_loads)} loads) and geodesic surrogate "
            "transport estimates on the same clamping-pressure curve. Run OpenImpala across all loads "
            "or pass allow_mixed_estimators=True."
        )
    estimator_mode = (
        "openimpala"
        if n_oi_loads == len(sorted_loads)
        else ("mixed" if n_oi_loads > 0 else "geodesic_surrogate")
    )

    (
        loads_arr,
        mean_d_eff,
        mean_sigma,
        mean_active,
        mean_perm,
        mean_perm_xy,
        mean_sf,
        mean_zpinch,
        mean_strain,
    ) = _aggregate_load_means(records_by_load, sorted_loads)

    grid_loads = (
        np.linspace(sorted_loads[0], sorted_loads[-1], max(11, int(grid_points)))
        if (len(sorted_loads) >= 2 and sorted_loads[-1] > sorted_loads[0])
        else loads_arr.copy()
    )

    fom_grid, ion_g, elec_g, kin_g, scales = _evaluate_harmonic_fom_curve(
        loads_arr, mean_d_eff, mean_sigma, mean_active, grid_loads, weights=weights, norm_scales=norm_scales
    )
    best_idx = int(np.argmax(fom_grid))
    opt_load = float(grid_loads[best_idx])
    opt_fom = float(fom_grid[best_idx])

    weight_sweep_rows: list[dict[str, float]] = []
    weight_opt_loads: list[float] = []
    for w_cand in SIMPLEX_WEIGHT_GRID:
        w_fom_g, _, _, _, _ = _evaluate_harmonic_fom_curve(
            loads_arr, mean_d_eff, mean_sigma, mean_active, grid_loads, weights=w_cand, norm_scales=scales
        )
        w_idx = int(np.argmax(w_fom_g))
        w_opt = float(grid_loads[w_idx])
        weight_opt_loads.append(w_opt)
        weight_sweep_rows.append(
            {
                "w_ionic": round(w_cand[0], 4),
                "w_electronic": round(w_cand[1], 4),
                "w_kinetic": round(w_cand[2], 4),
                "optimal_load": round(w_opt, 6),
                "optimal_fom": round(float(w_fom_g[w_idx]), 6),
            }
        )

    asr_grid, thick_grid_cm = evaluate_newman_asr_curve(
        loads_arr,
        mean_d_eff,
        mean_sigma,
        mean_active,
        mean_sf,
        mean_perm_xy,
        mean_zpinch,
        mean_strain,
        grid_loads,
        uncompressed_thickness_cm=uncompressed_thickness_cm,
    )
    best_asr_idx = int(np.argmin(asr_grid))
    opt_load_asr = float(grid_loads[best_asr_idx])
    min_asr = float(asr_grid[best_asr_idx])

    regime_sensitivity: dict[str, dict[str, float]] = {}
    for reg_name, reg_params in NEWMAN_REGIMES.items():
        r_asr_g, _ = evaluate_newman_asr_curve(
            loads_arr,
            mean_d_eff,
            mean_sigma,
            mean_active,
            mean_sf,
            mean_perm_xy,
            mean_zpinch,
            mean_strain,
            grid_loads,
            uncompressed_thickness_cm=uncompressed_thickness_cm,
            **reg_params,
        )
        r_idx = int(np.argmin(r_asr_g))
        regime_sensitivity[reg_name] = {
            "optimal_load_asr": round(float(grid_loads[r_idx]), 6),
            "min_asr_ohm_cm2": round(float(r_asr_g[r_idx]), 6),
            **reg_params,
        }

    contact_resistance_sensitivity: dict[str, dict[str, float]] = {}
    for c_mode in ("heuristic_pinch", "constant", "zero"):
        c_asr_g, _ = evaluate_newman_asr_curve(
            loads_arr,
            mean_d_eff,
            mean_sigma,
            mean_active,
            mean_sf,
            mean_perm_xy,
            mean_zpinch,
            mean_strain,
            grid_loads,
            uncompressed_thickness_cm=uncompressed_thickness_cm,
            contact_mode=c_mode,
        )
        c_idx = int(np.argmin(c_asr_g))
        contact_resistance_sensitivity[c_mode] = {
            "optimal_load_asr": round(float(grid_loads[c_idx]), 6),
            "min_asr_ohm_cm2": round(float(c_asr_g[c_idx]), 6),
        }

    (
        ci_low,
        ci_high,
        fom_ci_low,
        fom_ci_high,
        asr_opt_ci_low,
        asr_opt_ci_high,
        asr_ci_low,
        asr_ci_high,
    ) = _bootstrap_clamping_curves(
        records_by_load=records_by_load,
        sorted_loads=sorted_loads,
        loads_arr=loads_arr,
        mean_strain=mean_strain,
        grid_loads=grid_loads,
        weights=weights,
        scales=scales,
        uncompressed_thickness_cm=uncompressed_thickness_cm,
        n_bootstrap=n_bootstrap,
        seed=seed,
        fom_grid=fom_grid,
        asr_grid=asr_grid,
        opt_load=opt_load,
        opt_load_asr=opt_load_asr,
    )

    discrete_fom, _, _, _, _ = _evaluate_harmonic_fom_curve(
        loads_arr, mean_d_eff, mean_sigma, mean_active, loads_arr, weights=weights, norm_scales=scales
    )
    discrete_asr, discrete_thick_cm = evaluate_newman_asr_curve(
        loads_arr,
        mean_d_eff,
        mean_sigma,
        mean_active,
        mean_sf,
        mean_perm_xy,
        mean_zpinch,
        mean_strain,
        loads_arr,
        uncompressed_thickness_cm=uncompressed_thickness_cm,
    )
    discrete_rows: list[dict[str, float]] = []
    for i, lv in enumerate(sorted_loads):
        recs = records_by_load[lv]
        beta_fin = [float(r.get("constriction_factor_z", float("nan"))) for r in recs]
        beta_fin = [v for v in beta_fin if np.isfinite(v)]
        discrete_rows.append(
            {
                "load_value": lv,
                "num_samples": float(len(recs)),
                "solid_fraction": float(mean_sf[i]),
                "porosity": float(np.mean([float(r.get("porosity", 1.0 - mean_sf[i])) for r in recs])),
                "compressed_thickness_cm": float(discrete_thick_cm[i]),
                "d_eff_pore_z": float(mean_d_eff[i]),
                "constriction_factor_z": float(np.mean(beta_fin)) if beta_fin else float("nan"),
                "sigma_eff_solid_z": float(mean_sigma[i]),
                "permeability_ck_um2": float(mean_perm[i]),
                "permeability_ck_xy_um2": float(mean_perm_xy[i]),
                "active_wired_interface": float(mean_active[i]),
                "wired_coating_fraction": float(np.mean([float(r.get("wired_coating_fraction", 1.0)) for r in recs])),
                "tpb_density": float(np.mean([float(r.get("tpb_density", 0.0)) for r in recs])),
                "coating_pinch_fraction": float(np.mean([float(r.get("coating_pinch_fraction", 0.0)) for r in recs])),
                "fom_harmonic": float(discrete_fom[i]),
                "asr_ohm_cm2": float(discrete_asr[i]),
                "used_openimpala": float(np.mean([float(r.get("used_openimpala", 0.0)) for r in recs])),
            }
        )

    near_fom_lv, fom_grid_hw = _grid_resolution_stats(loads_arr, opt_load)
    near_asr_lv, asr_grid_hw = _grid_resolution_stats(loads_arr, opt_load_asr)

    return {
        "estimator_mode": estimator_mode,
        "specimen_sample_size_note": (
            "n = 1 physical specimen punch per compression series; bootstrap CIs quantify within-specimen "
            "spatial patch and realization variance only (DLS K11 DIAD repeat scan serves as external specimen check)."
        ),
        "uncertainty_note": (
            "Bootstrap CIs quantify within-scan spatial patch variance (n = 1 specimen per series); discrete scan "
            "spacing bounds sub-grid localization (see grid_spacing_halfwidth); continuum parameter sensitivity is "
            "reported in weight_sensitivity, newman_asr.regime_sensitivity, and newman_asr.contact_resistance_sensitivity."
        ),
        "optimal_load": round(opt_load, 6),
        "nearest_discrete_load": round(near_fom_lv, 6),
        "grid_spacing_halfwidth": round(fom_grid_hw, 6),
        "optimal_load_ci95": [round(ci_low, 6), round(ci_high, 6)],
        "optimal_fom": round(opt_fom, 6),
        "weights": {"ionic": weights[0], "electronic": weights[1], "kinetic": weights[2]},
        "weight_sensitivity": {
            "sigma_star_min": round(float(min(weight_opt_loads)), 6),
            "sigma_star_max": round(float(max(weight_opt_loads)), 6),
            "sigma_star_std": round(float(np.std(weight_opt_loads)), 6),
            "grid": weight_sweep_rows,
        },
        "norm_scales": {
            "d_eff_pore_z": scales[0],
            "sigma_eff_solid_z": scales[1],
            "active_wired_interface": scales[2],
        },
        "newman_asr": {
            "cell_architecture": "static_swagelok_coin_pouch",
            "parameter_note": (
                "1D Newman-Tobias porous-electrode ASR for static Swagelok/coin/pouch cells (not parameter-free; "
                "conditional on assumed kappa_0, sigma_0, R_ct, Nernst R_mt, and uncalibrated clamping contact "
                "form; see regime_sensitivity and contact_resistance_sensitivity)."
            ),
            "kinetic_area_convention": "marching_cubes",
            "uncompressed_thickness_cm": float(uncompressed_thickness_cm),
            "optimal_load_asr": round(opt_load_asr, 6),
            "nearest_discrete_load_asr": round(near_asr_lv, 6),
            "grid_spacing_halfwidth_asr": round(asr_grid_hw, 6),
            "optimal_load_asr_ci95": [round(asr_opt_ci_low, 6), round(asr_opt_ci_high, 6)],
            "min_asr_ohm_cm2": round(min_asr, 6),
            "thickness_cm_grid": [float(x) for x in thick_grid_cm],
            "asr_mean_ohm_cm2": [float(x) for x in asr_grid],
            "asr_ci95_low_ohm_cm2": [float(x) for x in asr_ci_low],
            "asr_ci95_high_ohm_cm2": [float(x) for x in asr_ci_high],
            "regime_sensitivity": regime_sensitivity,
            "contact_resistance_sensitivity": contact_resistance_sensitivity,
        },
        "discrete_points": discrete_rows,
        "continuous_curve": {
            "grid_loads": [float(x) for x in grid_loads],
            "fom_mean": [float(x) for x in fom_grid],
            "fom_ci95_low": [float(x) for x in fom_ci_low],
            "fom_ci95_high": [float(x) for x in fom_ci_high],
            "ionic_norm": [float(x) for x in ion_g],
            "electronic_norm": [float(x) for x in elec_g],
            "kinetic_norm": [float(x) for x in kin_g],
        },
    }


def _load_generated_volumes(samples_dir: Path, state_name: str) -> np.ndarray:
    state_dir = samples_dir / state_name
    stacked = state_dir / "generated_samples.npy"
    if stacked.is_file():
        return np.load(stacked)
    files = sorted(state_dir.glob("sample_*_binary.npy"))
    if not files:
        raise FileNotFoundError(f"No generated samples found in {state_dir}")
    return np.stack([np.load(p) for p in files], axis=0)


def _pair_volumes_with_openimpala(
    vols: Sequence[np.ndarray] | np.ndarray,
    oi_recs: Sequence[dict[str, float]] | None,
    voxel_size_um: float,
    strain_z: float | None,
    solve_in_process: bool = False,
) -> list[dict[str, float]]:
    vol_list = list(vols)
    if oi_recs is None and not solve_in_process:
        return [
            compute_transport_and_fom_record(
                evaluate_multiphase_physics(v, voxel_size=voxel_size_um),
                openimpala_metrics=None,
                voxel_size_um=voxel_size_um,
                strain_z=strain_z,
            )
            for v in vol_list
        ]

    paired: list[dict[str, float]] = []
    cached = list(oi_recs) if oi_recs is not None else []
    can_solve = solve_in_process and has_openimpala_python()
    for idx, v in enumerate(vol_list):
        if idx < len(cached):
            oi_m: Mapping[str, float] = cached[idx]
        elif can_solve:
            lkp = compute_openimpala_volume_transport(v, voxel_size_um=voxel_size_um)["lookup_summary"]
            assert isinstance(lkp, Mapping)
            oi_m = lkp
        else:
            break
        paired.append(
            compute_transport_and_fom_record(
                evaluate_multiphase_physics(v, voxel_size=voxel_size_um),
                openimpala_metrics=oi_m,
                voxel_size_um=voxel_size_um,
                strain_z=strain_z,
            )
        )
    return paired


@torch.inference_mode()
def sample_dense_clamping_sweep(
    active_model: ContinuousLoadConditionedUNet,
    scheduler: Any,
    dense_loads: np.ndarray,
    num_samples_per_load: int,
    patch_size: int,
    guidance_scale: float,
    material_id: int,
    voxel_size_um: float,
    seed: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    use_openimpala: bool = False,
) -> dict[float, list[dict[str, float]]]:
    """Generate a continuous DDIM load sweep with shared latent noise for clamping sensitivity."""
    device = next(active_model.parameters()).device
    data_ch = active_model.data_channels
    gen = torch.Generator(device=device).manual_seed(seed)
    shared_noise = torch.randn(
        (num_samples_per_load, data_ch, patch_size, patch_size, patch_size),
        generator=gen,
        device=device,
    )
    records_by_load: dict[float, list[dict[str, float]]] = {}
    for lv in dense_loads:
        lv_f = float(lv)
        img = shared_noise.clone()
        loads_t = torch.full((num_samples_per_load,), lv_f, device=device, dtype=torch.float32)
        mats_t = (
            torch.full((num_samples_per_load,), int(material_id), device=device, dtype=torch.long)
            if active_model.is_multimodal
            else None
        )
        voxs_t = (
            torch.full((num_samples_per_load,), float(voxel_size_um), device=device, dtype=torch.float32)
            if active_model.is_multimodal
            else None
        )
        step_gen = torch.Generator(device=device).manual_seed(seed + 101)
        for timestep in scheduler.timesteps:
            t_int = int(timestep)
            t_batch = torch.full((num_samples_per_load,), t_int, device=device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = active_model.forward_cfg(
                    img,
                    t_batch,
                    loads_t,
                    guidance_scale=guidance_scale,
                    material_ids=mats_t,
                    voxel_sizes=voxs_t,
                )
            step_out = scheduler.step(pred.float(), t_int, img, generator=step_gen)[0]
            img = torch.nan_to_num(step_out, nan=0.0, posinf=1.0, neginf=-1.0)

        vols = decode_channels_to_phases(img.float().cpu().numpy(), enforce_solid_support=True)
        recs: list[dict[str, float]] = []
        for v in vols:
            oi_m: Mapping[str, float] | None = None
            if use_openimpala:
                lkp = compute_openimpala_volume_transport(v, voxel_size_um=voxel_size_um)["lookup_summary"]
                assert isinstance(lkp, Mapping)
                oi_m = lkp
            recs.append(
                compute_transport_and_fom_record(
                    evaluate_multiphase_physics(v, voxel_size=voxel_size_um),
                    openimpala_metrics=oi_m,
                    voxel_size_um=voxel_size_um,
                )
            )
        records_by_load[lv_f] = recs
    return records_by_load


def _save_clamping_figure(
    summary_out: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    use_kpa: bool,
) -> None:
    materials = list(summary_out.keys())
    if not materials:
        return
    fig, axes = plt.subplots(len(materials), 4, figsize=(16.5, 4.0 * len(materials)), squeeze=False)
    style_map = {
        "real": ("black", "-o", 2.2),
        "affine_z_squash": ("tab:gray", "--s", 1.4),
        "pillar_pore_deletion": ("tab:orange", "--d", 1.4),
    }
    extra_colors = ["tab:blue", "tab:green", "tab:purple", "tab:red"]
    unit_lbl = "kPa" if use_kpa else "mV/V"

    for r_idx, mat in enumerate(materials):
        mat_res = summary_out[mat]
        extra_i = 0
        for m_name, m_obj in mat_res.items():
            pts = m_obj["discrete_points"]
            curve = m_obj["continuous_curve"]
            xs = [float(p["load_value"]) for p in pts]
            if m_name in style_map:
                color, marker_style, lw = style_map[m_name]
            else:
                color = extra_colors[extra_i % len(extra_colors)]
                marker_style, lw = "-^", 2.0
                extra_i += 1

            axes[r_idx, 0].plot(xs, [float(p["d_eff_pore_z"]) for p in pts], marker_style, color=color, lw=lw, label=m_name)
            axes[r_idx, 1].plot(
                xs, [float(p["sigma_eff_solid_z"]) for p in pts], marker_style, color=color, lw=lw, label=m_name
            )
            axes[r_idx, 2].plot(
                xs, [float(p["active_wired_interface"]) for p in pts], marker_style, color=color, lw=lw, label=m_name
            )

            gx = np.asarray(curve["grid_loads"], dtype=np.float64)
            gfom = np.asarray(curve["fom_mean"], dtype=np.float64)
            glo = np.asarray(curve["fom_ci95_low"], dtype=np.float64)
            ghi = np.asarray(curve["fom_ci95_high"], dtype=np.float64)
            ls = "--" if m_name in ("affine_z_squash", "pillar_pore_deletion") else "-"
            axes[r_idx, 3].plot(gx, gfom, ls, color=color, lw=lw, label=f"{m_name} (σ*={m_obj['optimal_load']:g})")
            axes[r_idx, 3].fill_between(gx, glo, ghi, color=color, alpha=0.14)
            axes[r_idx, 3].axvline(float(m_obj["optimal_load"]), color=color, ls=":", lw=1.2)

        titles = [
            f"{mat} — Ionic D_eff,Z / D_0",
            f"{mat} — Electronic σ_eff,Z / σ_0",
            f"{mat} — Wired Active Interface (1/µm)",
            f"{mat} — Cell Conductance FoM & Optimal σ*",
        ]
        for c_idx, ttl in enumerate(titles):
            axes[r_idx, c_idx].set_title(ttl, fontsize=10)
            axes[r_idx, c_idx].set_xlabel(f"Compressive Load / Stress ({unit_lbl})")
            axes[r_idx, c_idx].grid(True, alpha=0.3)
        axes[r_idx, 3].legend(fontsize=7.5, loc="best")
        if r_idx == 0:
            axes[r_idx, 0].legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "Reaction-Transport Trade-Off & Optimal Cell Clamping Pressure σ* (OpenImpala + PorousDiff)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "optimal_clamping_pressure.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / "optimal_clamping_pressure.pdf", bbox_inches="tight")
    plt.close(fig)


def _resolve_clamping_state_specs(
    args: argparse.Namespace,
    first_exp: str,
    use_kpa: bool,
) -> tuple[list[ScanSpec], bool]:
    if args.manifest_json is not None:
        manifest = json.loads(args.manifest_json.read_text())
        all_m_scans = list(manifest.get("scans", []))
        if all_m_scans and args.patch_size == 96 and "patch_size" in all_m_scans[0]:
            args.patch_size = int(all_m_scans[0]["patch_size"])
        state_specs, _, _, eff_kpa = load_scan_specs(
            manifest_json=args.manifest_json,
            data_root=args.data_root,
            include_repeats=args.include_repeats,
            beamline=args.beamline or "",
            use_stress_kpa=use_kpa,
            default_voxel_size_um=args.voxel_size_um,
        )
        state_specs.sort(key=lambda s: (s.material, s.load_value))
        return state_specs, eff_kpa

    if args.states:
        state_specs, _, _, _ = load_scan_specs(
            states=args.states,
            beamline=args.beamline or "primary",
            use_stress_kpa=use_kpa,
            default_voxel_size_um=args.voxel_size_um,
        )
        state_specs.sort(key=lambda s: (s.material, s.load_value))
        return state_specs, use_kpa

    sample_csv = args.output_root / "results" / first_exp / "samples" / "per_sample_physics.csv"
    if not sample_csv.is_file():
        raise ValueError("Provide --manifest-json, --states, or run sampling first")
    seen_st: set[str] = set()
    state_specs = []
    unit = "kPa" if use_kpa else "mV/V"
    with sample_csv.open("r", newline="") as f:
        for row in csv.DictReader(f):
            st = str(row["state"])
            if st in seen_st:
                continue
            seen_st.add(st)
            state_specs.append(
                ScanSpec(
                    state=st,
                    material=str(row.get("material", infer_material_name(st))),
                    beamline="primary",
                    load_value=float(row["load_value"]),
                    load_unit=unit,
                    voxel_size_um=float(row.get("voxel_size_um", args.voxel_size_um)),
                )
            )
    state_specs.sort(key=lambda s: (s.material, s.load_value))
    return state_specs, use_kpa


def run_clamping_sweep_from_args(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    """Run clamping-pressure sensitivity evaluation across real XCT, baselines, and PorousDiff."""
    w_parts = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    if len(w_parts) != 3:
        raise ValueError("--weights must have 3 comma-separated floats: ionic,electronic,kinetic")
    weights = (w_parts[0], w_parts[1], w_parts[2])

    exp_map = parse_experiment_specs(args.experiments)
    all_exp_names = [e for exps in exp_map.values() for e in exps]
    first_exp = all_exp_names[0]
    out_dir = args.out_dir if args.out_dir is not None else (args.output_root / "results" / first_exp / "clamping_optimization")
    out_dir.mkdir(parents=True, exist_ok=True)

    use_kpa, _ = resolve_use_stress_kpa_from_checkpoints(
        output_root=args.output_root,
        experiments=all_exp_names,
        explicit_checkpoint=args.checkpoint,
        default=args.use_stress_kpa,
    )

    if args.openimpala_csv is not None:
        auto_oi_csv = args.openimpala_csv
    else:
        cand_eval = args.output_root / "results" / first_exp / "evaluation" / "openimpala_transport_parity.csv"
        cand_legacy = args.output_root / "results" / first_exp / "beamtime_benchmark" / "openimpala_transport_parity.csv"
        auto_oi_csv = cand_eval if cand_eval.is_file() else cand_legacy
    oi_lookup = load_openimpala_records(auto_oi_csv) if auto_oi_csv.is_file() else {}

    state_specs, use_kpa = _resolve_clamping_state_specs(args, first_exp, use_kpa)

    rng = np.random.default_rng(args.seed)
    expected_shape = (args.patch_size, args.patch_size, args.patch_size)
    records_tree: dict[str, dict[str, dict[float, list[dict[str, float]]]]] = {}

    manifest_fallback_root = args.manifest_json.parent if args.manifest_json is not None else None
    have_real_data = (args.data_root is not None and args.data_root.is_dir()) or (
        manifest_fallback_root is not None and manifest_fallback_root.is_dir()
    )
    real_cache: dict[str, np.ndarray] = {}
    tall_real_cache: dict[str, np.ndarray] = {}
    lowest_state_by_mat: dict[str, str] = {}

    if have_real_data:
        eff_root = args.data_root if args.data_root is not None else manifest_fallback_root
        assert eff_root is not None
        for sp in state_specs:
            try:
                split_dir = resolve_patch_split_dir(
                    eff_root,
                    sp.state,
                    args.patch_size,
                    args.version,
                    "val",
                    patch_dir_name=sp.patch_dir_name,
                    fallback_root=manifest_fallback_root,
                )
                vols = load_split_patches(split_dir, expected_shape=expected_shape)
            except (FileNotFoundError, RuntimeError):
                continue
            if vols.shape[0] > args.max_real_samples:
                idx = np.sort(rng.choice(vols.shape[0], size=args.max_real_samples, replace=False))
                vols = vols[idx]
            real_cache[sp.state] = vols
            tall_vols = load_tall_or_split_patches(split_dir, vols)
            if tall_vols.shape[0] > args.max_real_samples:
                tall_vols = tall_vols[: args.max_real_samples]
            tall_real_cache[sp.state] = tall_vols
            if sp.material not in lowest_state_by_mat:
                lowest_state_by_mat[sp.material] = sp.state

    oi_method_complete: dict[tuple[str, str], bool] = {}
    if oi_lookup:
        mat_to_real_states: dict[str, list[str]] = {}
        mat_to_exp_states: dict[tuple[str, str], list[str]] = {}
        for sp in state_specs:
            if sp.state in real_cache:
                mat_to_real_states.setdefault(sp.material, []).append(sp.state)
            for lbl, exp_list in exp_map.items():
                if any((args.output_root / "results" / exp_n / "samples" / sp.state).is_dir() for exp_n in exp_list):
                    mat_to_exp_states.setdefault((sp.material, lbl), []).append(sp.state)

        for mat_k, r_sts in mat_to_real_states.items():
            for meth_k in ("real", "affine_z_squash", "pillar_pore_deletion"):
                cov = sum(1 for st_k in r_sts if (meth_k, st_k) in oi_lookup)
                oi_method_complete[(mat_k, meth_k)] = cov == len(r_sts)
                if 0 < cov < len(r_sts):
                    print(
                        f"Warning: OpenImpala results cover only {cov}/{len(r_sts)} states for ({mat_k}, {meth_k}); "
                        "falling back to uniform 26-connected geodesic estimator across all loads.",
                        flush=True,
                    )
        for (mat_k, lbl_k), g_sts in mat_to_exp_states.items():
            cov = sum(1 for st_k in g_sts if (lbl_k, st_k) in oi_lookup)
            oi_method_complete[(mat_k, lbl_k)] = cov == len(g_sts)
            if 0 < cov < len(g_sts):
                print(
                    f"Warning: OpenImpala results cover only {cov}/{len(g_sts)} states for ({mat_k}, {lbl_k}); "
                    "falling back to uniform 26-connected geodesic estimator across all loads.",
                    flush=True,
                )

    per_seed_records_tree: dict[str, dict[str, dict[str, dict[float, list[dict[str, float]]]]]] = {}
    provenance_by_method: dict[str, dict[str, object]] = {}
    for lbl, exp_list in exp_map.items():
        ws_list: list[str] = []
        for exp_name in exp_list:
            prov_p = args.output_root / "results" / exp_name / "samples" / "sampling_provenance.json"
            if prov_p.is_file():
                prov = json.loads(prov_p.read_text())
                ws_list.append(str(prov.get("weight_source", "unknown")))
        provenance_by_method[lbl] = {
            "experiments": exp_list,
            "weight_sources": ws_list,
            "used_non_ema_debug_weights": any(ws == "raw" for ws in ws_list),
        }

    for sp in state_specs:
        st, mat, lv, vox, sz_opt = sp.state, sp.material, sp.load_value, sp.voxel_size_um, sp.strain_z
        mat_bucket = records_tree.setdefault(mat, {})

        if st in real_cache:
            r_vols = real_cache[st]
            r_oi = oi_lookup.get(("real", st)) if oi_method_complete.get((mat, "real"), False) else None
            mat_bucket.setdefault("real", {}).setdefault(lv, []).extend(
                _pair_volumes_with_openimpala(r_vols, r_oi, voxel_size_um=vox, strain_z=sz_opt, solve_in_process=args.run_openimpala)
            )

            ref_st_mat = lowest_state_by_mat[mat]
            noop_vols = real_cache[ref_st_mat]
            noop_oi = oi_lookup.get(("real", ref_st_mat)) if oi_method_complete.get((mat, "real"), False) else None
            mat_bucket.setdefault("noop_uncompressed", {}).setdefault(lv, []).extend(
                _pair_volumes_with_openimpala(noop_vols, noop_oi, voxel_size_um=vox, strain_z=sz_opt, solve_in_process=args.run_openimpala)
            )

            target_sf = float(np.mean([(v >= 1).mean() for v in r_vols]))
            ref_vols = tall_real_cache[ref_st_mat]
            aff_vols = [
                affine_z_compress_to_target(rv, target_solid_fraction=max(target_sf, 1e-3), output_depth=args.patch_size)
                for rv in ref_vols
            ]
            pil_vols = [
                pillar_pore_deletion_compress(
                    rv,
                    target_solid_fraction=max(target_sf, 1e-3),
                    output_depth=args.patch_size,
                    rng=np.random.default_rng(args.seed + i),
                )
                for i, rv in enumerate(ref_vols)
            ]
            aff_oi = oi_lookup.get(("affine_z_squash", st)) if oi_method_complete.get((mat, "affine_z_squash"), False) else None
            pil_oi = (
                oi_lookup.get(("pillar_pore_deletion", st))
                if oi_method_complete.get((mat, "pillar_pore_deletion"), False)
                else None
            )
            mat_bucket.setdefault("affine_z_squash", {}).setdefault(lv, []).extend(
                _pair_volumes_with_openimpala(aff_vols, aff_oi, voxel_size_um=vox, strain_z=sz_opt, solve_in_process=args.run_openimpala)
            )
            mat_bucket.setdefault("pillar_pore_deletion", {}).setdefault(lv, []).extend(
                _pair_volumes_with_openimpala(pil_vols, pil_oi, voxel_size_um=vox, strain_z=sz_opt, solve_in_process=args.run_openimpala)
            )

        for lbl, exp_list in exp_map.items():
            g_oi_all = oi_lookup.get((lbl, st)) if oi_method_complete.get((mat, lbl), False) else None
            oi_offset = 0
            for exp_name in exp_list:
                samples_dir = args.output_root / "results" / exp_name / "samples"
                if (samples_dir / st).is_dir():
                    g_vols = _load_generated_volumes(samples_dir, st)
                    seed_oi = g_oi_all[oi_offset : oi_offset + int(g_vols.shape[0])] if g_oi_all is not None else None
                    oi_offset += int(g_vols.shape[0])
                    g_recs = _pair_volumes_with_openimpala(
                        g_vols, seed_oi, voxel_size_um=vox, strain_z=sz_opt, solve_in_process=args.run_openimpala
                    )
                    if g_recs:
                        mat_bucket.setdefault(lbl, {}).setdefault(lv, []).extend(g_recs)
                        per_seed_records_tree.setdefault(mat, {}).setdefault(lbl, {}).setdefault(exp_name, {}).setdefault(lv, []).extend(
                            g_recs
                        )

    if args.dense_sweep_points >= 3:
        device = torch.device("cuda") if torch.cuda.is_available() else (torch.device("cpu") if args.allow_cpu else None)
        if device is None:
            raise RuntimeError("CUDA required for --dense-sweep-points (or pass --allow-cpu)")
        ckpt_path = resolve_checkpoint_path(args.output_root, first_exp, args.checkpoint)
        if ckpt_path is None:
            raise FileNotFoundError(f"Checkpoint not found for experiment {first_exp!r} under {args.output_root}")
        saved = load_checkpoint_payload(ckpt_path, map_location="cpu")
        cfg = saved["config"]
        assert isinstance(cfg, Mapping)
        num_materials = int(cfg.get("num_materials", 1))
        active_model, _ = build_trained_unet_from_payload(saved, device=device, prefer_ema=True)
        sched = build_noise_scheduler(
            sampler="ddim",
            num_train_timesteps=int(cfg["timesteps"]),
            schedule=str(cfg["schedule"]),
            prediction_type=str(cfg["prediction_type"]),
        )
        sched.set_timesteps(args.steps, device=device)
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        for mat, mat_bucket in records_tree.items():
            mat_loads = sorted({sp.load_value for sp in state_specs if sp.material == mat})
            if len(mat_loads) < 2:
                continue
            mat_uses_oi = args.run_openimpala or any(
                oi_method_complete.get((mat, m_k), False)
                for m_k in ("real", "affine_z_squash", "pillar_pore_deletion", *exp_map.keys())
            )
            dense_oi = False
            if mat_uses_oi:
                if has_openimpala_python():
                    dense_oi = True
                elif not args.allow_mixed_dense_estimator:
                    print(
                        f"Warning: Skipping porousdiff_dense for {mat} because discrete curves use OpenImpala PDE "
                        "while openimpala Python package is not installed (pass --allow-mixed-dense-estimator to override).",
                        flush=True,
                    )
                    continue
            dense_grid = np.linspace(mat_loads[0], mat_loads[-1], args.dense_sweep_points)
            vox_um = next(sp.voxel_size_um for sp in state_specs if sp.material == mat)
            mat_id = resolve_material_id(mat) if num_materials > 1 else 0
            mat_bucket["porousdiff_dense"] = sample_dense_clamping_sweep(
                active_model=active_model,
                scheduler=sched,
                dense_loads=dense_grid,
                num_samples_per_load=args.dense_samples_per_load,
                patch_size=int(cfg["patch_size"]),
                guidance_scale=args.guidance_scale,
                material_id=mat_id,
                voxel_size_um=vox_um,
                seed=args.seed,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                use_openimpala=dense_oi,
            )

    summary_out: dict[str, dict[str, object]] = {}
    csv_rows: list[dict[str, object]] = []

    for mat, methods_map in sorted(records_tree.items()):
        if not methods_map:
            continue
        mat_summary: dict[str, Any] = {}
        ref_scales: tuple[float, float, float] | None = None
        if "real" in methods_map:
            real_opt = find_optimal_clamping_pressure(
                methods_map["real"],
                weights=weights,
                n_bootstrap=args.bootstrap,
                seed=args.seed,
                uncompressed_thickness_cm=args.uncompressed_thickness_cm,
            )
            ns = real_opt["norm_scales"]
            assert isinstance(ns, Mapping)
            ref_scales = (
                float(ns["d_eff_pore_z"]),
                float(ns["sigma_eff_solid_z"]),
                float(ns["active_wired_interface"]),
            )
            mat_summary["real"] = real_opt

        real_sigma_star = float(mat_summary["real"]["optimal_load"]) if "real" in mat_summary else float("nan")
        real_sigma_star_asr = (
            float(mat_summary["real"]["newman_asr"]["optimal_load_asr"]) if "real" in mat_summary else float("nan")
        )

        for m_name, load_map in methods_map.items():
            if m_name == "real":
                opt_res: dict[str, Any] = mat_summary["real"]
            else:
                opt_res = find_optimal_clamping_pressure(
                    load_map,
                    weights=weights,
                    n_bootstrap=args.bootstrap,
                    seed=args.seed,
                    norm_scales=ref_scales,
                    uncompressed_thickness_cm=args.uncompressed_thickness_cm,
                )
                if np.isfinite(real_sigma_star):
                    opt_res["abs_err_optimal_load_vs_real"] = round(abs(float(opt_res["optimal_load"]) - real_sigma_star), 6)
                if np.isfinite(real_sigma_star_asr):
                    opt_res["abs_err_optimal_load_asr_vs_real"] = round(
                        abs(float(opt_res["newman_asr"]["optimal_load_asr"]) - real_sigma_star_asr), 6
                    )
                seed_maps = per_seed_records_tree.get(mat, {}).get(m_name, {})
                valid_seed_maps = {s_k: s_m for s_k, s_m in seed_maps.items() if len(s_m) >= 2}
                if len(valid_seed_maps) >= 2:
                    s_opt_fom: list[float] = []
                    s_opt_asr: list[float] = []
                    for s_i, (_, s_lmap) in enumerate(valid_seed_maps.items()):
                        s_res = find_optimal_clamping_pressure(
                            s_lmap,
                            weights=weights,
                            n_bootstrap=max(10, args.bootstrap // 4),
                            seed=args.seed + s_i,
                            norm_scales=ref_scales,
                            uncompressed_thickness_cm=args.uncompressed_thickness_cm,
                        )
                        s_opt_fom.append(float(s_res["optimal_load"]))
                        asr_sub = s_res["newman_asr"]
                        assert isinstance(asr_sub, Mapping)
                        s_opt_asr.append(float(asr_sub["optimal_load_asr"]))
                    opt_res["multi_seed"] = {
                        "num_seeds": len(valid_seed_maps),
                        "per_seed_optimal_load": [round(v, 6) for v in s_opt_fom],
                        "optimal_load_seed_mean": round(float(np.mean(s_opt_fom)), 6),
                        "optimal_load_seed_std": round(float(np.std(s_opt_fom, ddof=1)), 6),
                        "per_seed_optimal_load_asr": [round(v, 6) for v in s_opt_asr],
                        "optimal_load_asr_seed_mean": round(float(np.mean(s_opt_asr)), 6),
                        "optimal_load_asr_seed_std": round(float(np.std(s_opt_asr, ddof=1)), 6),
                    }
                if m_name in provenance_by_method:
                    opt_res["provenance"] = provenance_by_method[m_name]
                mat_summary[m_name] = opt_res

            for pt in opt_res["discrete_points"]:
                row: dict[str, object] = {
                    "material": mat,
                    "method": m_name,
                    "optimal_load_method": opt_res["optimal_load"],
                    "optimal_load_asr_method": opt_res["newman_asr"]["optimal_load_asr"],
                }
                row.update(pt)
                csv_rows.append(row)

            asr_info = opt_res["newman_asr"]
            print(
                f"[{mat} | {m_name}] sigma* (FoM) = {opt_res['optimal_load']} "
                f"(95% CI {opt_res['optimal_load_ci95']}) | "
                f"sigma* (Newman ASR) = {asr_info['optimal_load_asr']} "
                f"(min ASR = {asr_info['min_asr_ohm_cm2']} Ohm*cm^2, "
                f"grid halfwidth ±{asr_info['grid_spacing_halfwidth_asr']})",
                flush=True,
            )
        summary_out[mat] = mat_summary

    (out_dir / "optimal_clamping_summary.json").write_text(json.dumps(summary_out, indent=2))
    if csv_rows:
        with (out_dir / "clamping_optimization_curves.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    _save_clamping_figure(summary_out, out_dir=out_dir, use_kpa=use_kpa)
    print(f"Saved optimal clamping-pressure study -> {out_dir}", flush=True)
    return summary_out
