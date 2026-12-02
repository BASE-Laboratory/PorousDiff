"""Tests for 1D Newman-Tobias ASR clamping optimization, regime sensitivity, and full CLI workflow."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from porousdiff.metrics import evaluate_multiphase_physics
from porousdiff_workflows.optimization import (
    compute_transport_and_fom_record,
    find_optimal_clamping_pressure,
    load_openimpala_lookup,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_optimal_clamping_pressure_and_full_cli_pipeline(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    synthetic_loads = [20.0, 100.0, 200.0, 350.0, 500.0]
    recs_by_load: dict[float, list[dict[str, float]]] = {}
    for lv in synthetic_loads:
        d_eff = max(0.02, 0.55 * np.exp(-lv / 320.0))
        sig_eff = 0.08 * (1.0 - np.exp(-lv / 95.0))
        act_if = 0.25 * (1.0 - np.exp(-lv / 80.0)) * np.exp(-max(0.0, lv - 180.0) / 450.0)
        recs_by_load[lv] = [
            {
                "solid_fraction": 0.10 + 0.0005 * lv,
                "porosity": 0.90 - 0.0005 * lv,
                "d_eff_pore_z": float(d_eff * (1.0 + rng.normal(0.0, 0.03))),
                "sigma_eff_solid_z": float(sig_eff * (1.0 + rng.normal(0.0, 0.03))),
                "permeability_ck_um2": float(10.0 * d_eff),
                "active_wired_interface": float(act_if * (1.0 + rng.normal(0.0, 0.03))),
                "wired_coating_fraction": 0.9,
                "tpb_density": 0.05,
                "coating_pinch_fraction": 0.02 * (lv / 100.0),
                "used_openimpala": 1.0,
            }
            for _ in range(6)
        ]

    opt = find_optimal_clamping_pressure(recs_by_load, n_bootstrap=100, seed=42)
    assert 120.0 <= float(opt["optimal_load"]) <= 280.0  # type: ignore[arg-type]
    ci_lo, ci_hi = opt["optimal_load_ci95"]  # type: ignore[misc]
    assert ci_lo <= float(opt["optimal_load"]) <= ci_hi  # type: ignore[arg-type]

    data_root = tmp_path / "data"
    out_root = tmp_path / "out"
    patch_size = 16
    version = "v04_smoke"

    scan_defs = [
        ("virgin_low", "virgin_carbon", 20.0, 2, 0.12),
        ("virgin_mid", "virgin_carbon", 180.0, 2, 0.22),
        ("virgin_high", "virgin_carbon", 400.0, 2, 0.34),
        ("tio2_low", "tio2_anode", 25.0, 3, 0.15),
        ("tio2_mid", "tio2_anode", 200.0, 3, 0.25),
        ("tio2_high", "tio2_anode", 420.0, 3, 0.36),
    ]
    manifest_scans = []
    for st, mat, kpa, n_ph, sf in scan_defs:
        pdir_name = f"patches_{st}_{patch_size}_{version}"
        for split, n_p in (("train", 4), ("val", 2)):
            sdir = data_root / pdir_name / split
            sdir.mkdir(parents=True, exist_ok=True)
            arr = np.zeros((n_p, patch_size, patch_size, patch_size), dtype=np.uint8)
            for i in range(n_p):
                v = (rng.random((patch_size, patch_size, patch_size)) < sf).astype(np.uint8)
                v[:, 4, 4] = 1
                if n_ph == 3:
                    coat_mask = (v == 1) & (rng.random(v.shape) < 0.30)
                    v[coat_mask] = 2
                arr[i] = v
            np.save(sdir / "patches.npy", arr)
        manifest_scans.append(
            {
                "state": st,
                "material": mat,
                "beamline": "DLS_I12",
                "is_repeat_or_secondary": False,
                "load_mv_per_v": round(kpa / 10000.0, 5),
                "stress_kpa": kpa,
                "effective_voxel_size_um": 3.2,
                "num_phases": n_ph,
                "patch_dir_name": pdir_name,
            }
        )

    manifest_path = data_root / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps({"version": version, "patch_size": patch_size, "scans": manifest_scans}, indent=2)
    )

    exp = "novelty_e2e_16"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "training" / "train_carbon_conditional_96.py"),
            "--experiment",
            exp,
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(manifest_path),
            "--version",
            version,
            "--patch-size",
            str(patch_size),
            "--channels",
            "8,16",
            "--attention-levels",
            "0,1",
            "--num-res-blocks",
            "1",
            "--norm-groups",
            "4",
            "--timesteps",
            "40",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--use-stress-kpa",
            "--balanced-sampling",
            "--physics-loss",
            "--allow-cpu",
        ],
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "sample_carbon_conditional_96.py"),
            "--experiment",
            exp,
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(manifest_path),
            "--steps",
            "4",
            "--num-samples",
            "2",
            "--batch-size",
            "2",
            "--sweep-loads",
            "",
            "--allow-cpu",
        ],
        check=True,
    )

    input_scan_path = tmp_path / "lab_ct_0kpa.npy"
    src_patch = np.load(data_root / f"patches_tio2_low_{patch_size}_{version}" / "val" / "patches.npy")[0]
    np.save(input_scan_path, src_patch)
    vc_out = tmp_path / "vc_cli_out"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "virtual_compress_scan.py"),
            "--input",
            str(input_scan_path),
            "--experiment",
            exp,
            "--output-root",
            str(out_root),
            "--out-dir",
            str(vc_out),
            "--source-load",
            "25.0",
            "--target-loads",
            "200.0,420.0",
            "--material",
            "tio2_anode",
            "--steps",
            "6",
            "--export-openimpala",
            "--allow-cpu",
        ],
        check=True,
    )
    assert (vc_out / "virtual_compression_panel.png").is_file()
    assert (vc_out / "virtual_compression_metrics.csv").is_file()

    bench_dir = out_root / "results" / exp / "beamtime_benchmark"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "evaluate_beamtime_multiplier.py"),
            "--experiments",
            f"porousdiff={exp}",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(manifest_path),
            "--version",
            version,
            "--patch-size",
            str(patch_size),
            "--heldout-states",
            "tio2_mid",
            "--include-virtual-compression",
            "--virtual-steps",
            "6",
            "--allow-cpu",
        ],
        check=True,
    )
    bench_report = json.loads((bench_dir / "beamtime_multiplier_report.json").read_text())
    assert "virtual_compression" in bench_report["tio2_mid"]["methods"]
    assert "affine_z_squash_pchip" in bench_report["tio2_mid"]["methods"]
    assert (bench_dir / "orthoslices" / "orthoslices_tio2_mid.png").is_file()
    assert (bench_dir / "coating_retention_diagnostics.json").is_file()

    oi_csv = bench_dir / "openimpala_transport_parity.csv"
    with oi_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["method", "state", "material", "transport_phase", "d_eff_z"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "method": "real",
                "state": "tio2_mid",
                "material": "tio2_anode",
                "transport_phase": "pore_ionic",
                "d_eff_z": "0.31",
            }
        )
        writer.writerow(
            {
                "method": "real",
                "state": "tio2_mid",
                "material": "tio2_anode",
                "transport_phase": "carbon_electronic",
                "d_eff_z": "0.09",
            }
        )
    oi_map = load_openimpala_lookup(oi_csv)
    assert abs(oi_map[("real", "tio2_mid")]["pore_d_eff_z"] - 0.31) < 1e-6
    rec_with_oi = compute_transport_and_fom_record(
        evaluate_multiphase_physics(src_patch, voxel_size=3.2),
        openimpala_metrics=oi_map[("real", "tio2_mid")],
        voxel_size_um=3.2,
    )
    assert rec_with_oi["used_openimpala"] == 1.0

    opt_dir = out_root / "results" / exp / "clamping_optimization"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "optimize_clamping_pressure.py"),
            "--experiments",
            f"porousdiff={exp}",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(manifest_path),
            "--version",
            version,
            "--patch-size",
            str(patch_size),
            "--openimpala-csv",
            str(oi_csv),
            "--dense-sweep-points",
            "4",
            "--dense-samples-per-load",
            "2",
            "--steps",
            "4",
            "--bootstrap",
            "30",
            "--allow-cpu",
        ],
        check=True,
    )
    opt_summary = json.loads((opt_dir / "optimal_clamping_summary.json").read_text())
    assert "tio2_anode" in opt_summary
    assert "porousdiff" in opt_summary["tio2_anode"]
    assert "porousdiff_dense" in opt_summary["tio2_anode"]
    assert opt_summary["tio2_anode"]["real"]["estimator_mode"] == "geodesic_surrogate"
    assert "weight_sensitivity" in opt_summary["tio2_anode"]["porousdiff"]
    assert "newman_asr" in opt_summary["tio2_anode"]["porousdiff"]
    assert "regime_sensitivity" in opt_summary["tio2_anode"]["porousdiff"]["newman_asr"]
    assert (opt_dir / "clamping_optimization_curves.csv").is_file()
    assert (opt_dir / "optimal_clamping_pressure.png").is_file()


def test_newman_asr_dimensional_sweet_spot_and_regime_sensitivity() -> None:
    loads = [0.0, 80.0, 180.0, 320.0, 500.0]
    recs_by_load: dict[float, list[dict[str, float]]] = {}
    for lv in loads:
        strain_z = min(0.55, lv / 900.0)
        d_eff = max(0.015, 0.58 * np.exp(-lv / 240.0))
        sig_eff = 0.01 + 0.14 * (1.0 - np.exp(-lv / 90.0))
        act_if = 0.04 + 0.22 * (1.0 - np.exp(-lv / 70.0)) * np.exp(-max(0.0, lv - 160.0) / 380.0)
        recs_by_load[lv] = [
            {
                "solid_fraction": 0.12 / (1.0 - strain_z),
                "porosity": 1.0 - 0.12 / (1.0 - strain_z),
                "strain_z": strain_z,
                "d_eff_pore_z": d_eff,
                "sigma_eff_solid_z": sig_eff,
                "permeability_ck_um2": 18.0 * (d_eff**1.5),
                "active_wired_interface": act_if,
                "z_pinch_contact_density": 0.0005 * lv,
            }
            for _ in range(4)
        ]

    res = find_optimal_clamping_pressure(recs_by_load, n_bootstrap=40, uncompressed_thickness_cm=0.30)
    asr = res["newman_asr"]  # type: ignore[index]
    assert 40.0 <= float(asr["optimal_load_asr"]) <= 350.0  # type: ignore[index]
    assert float(asr["min_asr_ohm_cm2"]) > 0.0  # type: ignore[index]
    thick_grid = asr["thickness_cm_grid"]  # type: ignore[index]
    assert thick_grid[0] > thick_grid[-1]
    regimes = asr["regime_sensitivity"]  # type: ignore[index]
    assert float(regimes["mass_transport_limited"]["optimal_load_asr"]) <= float(  # type: ignore[index]
        regimes["kinetics_limited"]["optimal_load_asr"]  # type: ignore[index]
    )
