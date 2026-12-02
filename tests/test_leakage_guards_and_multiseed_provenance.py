"""Tests for load-unit and resume data-leakage guards, manifest state resolution, tall baseline columns,
near-identity DDIM copy detection, discrete grid spacing bounds, and multi-seed EMA provenance.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.baselines import compute_mirror_tiled_fraction
from porousdiff.data import (
    resolve_checkpoint_path,
    resolve_manifest_state_subset,
    resolve_patch_split_dir,
    resolve_scan_load_value,
)
from porousdiff.metrics import geodesic_pore_tortuosity
from porousdiff.preprocessing import (
    audit_binning_topology_preservation,
    downsample_volume_rev,
)
from porousdiff.virtual_compression import (
    _compute_tile_starts,
    compute_virtual_compression_fidelity,
)
from porousdiff_workflows.optimization import find_optimal_clamping_pressure
from porousdiff_workflows.transport_and_xrd import (
    correlate_xrd_with_microstructure,
    generate_openimpala_job_suite,
)
from scripts.preprocessing.prepare_local_drive_bundle import stream_bundle_single_scan
from scripts.training.train_carbon_conditional_96 import load_manifest_specs


def test_mixed_unit_manifest_guard_and_openimpala_template_and_tile_symmetry(tmp_path: Path) -> None:
    assert _compute_tile_starts(160, 96, overlap=0.25) == [0, 64]
    starts_200 = _compute_tile_starts(200, 96, overlap=0.5)
    assert starts_200 == [0, 35, 69, 104]

    bad_manifest = tmp_path / "mixed_uncalibrated.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "scans": [
                    {"state": "i12_a", "beamline": "DLS_I12", "load_unit": "mv_per_v", "load_mv_per_v": 0.01, "stress_kpa": None},
                    {"state": "k11_b", "beamline": "DLS_K11_DIAD", "load_unit": "newton", "load_mv_per_v": 15.0, "stress_kpa": None},
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="Cannot mix uncalibrated load units"):
        load_manifest_specs(bad_manifest, tmp_path, use_stress_kpa=False)

    good_manifest = tmp_path / "mixed_calibrated.json"
    good_manifest.write_text(
        json.dumps(
            {
                "scans": [
                    {"state": "i12_0kpa", "beamline": "DLS_I12", "load_unit": "mv_per_v", "load_mv_per_v": 0.001, "stress_kpa": 0.0},
                    {"state": "k11_250kpa", "beamline": "DLS_K11_DIAD", "load_unit": "newton", "load_mv_per_v": 12.0, "stress_kpa": 250.0},
                ]
            }
        )
    )
    specs, _, _ = load_manifest_specs(good_manifest, tmp_path, use_stress_kpa=False)
    assert [s["load_value"] for s in specs] == [0.0, 250.0]
    assert all(bool(s["used_stress_kpa"]) for s in specs)

    tpl = tmp_path / "custom_tortuosity.ini"
    tpl.write_text(
        "FILE={tiff_path}\nPHASE={phase}\nLABEL={transport_phase}\nCOND={phase_conductivities}\nOUT={output_prefix}\n"
    )
    fake_tif = tmp_path / "sample.tif"
    fake_tif.write_bytes(b"II*\x00")
    suite = generate_openimpala_job_suite(
        tiff_entries=[
            {
                "method": "porousdiff",
                "state": "tio2_200kpa",
                "material": "tio2_anode",
                "beamline": "DLS_I12",
                "load_value": 200.0,
                "tiff_path": fake_tif,
                "num_phases": 3,
            }
        ],
        suite_dir=tmp_path / "oi_suite",
        template_ini=tpl,
        include_hetero_solid=True,
    )
    assert suite["num_jobs"] == 4
    hetero_ini = (tmp_path / "oi_suite" / "configs" / "porousdiff__tio2_200kpa__sample__solid_hetero_electronic.ini").read_text()
    assert "COND=1:1.0,2:0.01" in hetero_ini


def test_peer_review_bugfixes_units_resume_tortuosity_tall_baselines_and_stats(tmp_path: Path) -> None:
    diag_vol = np.ones((24, 26, 24), dtype=np.uint8)
    for z in range(24):
        diag_vol[z, z : z + 2, 10:12] = 0
    tau_26 = geodesic_pore_tortuosity(diag_vol, axis=0, connectivity=26)
    tau_6 = geodesic_pore_tortuosity(diag_vol, axis=0, connectivity=6)
    assert abs(tau_26 - float(np.sqrt(2.0))) < 0.015, f"Expected ~1.4142, got {tau_26}"
    assert tau_6 > 1.90

    assert resolve_scan_load_value({"state": "s0", "stress_kpa": 0.0, "load_mv_per_v": 0.008}, True) == 0.0
    missing_kpa_manifest = tmp_path / "missing_kpa.json"
    missing_kpa_manifest.write_text(
        json.dumps(
            {
                "scans": [
                    {"state": "s1", "load_mv_per_v": 0.008, "stress_kpa": 68.0},
                    {"state": "s2", "load_mv_per_v": 0.033, "stress_kpa": None},
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="lack calibrated stress_kpa"):
        load_manifest_specs(missing_kpa_manifest, tmp_path, use_stress_kpa=True)

    rng = np.random.default_rng(99)
    data_root = tmp_path / "unit_data"
    out_root = tmp_path / "unit_out"
    p_sz = 16
    ver = "unit_v1"
    mv_scans = []
    for st, mv, sf in [("v_low", 0.010, 0.12), ("v_mid", 0.020, 0.20), ("v_high", 0.033, 0.30)]:
        pdir = f"patches_{st}_{p_sz}_{ver}"
        for sp, n_p in (("train", 3), ("val", 2)):
            sd = data_root / pdir / sp
            sd.mkdir(parents=True, exist_ok=True)
            arr = (rng.random((n_p, p_sz, p_sz, p_sz)) < sf).astype(np.uint8)
            arr[:, :, 4, 4] = 1
            np.save(sd / "patches.npy", arr)
        mv_scans.append(
            {
                "state": st,
                "material": "virgin_carbon",
                "beamline": "DLS_I12",
                "is_repeat_or_secondary": False,
                "load_unit": "mv_per_v",
                "load_mv_per_v": mv,
                "stress_kpa": round(mv * 8500.0, 2),
                "effective_voxel_size_um": 1.6,
                "num_phases": 2,
                "patch_dir_name": pdir,
            }
        )
    mv_manifest = data_root / "bundle_manifest.json"
    mv_manifest.write_text(json.dumps({"version": ver, "patch_size": p_sz, "scans": mv_scans}, indent=2))

    exp_mv = "mv_unit_check"
    base_train_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "training" / "train_carbon_conditional_96.py"),
        "--experiment",
        exp_mv,
        "--data-root",
        str(data_root),
        "--output-root",
        str(out_root),
        "--manifest-json",
        str(mv_manifest),
        "--version",
        ver,
        "--patch-size",
        str(p_sz),
        "--channels",
        "8,16",
        "--attention-levels",
        "0,1",
        "--num-res-blocks",
        "1",
        "--norm-groups",
        "4",
        "--timesteps",
        "20",
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--exclude-states",
        "v_mid",
        "--allow-cpu",
    ]
    subprocess.run(base_train_cmd, check=True)

    leaked_cmd = [arg for arg in base_train_cmd if arg not in ("--exclude-states", "v_mid")] + [
        "--epochs",
        "2",
        "--resume",
    ]
    res_leak = subprocess.run(leaked_cmd, capture_output=True, text=True)
    assert res_leak.returncode != 0
    assert "Refusing --resume" in (res_leak.stderr + res_leak.stdout)

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "sample_carbon_conditional_96.py"),
            "--experiment",
            exp_mv,
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(mv_manifest),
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
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "evaluate_beamtime_multiplier.py"),
            "--experiments",
            f"porousdiff={exp_mv}",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(mv_manifest),
            "--version",
            ver,
            "--patch-size",
            str(p_sz),
            "--heldout-states",
            "v_mid",
            "--include-virtual-compression",
            "--virtual-steps",
            "4",
            "--allow-cpu",
        ],
        check=True,
    )
    mv_rep = json.loads(
        (out_root / "results" / exp_mv / "beamtime_benchmark" / "beamtime_multiplier_report.json").read_text()
    )
    assert mv_rep["v_mid"]["load_unit"] == "mV/V"
    assert abs(float(mv_rep["v_mid"]["load_value"]) - 0.020) < 1e-6
    assert mv_rep["v_mid"]["virtual_compression_diagnostics"]["is_extrapolated"] is False

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "optimize_clamping_pressure.py"),
            "--experiments",
            f"porousdiff={exp_mv}",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(mv_manifest),
            "--version",
            ver,
            "--patch-size",
            str(p_sz),
            "--bootstrap",
            "15",
            "--allow-cpu",
        ],
        check=True,
    )
    mv_opt = json.loads(
        (out_root / "results" / exp_mv / "clamping_optimization" / "optimal_clamping_summary.json").read_text()
    )
    assert 0.009 <= float(mv_opt["virgin_carbon"]["porousdiff"]["optimal_load"]) <= 0.034

    tall_scan = tmp_path / "Virgin_0p008mVV"
    tall_scan.mkdir(parents=True)
    for z in range(80):
        slc = np.full((96, 96), 10000, dtype=np.uint16)
        slc[rng.random((96, 96)) < 0.14] = 18000
        tifffile.imwrite(tall_scan / f"slice_{z:04d}.tif", slc)
    tall_sum = stream_bundle_single_scan(
        scan_dir=tall_scan,
        output_dir=tmp_path / "tall_bundle",
        version="tall_v1",
        delta_threshold=4000.0,
        sigma=0.0,
        roi_radius_fraction=0.95,
        patch_size=16,
        spatial_bin=1,
        stride_xy=16,
        stride_z=8,
        max_patches=12,
        min_interval_length=16,
        seam_margin=0,
        val_fraction=0.45,
    )
    assert int(tall_sum["val_tall_depth"]) >= 32  # type: ignore[arg-type]
    tall_pdir = tmp_path / "tall_bundle" / str(tall_sum["patch_dir_name"]) / "val" / "tall_patches.npy"
    assert tall_pdir.is_file()
    assert (
        compute_mirror_tiled_fraction(
            source_depth=int(tall_sum["val_tall_depth"]),  # type: ignore[arg-type]
            output_depth=16,
            initial_solid_fraction=0.14,
            target_solid_fraction=0.28,
        )
        == 0.0
    )

    mixed_recs = {
        10.0: [{"d_eff_pore_z": 0.5, "sigma_eff_solid_z": 0.05, "active_wired_interface": 0.1, "used_openimpala": 1.0}],
        50.0: [{"d_eff_pore_z": 0.3, "sigma_eff_solid_z": 0.09, "active_wired_interface": 0.2, "used_openimpala": 0.0}],
    }
    with pytest.raises(ValueError, match="Refusing to mix OpenImpala"):
        find_optimal_clamping_pressure(mixed_recs, n_bootstrap=10)

    xrd_csv2 = tmp_path / "xrd_partial.csv"
    sfs = [0.10, 0.16, 0.22, 0.28, 0.34]
    pinch_excess = [1.1, 1.8, 1.3, 2.4, 2.0]
    mock_rep2: dict[str, object] = {}
    with xrd_csv2.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["state", "pure_sf_signal", "true_pinch_signal"])
        wr.writeheader()
        for i, (sf_i, pe_i) in enumerate(zip(sfs, pinch_excess)):
            st_i = f"k11_{i}"
            mock_rep2[st_i] = {
                "material": "cuhcf_cathode",
                "load_value": float(50 * i),
                "real": {
                    "metrics": {
                        "solid_fraction": {"mean": sf_i},
                        "z_pinch_contact_density": {"mean": sf_i * 2.0 + 0.001 * pe_i},
                        "specific_z_pinch_excess": {"mean": pe_i},
                    }
                },
                "methods": {},
            }
            wr.writerow(
                {
                    "state": st_i,
                    "pure_sf_signal": round(10.0 * sf_i, 5),
                    "true_pinch_signal": round(2.0 * sf_i + 3.0 * pe_i, 5),
                }
            )
    p_corr = correlate_xrd_with_microstructure(xrd_csv2, mock_rep2, tmp_path / "xrd_partial_out")
    assert abs(p_corr["correlations"]["pure_sf_signal"]["real_z_pinch_contact_density"]["partial_pearson_r_given_sf"]) < 0.05
    assert p_corr["correlations"]["true_pinch_signal"]["real_specific_z_pinch_excess"]["partial_pearson_r_given_sf"] > 0.95

    raw_3d = np.zeros((16, 16, 16), dtype=np.uint8)
    raw_3d[:, 6:10, 6:10] = 1
    binned_3d = downsample_volume_rev(raw_3d, factor=2)
    topo_audit = audit_binning_topology_preservation(raw_3d, binned_3d)
    assert topo_audit["pore_percolation_agreement"] == 1.0
    assert abs(topo_audit["solid_fraction_abs_err"]) < 1e-6


def test_cli_manifest_state_subset_and_checkpoint_safeguards(tmp_path: Path) -> None:
    scans = [
        {"state": "DLS_I12__tio2_0p008mVV", "source_folder": "tio2_0p008mVV"},
        {"state": "DLS_I12__tio2_0p030mVV", "source_folder": "tio2_0p030mVV"},
        {"state": "DLS_K11__cuhcf_0p030mVV", "source_folder": "cuhcf_0p030mVV"},
    ]
    assert resolve_manifest_state_subset(scans, ["tio2_0p030mVV"], "--exclude-states") == {
        "DLS_I12__tio2_0p030mVV"
    }
    assert resolve_manifest_state_subset(scans, ["DLS_I12__tio2_0p008mVV"]) == {
        "DLS_I12__tio2_0p008mVV"
    }
    with pytest.raises(ValueError, match="Unknown state"):
        resolve_manifest_state_subset(scans, ["tio2_0p030_typo"], "--exclude-states")

    dup_scans = [
        {"state": "DLS_I12__tio2_0p030mVV"},
        {"state": "DLS_K11__tio2_0p030mVV"},
    ]
    with pytest.raises(ValueError, match="Ambiguous state"):
        resolve_manifest_state_subset(dup_scans, ["tio2_0p030mVV"], "--heldout-states")

    ckpt_dir = tmp_path / "checkpoints" / "exp_demo"
    ckpt_dir.mkdir(parents=True)
    latest = ckpt_dir / "latest.pth"
    latest.write_bytes(b"stub")
    assert resolve_checkpoint_path(tmp_path, "exp_demo", Path("latest.pth")) == latest
    assert resolve_checkpoint_path(tmp_path, "exp_demo", Path("nonexistent.pth")) is None

    bundle_root = tmp_path / "bundle_dir"
    val_dir = bundle_root / "DLS_I12__tio2_0p030mVV_binary_patches24_v1" / "val"
    val_dir.mkdir(parents=True)
    resolved_split = resolve_patch_split_dir(
        tmp_path / "missing_default_data_root",
        "DLS_I12__tio2_0p030mVV",
        24,
        "v1",
        "val",
        patch_dir_name="DLS_I12__tio2_0p030mVV_binary_patches24_v1",
        fallback_root=bundle_root,
    )
    assert resolved_split == val_dir


def test_reviewer_round2_noop_baseline_multiseed_grid_bounds_and_provenance(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    src_vols = (rng.random((3, 16, 16, 16)) < 0.14).astype(np.uint8)
    fid_copy = compute_virtual_compression_fidelity(
        source_volumes=src_vols,
        compressed_volumes=src_vols.copy(),
        same_load_reconstructions=src_vols.copy(),
        is_target_same_as_source=False,
    )
    assert fid_copy["changed_voxel_fraction_vs_source"] == 0.0
    assert fid_copy["mean_delta_solid_fraction"] == 0.0
    assert fid_copy["is_near_identity_copy"] is True

    fid_same_target = compute_virtual_compression_fidelity(
        source_volumes=src_vols,
        compressed_volumes=src_vols.copy(),
        is_target_same_as_source=True,
    )
    assert fid_same_target["is_near_identity_copy"] is False

    comp_vols = src_vols.copy()
    comp_vols[:, :6, :6, :6] = 1
    fid_comp = compute_virtual_compression_fidelity(
        source_volumes=src_vols,
        compressed_volumes=comp_vols,
        is_target_same_as_source=False,
    )
    assert fid_comp["mean_delta_solid_fraction"] > 0.02
    assert fid_comp["is_near_identity_copy"] is False

    four_loads = [68.0, 153.0, 255.0, 374.0]
    recs_4pt: dict[float, list[dict[str, float]]] = {}
    for lv in four_loads:
        d_eff = max(0.015, 0.55 * np.exp(-lv / 105.0))
        sig_eff = 0.02 + 0.14 * (1.0 - np.exp(-lv / 55.0))
        act_if = 0.10 + 0.24 * (1.0 - np.exp(-lv / 50.0)) * np.exp(-max(0.0, lv - 130.0) / 140.0)
        recs_4pt[lv] = [
            {
                "solid_fraction": 0.11 + 0.0004 * lv,
                "porosity": 0.89 - 0.0004 * lv,
                "strain_z": min(0.50, (lv - 68.0) / 600.0),
                "d_eff_pore_z": d_eff,
                "sigma_eff_solid_z": sig_eff,
                "permeability_ck_um2": 12.0 * d_eff,
                "active_wired_interface": act_if,
                "used_openimpala": 0.0,
            }
            for _ in range(3)
        ]
    opt_4pt = find_optimal_clamping_pressure(recs_4pt, n_bootstrap=20, seed=7)
    asr_4pt = opt_4pt["newman_asr"]  # type: ignore[index]
    assert float(asr_4pt["nearest_discrete_load_asr"]) == 153.0  # type: ignore[index]
    assert float(asr_4pt["grid_spacing_halfwidth_asr"]) == 51.0  # type: ignore[index]
    assert "not parameter-free" in str(asr_4pt["parameter_note"])  # type: ignore[index]

    data_root = tmp_path / "ms_data"
    out_root = tmp_path / "ms_out"
    p_sz = 16
    ver = "ms_v1"
    scans = []
    for st, kpa, sf in [("c_68", 68.0, 0.11), ("c_153", 153.0, 0.16), ("c_255", 255.0, 0.23)]:
        pdir = f"patches_{st}_{p_sz}_{ver}"
        for sp, n_p in (("train", 2), ("val", 2)):
            sd = data_root / pdir / sp
            sd.mkdir(parents=True, exist_ok=True)
            arr = (rng.random((n_p, p_sz, p_sz, p_sz)) < sf).astype(np.uint8)
            arr[:, :, 4, 4] = 1
            np.save(sd / "patches.npy", arr)
        scans.append(
            {
                "state": st,
                "material": "virgin_carbon",
                "beamline": "DLS_I12",
                "is_repeat_or_secondary": False,
                "load_mv_per_v": round(kpa / 8500.0, 5),
                "stress_kpa": kpa,
                "strain_z": round((kpa - 68.0) / 500.0, 4),
                "effective_voxel_size_um": 1.6,
                "num_phases": 2,
                "patch_dir_name": pdir,
            }
        )
    manifest_p = data_root / "bundle_manifest.json"
    manifest_p.write_text(json.dumps({"version": ver, "patch_size": p_sz, "scans": scans}, indent=2))

    for s_idx, (exp_n, w_src, sf_bias) in enumerate([("pd_s42", "ema", -0.01), ("pd_s43", "raw", +0.015)]):
        s_base = out_root / "results" / exp_n / "samples"
        s_base.mkdir(parents=True, exist_ok=True)
        (s_base / "sampling_provenance.json").write_text(
            json.dumps(
                {
                    "experiment": exp_n,
                    "weight_source": w_src,
                    "is_pre_registered_ema": (w_src == "ema"),
                    "seed": 42 + s_idx,
                },
                indent=2,
            )
        )
        for st, _, sf in [("c_68", 68.0, 0.11), ("c_153", 153.0, 0.16), ("c_255", 255.0, 0.23)]:
            st_d = s_base / st
            st_d.mkdir(parents=True, exist_ok=True)
            g_arr = (rng.random((2, p_sz, p_sz, p_sz)) < max(0.05, sf + sf_bias)).astype(np.uint8)
            g_arr[:, :, 4, 4] = 1
            np.save(st_d / "generated_samples.npy", g_arr)

    bench_out = tmp_path / "ms_bench"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "evaluate_beamtime_multiplier.py"),
            "--experiments",
            "porousdiff=pd_s42,pd_s43",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--out-dir",
            str(bench_out),
            "--manifest-json",
            str(manifest_p),
            "--version",
            ver,
            "--patch-size",
            str(p_sz),
            "--use-stress-kpa",
            "--heldout-states",
            "c_255",
        ],
        check=True,
    )
    ms_rep = json.loads((bench_out / "beamtime_multiplier_report.json").read_text())
    held_m = ms_rep["c_255"]["methods"]
    assert "noop_uncompressed" in held_m
    assert held_m["noop_uncompressed"]["s2_improvement_over_noop"] == 0.0
    pd_m = held_m["porousdiff"]
    assert pd_m["num_seeds"] == 2
    assert pd_m["s2_rmse_std"] >= 0.0
    assert len(pd_m["per_seed_s2_rmse"]) == 2
    assert pd_m["provenance"]["used_non_ema_debug_weights"] is True
    assert pd_m["metrics"]["solid_fraction"]["seed_std"] > 0.0

    clamp_out = tmp_path / "ms_clamp"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "optimize_clamping_pressure.py"),
            "--experiments",
            "porousdiff=pd_s42,pd_s43",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--out-dir",
            str(clamp_out),
            "--manifest-json",
            str(manifest_p),
            "--version",
            ver,
            "--patch-size",
            str(p_sz),
            "--use-stress-kpa",
            "--bootstrap",
            "15",
        ],
        check=True,
    )
    ms_clamp = json.loads((clamp_out / "optimal_clamping_summary.json").read_text())
    vc_clamp = ms_clamp["virgin_carbon"]
    assert "noop_uncompressed" in vc_clamp
    assert vc_clamp["porousdiff"]["multi_seed"]["num_seeds"] == 2
    assert len(vc_clamp["porousdiff"]["multi_seed"]["per_seed_optimal_load_asr"]) == 2
    assert vc_clamp["porousdiff"]["provenance"]["used_non_ema_debug_weights"] is True
