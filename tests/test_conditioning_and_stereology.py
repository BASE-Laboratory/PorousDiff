"""Tests for v0.5.3 scientific upgrades:
  - Smooth low-frequency Fourier (`max_period=1.0`), `smooth_mlp`, and `use_z_coord_channel=True` conditioning
  - Anisotropy-preserving symmetries (`allow_z_flip=False` default, `allow_xy_rot90=False` D_2(XY))
  - Boundary-clipped 3D marching-cubes SSA (`ssa_*_mc`, cylinder vs Cauchy-Crofton gap, 3-phase inclusion-exclusion)
  - Explicit 6-connected vs 26-connected solid percolation
  - Isotropic 3D (`3x3x3`) partial-volume carbon halo cleanup + `audit_halo_anisotropy_preservation`
  - Symmetric CFG `guidance_scale_inv` in DDIM virtual compression
  - Gate 0 XY isotropy audit, strict Gate 1 (`affine_z_squash_pchip`, orthoslices, tiled vs tall audit),
    interior LOO summary plotting, and Newman ASR contact-resistance sensitivity.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from porousdiff.data import (
    LoadConditionedPatchDataset,
    apply_compression_safe_symmetry,
    symmetry_group_order,
)
from porousdiff.metrics import (
    connectivity_and_percolation,
    directional_chord_metrics,
    evaluate_multiphase_physics,
    evaluate_volume_physics,
    marching_cubes_surface_area,
    specific_surface_area,
    summarize_metric_records,
)
from porousdiff.models import ContinuousLoadConditionedUNet, build_noise_scheduler
from porousdiff.preprocessing import (
    audit_halo_anisotropy_preservation,
    segment_volume_multiphase,
    strip_partial_volume_carbon_halo,
)
from porousdiff.virtual_compression import (
    compute_virtual_compression_fidelity,
    virtual_compress_volumes,
)
from porousdiff_workflows.optimization import (
    compute_transport_and_fom_record,
    find_optimal_clamping_pressure,
)
from scripts.evaluation.evaluate_beamtime_multiplier import (
    evaluate_gate1_verdict,
    evaluate_tiled_vs_tall_reference,
    save_orthoslice_comparison_panel,
    summarize_interior_loo_reports,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_smooth_low_freq_and_smooth_mlp_and_z_coord_channel_conditioning() -> None:
    torch.manual_seed(5)
    x = torch.randn(2, 2, 12, 12, 12)
    t = torch.tensor([20, 75], dtype=torch.long)
    loads = torch.tensor([50.0, 300.0], dtype=torch.float32)
    mats = torch.tensor([0, 1], dtype=torch.long)

    # 1. Default fourier_max_period == 1.5 and use_z_coord_channel == True
    m_lowf = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=50.0,
        load_max=300.0,
        conditioning_mode="multiscale_fourier",
        use_z_coord_channel=True,
        use_flash_attention=False,
        num_phases=3,
        num_materials=3,
    )
    assert m_lowf.fourier_max_period == pytest.approx(1.5)
    out_lowf = m_lowf(x, t, loads, material_ids=mats)
    assert out_lowf.shape == x.shape

    # 2. Pure raw-scalar smooth_mlp mode (zero sinusoidal frequencies)
    m_mlp = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=50.0,
        load_max=300.0,
        conditioning_mode="smooth_mlp",
        use_z_coord_channel=True,
        use_flash_attention=False,
        num_phases=3,
        num_materials=3,
    )
    out_mlp = m_mlp.forward_cfg(x, t, loads, guidance_scale=1.5, material_ids=mats)
    assert out_mlp.shape == x.shape
    assert torch.isfinite(out_mlp).all()


def test_symmetry_defaults_preserve_z_gradient_and_xy_machine_direction(tmp_path: Path) -> None:
    # Plunger-compacted volume: dense top Z half, sparse bottom Z half; fibres aligned along X (chord_x > chord_y)
    vol = np.zeros((16, 16, 16), dtype=np.uint8)
    vol[0:6, 2::3, 1:15] = 1   # Dense top with long X fibres (length 14 in X, width 1 in Y)
    vol[10:16, 6, 2:14] = 1    # Sparse bottom

    assert symmetry_group_order(allow_z_flip=False, allow_xy_rot90=True) == 8
    assert symmetry_group_order(allow_z_flip=False, allow_xy_rot90=False) == 4
    assert symmetry_group_order(allow_z_flip=True, allow_xy_rot90=False) == 8

    # Default allow_z_flip=False NEVER flips top and bottom Z halves
    for sid in range(16):
        aug_no_z = apply_compression_safe_symmetry(vol, sid)
        assert float(aug_no_z[:8].mean()) > float(aug_no_z[8:].mean())

    # allow_xy_rot90=False restricts to D_2(XY) (180 deg + X/Y flips) so chord_x > chord_y is preserved!
    base_ch = directional_chord_metrics(vol, phase=1)
    assert base_ch["solid_inplane_x_over_y"] > 5.0
    for sid in range(8):
        aug_d2 = apply_compression_safe_symmetry(vol, sid, allow_z_flip=False, allow_xy_rot90=False)
        ch_d2 = directional_chord_metrics(aug_d2, phase=1)
        assert ch_d2["solid_chord_x"] == pytest.approx(base_ch["solid_chord_x"])
        assert ch_d2["solid_chord_y"] == pytest.approx(base_ch["solid_chord_y"])

    # Dataset defaults to allow_z_flip=False and respects allow_xy_rot90=False
    sdir = tmp_path / "s0_binary_patches16_sym_v1" / "train"
    sdir.mkdir(parents=True)
    np.save(sdir / "patches.npy", vol[np.newaxis, ...])
    ds = LoadConditionedPatchDataset(
        data_root=tmp_path,
        states={"s0": 100.0},
        split="train",
        patch_size=16,
        version="sym_v1",
        augment=True,
        allow_xy_rot90=False,
    )
    assert ds.allow_z_flip is False
    assert ds.allow_xy_rot90 is False
    sample_x, _ = ds[0]
    assert float((sample_x[0, :8] > 0).float().mean()) > float((sample_x[0, 8:] > 0).float().mean())


def test_marching_cubes_ssa_anisotropic_cylinder_and_3phase_inclusion_exclusion() -> None:
    vox = 1.5
    n = 48

    # 1. Flat horizontal Z-slab spanning full XY domain: exact interior SSA is 2 / (n * vox) (zero side-wall cap leakage)
    slab = np.zeros((n, n, n), dtype=np.uint8)
    slab[16:32, :, :] = 1
    ssa_slab = marching_cubes_surface_area(slab, voxel_size=vox)
    exact_slab_ssa = 2.0 / (n * vox)
    assert ssa_slab == pytest.approx(exact_slab_ssa, rel=1e-4)

    # 2. Horizontal cylinder along X (anisotropic felt fibre):
    #    Isotropic 2/3 Cauchy-Crofton underestimates lateral cylinder area by ~15% (2/3 * 4/pi = 8/(3*pi) = 0.849),
    #    whereas marching cubes tracks true 2*pi*R*L / V within ~6%!
    yy, zz = np.ogrid[:n, :n]
    c = (n - 1) / 2.0
    rad = 10.0
    cyl_yz = ((yy - c) ** 2 + (zz - c) ** 2) <= rad**2
    cyl_x = np.broadcast_to(cyl_yz[:, :, np.newaxis], (n, n, n)).transpose(1, 0, 2).copy().astype(np.uint8)
    ssa_cyl = specific_surface_area(cyl_x, voxel_size=vox)
    exact_cyl_ssa = (2.0 * math.pi * (rad * vox) * (n * vox)) / ((n * vox) ** 3)
    mc_rel_err = abs(ssa_cyl["ssa_total_mc"] - exact_cyl_ssa) / exact_cyl_ssa
    cc_rel_err = abs(ssa_cyl["ssa_total_cc"] - exact_cyl_ssa) / exact_cyl_ssa
    assert mc_rel_err < 0.07
    assert cc_rel_err > 0.12
    assert ssa_cyl["ssa_mc_over_cc_ratio"] > 1.10

    # 3. 3-phase coated cylinder: exact inclusion-exclusion marching-cubes interfacial areas
    r2 = (yy - c) ** 2 + (zz - c) ** 2
    mp_slice = np.zeros((n, n), dtype=np.uint8)
    mp_slice[r2 <= 12.0**2] = 2
    mp_slice[r2 <= 8.0**2] = 1
    mp_vol = np.broadcast_to(mp_slice[np.newaxis, :, :], (24, n, n)).copy()
    mp_metrics = evaluate_multiphase_physics(mp_vol, voxel_size=vox)
    assert mp_metrics["ssa_pore_coating_mc"] > 0.0
    assert mp_metrics["ssa_carbon_coating_mc"] > 0.0
    assert mp_metrics["ssa_pore_carbon_mc"] == pytest.approx(0.0, abs=1e-4)
    # Sum of pore-facing pairwise MC areas equals total solid-pore MC SSA
    assert (mp_metrics["ssa_pore_coating_mc"] + mp_metrics["ssa_pore_carbon_mc"]) == pytest.approx(
        mp_metrics["ssa_total_mc"], rel=1e-3
    )


def test_explicit_6_vs_26_solid_connectivity() -> None:
    # Diagonal Z staircase fibre touching ONLY along edges/corners (no shared 6-connected faces)
    vol = np.zeros((12, 12, 12), dtype=np.uint8)
    vol[0, 0, 6] = 1
    for z in range(1, 12):
        vol[z, z, 6] = 2

    c6 = connectivity_and_percolation((vol >= 1).astype(np.uint8), solid_connectivity=6)
    c26 = connectivity_and_percolation((vol >= 1).astype(np.uint8), solid_connectivity=26)
    # In 6-connectivity each voxel is isolated (largest component = 1/12); in 26-connectivity all 12 connect!
    assert c6["solid_connected_fraction"] == pytest.approx(1.0 / 12.0)
    assert c6["solid_connected_fraction_6"] == pytest.approx(1.0 / 12.0)
    assert c6["solid_connected_fraction_26"] == pytest.approx(1.0)
    assert c26["solid_connected_fraction"] == pytest.approx(1.0)

    mp = evaluate_multiphase_physics(vol, voxel_size=1.0)
    # 11 coating voxels: in 6-conn each is isolated (largest solid component holds 1/11 of coating),
    # whereas in 26-conn all 11 coating voxels connect to the carbon fibre (11/11 = 1.0)!
    assert mp["wired_coating_fraction"] == pytest.approx(1.0 / 11.0)
    assert mp["wired_coating_fraction_6"] == pytest.approx(1.0 / 11.0)
    assert mp["wired_coating_fraction_26"] == pytest.approx(1.0)


def test_3d_halo_stripping_removes_z_cap_halo_and_preserves_anisotropy() -> None:
    # Isolated bright coating particle in 3D pore space + real 5x5x24 horizontal carbon fibre along X
    base = np.full((32, 48, 48), 10000.0, dtype=np.float32)
    base[10:18, 10:18, 10:18] = 28000.0  # Isolated coating cube in pore space
    base[14:19, 30:35, 6:42] = 18500.0   # Real 5-voxel thick carbon fibre along X
    base[14:19, 35:39, 16:32] = 28000.0  # Coating attached to real fibre
    blurred = gaussian_filter(base, sigma=1.1)

    vol_raw = segment_volume_multiphase(
        blurred, delta_carbon=4000.0, delta_coating=12000.0, sigma=0.0, strip_halo_px=0
    )
    vol_clean_3d = segment_volume_multiphase(
        blurred, delta_carbon=4000.0, delta_coating=12000.0, sigma=0.0, strip_halo_px=1
    )

    # Check Z-caps (z=8:10 and z=18:20) above/below the isolated coating cube [10:18]:
    # 2D slice-by-slice halo cleanup misses pure phase-1 Z-cap slices where phase 2 hasn't appeared yet,
    # whereas 3D (3x3x3) halo cleanup strips them cleanly!
    slice_2d_z9 = strip_partial_volume_carbon_halo(
        vol_raw[9], blurred[9] - 10000.0, delta_carbon=4000.0, delta_coating=12000.0, halo_px=1
    )
    assert int((vol_raw[8:10, 8:20, 8:20] == 1).sum()) > 5
    assert int((slice_2d_z9[8:20, 8:20] == 1).sum()) > 0  # 2D misses Z-cap rind!
    assert int((vol_clean_3d[8:22, 8:20, 8:20] == 1).sum()) == 0  # 3D strips Z-cap rind completely!

    # Real 5x5x36 carbon fibre stays intact and XY/Z chord anisotropy is preserved
    assert int((vol_clean_3d[14:19, 30:35, 6:42] == 1).sum()) > 400
    aniso_audit = audit_halo_anisotropy_preservation(vol_raw, vol_clean_3d)
    assert aniso_audit["solid_anisotropy_rel_drift"] < 0.25


def test_symmetric_cfg_virtual_compression_roundtrip_and_strict_gate1_and_newman_sensitivity(
    tmp_path: Path,
) -> None:
    # 1. Symmetric guidance_scale_inv == guidance_scale gives exact ODE roundtrip at target == source
    torch.manual_seed(21)
    model = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=50.0,
        load_max=300.0,
        use_flash_attention=False,
        num_phases=2,
        num_materials=1,
    ).eval()
    # Perturb null_embedding so CFG != 1.0 actively shifts predictions when inversion vs denoising mismatch
    with torch.no_grad():
        assert model.unet.class_embedding is not None
        model.unet.class_embedding.null_embedding.fill_(2.5)  # type: ignore[union-attr]
        for p in model.unet.out.parameters():
            p.normal_(0.0, 0.15)

    sched = build_noise_scheduler(
        sampler="ddim",
        num_train_timesteps=60,
        schedule="zero_snr_scaled_linear",
        prediction_type="v_prediction",
    )
    src = np.zeros((1, 12, 12, 12), dtype=np.uint8)
    src[:, :, 3:9, 3:9] = 1
    sym_out = virtual_compress_volumes(
        model=model,
        alphas_cumprod=sched.alphas_cumprod,
        source_volumes=src,
        source_load=50.0,
        target_loads=[50.0],
        num_steps=15,
        invert_strength=0.60,
        guidance_scale=2.0,
        guidance_scale_inv=None,  # Defaults to matching guidance_scale=2.0
        interface_smooth_sigma=0.0,
    )
    fid_sym = compute_virtual_compression_fidelity(src, sym_out[50.0], sym_out[50.0], is_target_same_as_source=True)
    assert fid_sym["same_load_solid_dice"] > 0.90

    # 2. Orthoslice panel, tiled vs tall column audit, strict Gate 1 pass/fail, and LOO summary plot
    real_v = np.zeros((2, 16, 16, 16), dtype=np.uint8)
    real_v[:, :, 4:12, 4:12] = 1
    ortho_png = tmp_path / "orthoslices_mid.png"
    save_orthoslice_comparison_panel(
        out_path=ortho_png,
        state_name="virgin_mid",
        load_val=150.0,
        unit_label="kPa",
        num_phases=2,
        named_volumes=[
            ("Real Held-Out XCT", real_v[0]),
            ("Blind affine_z_squash_pchip", real_v[0]),
            ("PorousDiff", real_v[0]),
        ],
    )
    assert ortho_png.is_file()

    tall_v = np.repeat(real_v, 2, axis=1)  # (2, 32, 16, 16)
    tiled_audit = evaluate_tiled_vs_tall_reference(
        tall_real_vols=tall_v, tiled_pred_vols=tall_v, voxel_size_um=3.2
    )
    comp = tiled_audit["comparison"]  # type: ignore[index]
    assert comp["solid_fraction"]["rel_err"] == pytest.approx(0.0)  # type: ignore[index]
    assert comp["geodesic_tortuosity_z"]["rel_err"] == pytest.approx(0.0)  # type: ignore[index]

    real_summ = summarize_metric_records([evaluate_volume_physics(v, voxel_size=3.2) for v in real_v])
    good_rep = {
        "v_mid": {
            "load_value": 150.0,
            "load_unit": "kPa",
            "real": {"metrics": real_summ},
            "methods": {
                "noop_uncompressed": {"s2_rmse": 0.080, "metrics": real_summ},
                "affine_z_squash_pchip": {"s2_rmse": 0.035, "metrics": real_summ},
                "porousdiff": {"s2_rmse": 0.012, "metrics": real_summ},
            },
        }
    }
    v_pass = evaluate_gate1_verdict(good_rep, heldout_states={"v_mid"}, target_method="porousdiff")
    assert v_pass["passed"] is True

    bad_rep = json.loads(json.dumps(good_rep))
    bad_rep["v_mid"]["methods"]["porousdiff"]["s2_rmse"] = 0.042  # Beats noop (0.080) but loses to blind affine (0.035)!
    v_fail = evaluate_gate1_verdict(bad_rep, heldout_states={"v_mid"}, target_method="porousdiff")
    assert v_fail["passed"] is False
    assert any("affine_z_squash_pchip" in msg for msg in v_fail["failures"])  # type: ignore[union-attr]

    rep_p = tmp_path / "r_mid.json"
    rep_p.write_text(json.dumps(good_rep))
    loo_sum = summarize_interior_loo_reports({"v_mid": rep_p}, tmp_path / "loo_out")
    assert loo_sum["num_interior_heldout_loads"] == 1
    assert (tmp_path / "loo_out" / "loo_predicted_vs_real.png").is_file()

    # 3. Gate 0 XY isotropy warning check + Newman ASR marching_cubes default & contact sensitivity
    mp_phys = evaluate_multiphase_physics(
        np.where(real_v[0] > 0, 2, 0).astype(np.uint8), voxel_size=3.2
    )
    fom_mc = compute_transport_and_fom_record(mp_phys, voxel_size_um=3.2)
    fom_cc = compute_transport_and_fom_record(mp_phys, voxel_size_um=3.2, ssa_mode="cauchy_crofton")
    assert fom_mc["active_wired_interface"] != pytest.approx(fom_cc["active_wired_interface"])

    recs_curve = {
        50.0: [{**fom_mc, "d_eff_pore_z": 0.45, "sigma_eff_solid_z": 0.04, "used_openimpala": 0.0}],
        200.0: [{**fom_mc, "d_eff_pore_z": 0.25, "sigma_eff_solid_z": 0.11, "used_openimpala": 0.0}],
    }
    opt_res = find_optimal_clamping_pressure(recs_curve, n_bootstrap=10)
    assert "n = 1 physical specimen punch" in str(opt_res["specimen_sample_size_note"])
    asr_res = opt_res["newman_asr"]  # type: ignore[index]
    assert asr_res["kinetic_area_convention"] == "marching_cubes"  # type: ignore[index]
    assert set(asr_res["contact_resistance_sensitivity"].keys()) == {  # type: ignore[index]
        "heuristic_pinch",
        "constant",
        "zero",
    }

    # Gate 0 audit_bundle_readiness flags strong X vs Y chord anisotropy
    aniso_root = tmp_path / "aniso_bundle"
    pdir = aniso_root / "patches_aniso_16_v1"
    for sp in ("train", "val"):
        (pdir / sp).mkdir(parents=True)
        av = np.zeros((2, 16, 16, 16), dtype=np.uint8)
        av[:, 2:14, 2::4, 1:15] = 1  # Long X chords, short 1-voxel Y chords
        np.save(pdir / sp / "patches.npy", av)
    man_p = aniso_root / "bundle_manifest.json"
    man_p.write_text(
        json.dumps(
            {
                "version": "v1",
                "patch_size": 16,
                "scans": [
                    {
                        "state": "s_low",
                        "material": "virgin_carbon",
                        "beamline": "DLS_I12",
                        "load_mv_per_v": 0.01,
                        "stress_kpa": 85.0,
                        "effective_voxel_size_um": 3.2,
                        "num_phases": 2,
                        "patch_size": 16,
                        "patch_dir_name": "patches_aniso_16_v1",
                    },
                    {
                        "state": "s_high",
                        "material": "virgin_carbon",
                        "beamline": "DLS_I12",
                        "load_mv_per_v": 0.03,
                        "stress_kpa": 255.0,
                        "effective_voxel_size_um": 3.2,
                        "num_phases": 2,
                        "patch_size": 16,
                        "patch_dir_name": "patches_aniso_16_v1",
                    },
                ],
            }
        )
    )
    audit_json = tmp_path / "gate0_out.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluation" / "audit_bundle_readiness.py"),
            "--manifest-json",
            str(man_p),
            "--data-root",
            str(aniso_root),
            "--version",
            "v1",
            "--patch-size",
            "16",
            "--out-json",
            str(audit_json),
        ],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    g0 = json.loads(audit_json.read_text())
    assert g0["passed"] is True
    assert any("--no-xy-rot90" in w for w in g0["warnings"])
    assert "ssa_mc_over_cc_ratio" in g0["groups"]["virgin_carbon__DLS_I12"]["states"][0]
