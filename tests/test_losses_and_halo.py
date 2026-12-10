"""Tests for physics-informed x0_hat loss, pinch-point DIAD XRD correlation, partial-volume halo cleanup,
and thin-scan buffered XY-sector splitting.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.losses import (
    PhysicsInformedDiffusionLoss,
    compute_coating_retention_diagnostics,
    hierarchical_support_penalty,
    reconstruct_x0,
)
from porousdiff.metrics import evaluate_multiphase_physics, summarize_metric_records
from porousdiff.models import ContinuousLoadConditionedUNet, build_noise_scheduler
from porousdiff.preprocessing import (
    enumerate_cylinder_xy_positions,
    segment_slice_multiphase,
    split_xy_positions_with_buffer,
)
from porousdiff_workflows.transport_and_xrd import correlate_xrd_with_microstructure
from scripts.preprocessing.prepare_local_drive_bundle import stream_bundle_single_scan


def test_pinch_point_and_solid_tortuosity_metrics(tmp_path: Path) -> None:
    vol = np.zeros((16, 16, 16), dtype=np.uint8)
    vol[:, 8, 8] = 1
    vol[5, 8, 8] = 2
    vol[10, 8, 9] = 2

    m = evaluate_multiphase_physics(vol, voxel_size=1.5)
    assert m["z_pinch_contact_density"] > 0.0
    assert abs(m["coating_pinch_fraction"] - 0.5) < 1e-6
    assert m["mean_coating_coordination"] >= 1.5
    assert np.isfinite(m["geodesic_solid_tortuosity_z"])
    assert abs(m["geodesic_solid_tortuosity_z"] - 1.0) < 1e-6

    report: dict[str, object] = {}
    xrd_csv = tmp_path / "diad_pinch.csv"
    with xrd_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["state", "fwhm_deg"])
        writer.writeheader()
        for idx, pinch_extra in enumerate([0, 1, 2, 3]):
            st = f"cuhcf_load_{idx}"
            v_i = vol.copy()
            for k in range(pinch_extra):
                z_pos = 2 + 2 * k
                v_i[z_pos - 1 : z_pos + 2, 4, 4] = 1
                v_i[z_pos, 4, 4] = 2
            rec = evaluate_multiphase_physics(v_i, voxel_size=1.5)
            summ = summarize_metric_records([rec])
            report[st] = {
                "material": "cuhcf_cathode",
                "load_value": float(50 * (idx + 1)),
                "real": {"metrics": summ},
                "methods": {"porousdiff": {"metrics": summ}},
            }
            writer.writerow({"state": st, "fwhm_deg": round(0.12 + 0.03 * idx, 4)})

    corr_out = correlate_xrd_with_microstructure(
        xrd_csv_path=xrd_csv,
        benchmark_report=report,
        out_dir=tmp_path / "xrd_out",
    )
    fwhm_corrs = corr_out["correlations"]["fwhm_deg"]
    assert "real_coating_pinch_fraction" in fwhm_corrs
    assert "real_z_pinch_contact_density" in fwhm_corrs
    assert fwhm_corrs["real_coating_pinch_fraction"]["pearson_r"] > 0.90
    assert (tmp_path / "xrd_out" / "diad_xrd_microstructure_correlation.png").is_file()


def test_physics_informed_loss_and_delamination_diagnostics() -> None:
    sched = build_noise_scheduler(
        sampler="ddpm",
        num_train_timesteps=100,
        schedule="zero_snr_scaled_linear",
        prediction_type="v_prediction",
    )
    x0 = torch.randn(2, 2, 8, 8, 8).clamp(-1.0, 1.0)
    noise = torch.randn_like(x0)
    t_ext = torch.tensor([0, 99], dtype=torch.long)
    x_t = sched.add_noise(original_samples=x0, noise=noise, timesteps=t_ext)
    v_true = sched.get_velocity(x0, noise, t_ext)
    x0_rec = reconstruct_x0(
        x_t=x_t,
        model_pred=v_true,
        timesteps=t_ext,
        alphas_cumprod=sched.alphas_cumprod,
        prediction_type="v_prediction",
        clamp_range=None,
    )
    assert torch.allclose(x0_rec, x0, atol=1e-4)

    w = torch.ones(2, dtype=torch.float32)
    valid_hier = torch.stack([torch.ones(2, 4, 4, 4), -torch.ones(2, 4, 4, 4)], dim=1)
    floating_hier = torch.stack([-torch.ones(2, 4, 4, 4), torch.ones(2, 4, 4, 4)], dim=1)
    assert float(hierarchical_support_penalty(valid_hier, w).item()) == 0.0
    assert float(hierarchical_support_penalty(floating_hier, w).item()) > 1.5

    model = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=10.0,
        load_max=400.0,
        num_phases=3,
        num_materials=3,
    )
    criterion = PhysicsInformedDiffusionLoss(
        alphas_cumprod=sched.alphas_cumprod,
        prediction_type="v_prediction",
    )
    loads = torch.tensor([25.0, 250.0])
    mats = torch.tensor([1, 2])
    voxs = torch.tensor([1.6, 1.6])
    pred = model(x_t, t_ext, loads, material_ids=mats, voxel_sizes=voxs)
    loss, stats = criterion(pred, v_true, x_t, x0, t_ext)
    loss.backward()
    assert np.isfinite(stats["loss_total"])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    mock_report = {
        "tio2_low": {
            "material": "tio2_anode",
            "beamline": "DLS_I12",
            "load_value": 20.0,
            "real": {"metrics": {"coating_to_carbon_ratio": {"mean": 0.40}}},
        },
        "tio2_high": {
            "material": "tio2_anode",
            "beamline": "DLS_I12",
            "load_value": 400.0,
            "real": {"metrics": {"coating_to_carbon_ratio": {"mean": 0.28}}},
        },
    }
    diag = compute_coating_retention_diagnostics(mock_report, spallation_drop_threshold=0.15)
    grp = diag["tio2_anode__DLS_I12"]
    assert grp["any_spallation_detected"] is True
    assert grp["states"]["tio2_high"]["possible_spallation"] is True  # type: ignore[index]


def test_partial_volume_carbon_halo_stripping_preserves_real_tpb() -> None:
    base = np.full((128, 128), 10000.0, dtype=np.float32)
    base[20:32, 20:32] = 28000.0
    base[65:105, 60:66] = 18000.0
    base[75:95, 66:73] = 28000.0
    blurred = gaussian_filter(base, sigma=1.1)

    seg_raw, _ = segment_slice_multiphase(
        blurred, delta_carbon=4000.0, delta_coating=12000.0, sigma=0.0, strip_halo_px=0
    )
    seg_clean, _ = segment_slice_multiphase(
        blurred, delta_carbon=4000.0, delta_coating=12000.0, sigma=0.0, strip_halo_px=1
    )

    isolated_raw = seg_raw[15:37, 15:37]
    isolated_clean = seg_clean[15:37, 15:37]
    assert int((isolated_raw == 1).sum()) > 10
    assert int((isolated_clean == 1).sum()) == 0
    assert int((isolated_clean == 2).sum()) > 50

    fibre_clean = seg_clean[65:105, 58:76]
    assert int((fibre_clean == 1).sum()) > 180
    assert int((fibre_clean == 2).sum()) > 90
    found_tpb = False
    for y in range(70, 100):
        for x in range(58, 74):
            patch2x2 = seg_clean[y : y + 2, x : x + 2]
            if set(np.unique(patch2x2)) == {0, 1, 2}:
                found_tpb = True
                break
    assert found_tpb


def test_thin_scan_auto_xy_sector_split_zero_overlap(tmp_path: Path) -> None:
    xy_pts = enumerate_cylinder_xy_positions((128, 128), patch_size=32, stride_xy=16, radius_fraction=0.95)
    xy_split = split_xy_positions_with_buffer(xy_pts, patch_size=32, val_fraction=0.25)
    assert len(xy_split["train"]) >= 1 and len(xy_split["val"]) >= 1
    for ty, tx in xy_split["train"]:
        for vy, vx in xy_split["val"]:
            overlap_y = (ty < vy + 32) and (vy < ty + 32)
            overlap_x = (tx < vx + 32) and (vx < tx + 32)
            assert not (overlap_y and overlap_x)

    scan_dir = tmp_path / "CuHCF_450kPa"
    scan_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for z in range(40):
        slc = np.full((128, 128), 10000, dtype=np.uint16)
        fibres = rng.random((128, 128)) < 0.18
        coat = fibres & (rng.random((128, 128)) < 0.35)
        slc[fibres] = 18000
        slc[coat] = 28000
        tifffile.imwrite(scan_dir / f"slice_{z:04d}.tif", slc)

    out_dir = tmp_path / "bundle_thin"
    summary = stream_bundle_single_scan(
        scan_dir=scan_dir,
        output_dir=out_dir,
        version="thin_v1",
        auto_multiphase=True,
        delta_threshold=4000.0,
        delta_coating_threshold=12000.0,
        sigma=0.0,
        roi_radius_fraction=0.95,
        patch_size=16,
        spatial_bin=2,
        stride_xy=8,
        stride_z=4,
        max_patches=20,
        min_interval_length=16,
        seam_margin=0,
        split_mode="auto",
    )
    assert summary["split_mode_used"] == "xy"
    pdir = out_dir / str(summary["patch_dir_name"])
    assert (pdir / "train" / "patches.npy").is_file()
    assert (pdir / "val" / "patches.npy").is_file()
