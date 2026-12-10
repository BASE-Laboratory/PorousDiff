"""Golden parity tests locking pre-refactor checkpoint loading, RNG split hashes, and metric values."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
import torch

from porousdiff.models import (
    ContinuousLoadConditionedUNet,
    EMAModel,
    build_trained_unet_from_payload,
    load_checkpoint_payload,
    save_ema_safetensors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
GOLDEN_JSON = FIXTURES_DIR / "v053_golden_reference.json"


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
        }
    )
    return env


def _resolve_script(*candidates: str) -> Path:
    for rel in candidates:
        p = REPO_ROOT / rel
        if p.is_file():
            return p
    raise FileNotFoundError(f"None of {candidates} exist under {REPO_ROOT}")


def _sha256_npy(path: Path) -> str:
    arr = np.load(path, allow_pickle=False)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _box_sum_3d_int32(arr: np.ndarray, k: int = 5) -> np.ndarray:
    """Exact 32-bit integer k x k x k sliding box sum (zero floating-point SIMD rounding)."""
    out = arr
    for axis in range(3):
        csum = np.cumsum(np.pad(out, [(1, 0) if a == axis else (0, 0) for a in range(3)]), axis=axis, dtype=np.int64)
        slc_hi = [slice(None)] * 3
        slc_lo = [slice(None)] * 3
        slc_hi[axis] = slice(k, None)
        slc_lo[axis] = slice(None, -k)
        out = csum[tuple(slc_hi)] - csum[tuple(slc_lo)]
    return out.astype(np.int32)


def _write_deterministic_drive_fixture(drive_root: Path) -> None:
    """Write a deterministic 2-material, 5-scan Paganin TIFF fixture using pure integer arithmetic."""
    rng = np.random.default_rng(12345)
    hw = 64
    n_slices = 192
    yy, xx = np.indices((hw, hw))
    in_circle = ((yy - 32) ** 2 + (xx - 32) ** 2) <= (27**2)

    scans = [
        ("Virgin_0p010mVV", 0.14, False),
        ("Virgin_0p040mVV", 0.28, False),
        ("TiO2_0p012mVV", 0.15, True),
        ("TiO2_0p026mVV", 0.22, True),
        ("TiO2_0p045mVV", 0.30, True),
    ]
    k = 5
    for folder, target_sf, coated in scans:
        rec = drive_root / folder / "rec_16bit_Paganin"
        rec.mkdir(parents=True, exist_ok=True)

        raw_grid = rng.integers(0, 1000, size=(n_slices + k - 1, hw + k - 1, hw + k - 1), dtype=np.int32)
        field = _box_sum_3d_int32(raw_grid, k=k)
        roi_vals = np.sort(field[:, in_circle].reshape(-1))
        thresh_idx = min(len(roi_vals) - 1, max(0, int(round((1.0 - target_sf) * len(roi_vals)))))
        thresh = int(roi_vals[thresh_idx])
        fibres = (field >= thresh) & in_circle[None, :, :]

        noise = rng.integers(-350, 351, size=(n_slices, hw, hw), dtype=np.int32)
        vol = 30_000 + noise
        vol[fibres] += 13_000
        if coated:
            coat_grid = rng.integers(0, 1000, size=(n_slices + k - 1, hw + k - 1, hw + k - 1), dtype=np.int32)
            coat_field = _box_sum_3d_int32(coat_grid, k=k)
            coat_vals = np.sort(coat_field[fibres].reshape(-1))
            coat_thresh = int(coat_vals[len(coat_vals) // 2])
            coat_mask = fibres & (coat_field >= coat_thresh)
            vol[coat_mask] += 16_000

        vol_u16 = np.clip(vol, 0, 65535).astype(np.uint16)
        for z in range(n_slices):
            slc = vol_u16[z].copy()
            slc[~in_circle] = 30_100
            tifffile.imwrite(rec / f"slice_{z:04d}.tif", slc)


def _checkpoint_specs() -> dict[str, dict[str, Any]]:
    return {
        "2phase_fourier": {
            "seed": 101,
            "filename_pth": "ckpt_v053_2phase.pth",
            "filename_sf": "ckpt_v053_2phase.safetensors",
            "config": {
                "patch_size": 16,
                "channels": [4, 8],
                "attention_levels": [False, True],
                "num_res_blocks": 1,
                "norm_groups": 2,
                "load_min": 50.0,
                "load_max": 400.0,
                "conditioning_mode": "multiscale_fourier",
                "fourier_max_period": 1.5,
                "cfg_mode": "all",
                "num_phases": 2,
                "num_materials": 1,
                "ref_voxel_size_um": 3.2,
                "use_ordinal_material_channel": False,
                "use_z_coord_channel": False,
                "use_stress_kpa": True,
                "timesteps": 40,
                "schedule": "zero_snr_scaled_linear",
                "prediction_type": "v_prediction",
            },
        },
        "3phase_zcoord": {
            "seed": 202,
            "filename_pth": None,
            "filename_sf": "ckpt_v053_3phase_zcoord.safetensors",
            "config": {
                "patch_size": 16,
                "channels": [4, 8],
                "attention_levels": [False, True],
                "num_res_blocks": 1,
                "norm_groups": 2,
                "load_min": 50.0,
                "load_max": 400.0,
                "conditioning_mode": "multiscale_fourier",
                "fourier_max_period": 1.5,
                "cfg_mode": "load_only",
                "num_phases": 3,
                "num_materials": 3,
                "ref_voxel_size_um": 3.2,
                "use_ordinal_material_channel": False,
                "use_z_coord_channel": True,
                "use_stress_kpa": True,
                "timesteps": 40,
                "schedule": "zero_snr_scaled_linear",
                "prediction_type": "v_prediction",
            },
        },
        "3phase_legacy": {
            "seed": 303,
            "filename_pth": "ckpt_v053_legacy.pth",
            "filename_sf": None,
            "config": {
                "patch_size": 16,
                "channels": [4, 8],
                "attention_levels": [False, True],
                "num_res_blocks": 1,
                "norm_groups": 2,
                "load_min": 50.0,
                "load_max": 400.0,
                "conditioning_mode": "legacy_crossattn",
                "fourier_max_period": 16.0,
                "cfg_mode": "all",
                "num_phases": 3,
                "num_materials": 3,
                "ref_voxel_size_um": 3.2,
                "use_ordinal_material_channel": False,
                "use_z_coord_channel": False,
                "use_stress_kpa": True,
                "timesteps": 40,
                "schedule": "zero_snr_scaled_linear",
                "prediction_type": "v_prediction",
            },
        },
    }


def _eval_model_probe(model: ContinuousLoadConditionedUNet, num_phases: int, seed: int) -> list[float]:
    gen = torch.Generator(device="cpu").manual_seed(seed + 900)
    c_in = 1 if num_phases == 2 else 2
    x = torch.randn((2, c_in, 8, 8, 8), generator=gen, dtype=torch.float32)
    t = torch.tensor([5, 25], dtype=torch.long)
    loads = torch.tensor([85.0, 221.0], dtype=torch.float32)
    mats = torch.tensor([0, 1], dtype=torch.long) if model.num_materials > 1 else None
    vox = torch.tensor([3.2, 3.2], dtype=torch.float32) if model.is_multimodal else None
    with torch.no_grad():
        out = model.forward_cfg(x, t, loads, guidance_scale=1.5, material_ids=mats, voxel_sizes=vox)
    flat = out.reshape(-1)
    idx = torch.linspace(0, flat.numel() - 1, steps=24).round().long()
    return [round(float(v), 7) for v in flat[idx].tolist()]


def _run_pipeline_for_parity(work_dir: Path) -> dict[str, Any]:
    drive_root = work_dir / "drive"
    bundle_dir = work_dir / "bundle"
    out_root = work_dir / "out"
    _write_deterministic_drive_fixture(drive_root)

    prep_script = _resolve_script(
        "scripts/prepare_dataset.py",
        "scripts/preprocessing/prepare_local_drive_bundle.py",
    )
    subprocess.run(
        [
            sys.executable,
            str(prep_script),
            "--drive-root",
            str(drive_root),
            "--output-dir",
            str(bundle_dir),
            "--version",
            "parity_v1",
            "--delta-threshold",
            "5500",
            "--delta-coating-threshold",
            "18000",
            "--sigma",
            "12",
            "--roi-radius-fraction",
            "0.88",
            "--patch-size",
            "16",
            "--spatial-bin",
            "2",
            "--stride-xy",
            "8",
            "--stride-z",
            "4",
            "--max-patches",
            "10",
            "--min-interval-length",
            "32",
            "--seam-margin",
            "0",
            "--kpa-per-mvv",
            "8500",
            "--voxel-size-um",
            "1.6",
            "--beamline",
            "DLS_I12",
            "--auto-multiphase",
        ],
        check=True,
        env=_subprocess_env(),
    )

    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    patch_hashes: dict[str, dict[str, str]] = {}
    manifest_summary: dict[str, dict[str, Any]] = {}
    for sc in sorted(manifest["scans"], key=lambda s: str(s["state"])):
        st = str(sc["state"])
        pdir = bundle_dir / str(sc["patch_dir_name"])
        entry_hashes = {
            "train_patches_sha256": _sha256_npy(pdir / "train" / "patches.npy"),
            "val_patches_sha256": _sha256_npy(pdir / "val" / "patches.npy"),
        }
        tall_p = pdir / "val" / "tall_patches.npy"
        if tall_p.is_file():
            entry_hashes["val_tall_patches_sha256"] = _sha256_npy(tall_p)
        patch_hashes[st] = entry_hashes
        manifest_summary[st] = {
            "material": sc["material"],
            "stress_kpa": round(float(sc["stress_kpa"]), 4),
            "num_phases": int(sc["num_phases"]),
            "split_mode_used": sc["split_mode_used"],
            "clean_solid_fraction_mean": round(float(sc["clean_solid_fraction_mean"]), 6),
            "clean_coating_fraction_mean": round(float(sc["clean_coating_fraction_mean"]), 6),
        }

    # Stage pre-refactor 3-phase safetensors checkpoint and deterministic generated samples
    exp = "parity_exp"
    ckpt_dir = out_root / "checkpoints" / exp
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sf_fixture = FIXTURES_DIR / "ckpt_v053_3phase_zcoord.safetensors"
    (ckpt_dir / "ema_weights.safetensors").write_bytes(sf_fixture.read_bytes())

    sample_script = _resolve_script(
        "scripts/sample.py",
        "scripts/evaluation/sample_carbon_conditional_96.py",
    )
    subprocess.run(
        [
            sys.executable,
            str(sample_script),
            "--experiment",
            exp,
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(bundle_dir / "bundle_manifest.json"),
            "--steps",
            "4",
            "--num-samples",
            "2",
            "--batch-size",
            "2",
            "--sweep-loads",
            "",
            "--seed",
            "42",
            "--allow-cpu",
        ],
        check=True,
        env=_subprocess_env(),
    )

    prob_path = (
        out_root
        / "results"
        / exp
        / "samples"
        / "DLS_I12__TiO2_0p026mVV"
        / "sample_001_prob.npy"
    )
    prob_flat = np.load(prob_path, allow_pickle=False).reshape(-1)
    prob_idx = np.linspace(0, prob_flat.size - 1, num=24).round().astype(np.int64)
    sample_prob_probes = [round(float(prob_flat[i]), 7) for i in prob_idx]

    eval_script = _resolve_script(
        "scripts/evaluate.py",
        "scripts/evaluation/evaluate_beamtime_multiplier.py",
    )
    eval_out = work_dir / "eval_out"
    subprocess.run(
        [
            sys.executable,
            str(eval_script),
            "--experiments",
            f"porousdiff={exp}",
            "--data-root",
            str(bundle_dir),
            "--output-root",
            str(out_root),
            "--out-dir",
            str(eval_out),
            "--manifest-json",
            str(bundle_dir / "bundle_manifest.json"),
            "--version",
            "parity_v1",
            "--patch-size",
            "16",
            "--heldout-states",
            "TiO2_0p026mVV",
            "--seed",
            "42",
        ],
        check=True,
        env=_subprocess_env(),
    )

    rep_path = (
        eval_out / "evaluation_report.json"
        if (eval_out / "evaluation_report.json").is_file()
        else eval_out / "beamtime_multiplier_report.json"
    )
    rep = json.loads(rep_path.read_text())
    held = rep["DLS_I12__TiO2_0p026mVV"]
    eval_numbers: dict[str, Any] = {
        "real_solid_fraction": float(held["real"]["metrics"]["solid_fraction"]["mean"]),
        "real_ssa_pore_coating_mc": float(held["real"]["metrics"]["ssa_pore_coating_mc"]["mean"]),
        "real_geodesic_tortuosity_z": float(held["real"]["metrics"]["geodesic_tortuosity_z"]["mean"]),
        "methods": {},
    }
    for m_name in ("noop_uncompressed", "affine_z_squash_pchip", "affine_z_squash", "pillar_pore_deletion", "porousdiff"):
        md = held["methods"][m_name]
        eval_numbers["methods"][m_name] = {
            "s2_rmse": float(md["s2_rmse"]),
            "solid_fraction": float(md["metrics"]["solid_fraction"]["mean"]),
            "ssa_pore_coating_mc": float(md["metrics"]["ssa_pore_coating_mc"]["mean"]),
        }

    clamp_script = _resolve_script(
        "scripts/clamping_sweep.py",
        "scripts/evaluation/optimize_clamping_pressure.py",
    )
    clamp_out = work_dir / "clamp_out"
    subprocess.run(
        [
            sys.executable,
            str(clamp_script),
            "--experiments",
            f"porousdiff={exp}",
            "--data-root",
            str(bundle_dir),
            "--output-root",
            str(out_root),
            "--out-dir",
            str(clamp_out),
            "--manifest-json",
            str(bundle_dir / "bundle_manifest.json"),
            "--version",
            "parity_v1",
            "--patch-size",
            "16",
            "--bootstrap",
            "25",
            "--seed",
            "42",
        ],
        check=True,
        env=_subprocess_env(),
    )
    clamp_rep = json.loads((clamp_out / "optimal_clamping_summary.json").read_text())
    tio2_real = clamp_rep["tio2_anode"]["real"]
    tio2_pd = clamp_rep["tio2_anode"]["porousdiff"]
    clamp_numbers = {
        "real_optimal_load": float(tio2_real["optimal_load"]),
        "real_optimal_fom": float(tio2_real["optimal_fom"]),
        "real_optimal_load_asr": float(tio2_real["newman_asr"]["optimal_load_asr"]),
        "real_min_asr_ohm_cm2": float(tio2_real["newman_asr"]["min_asr_ohm_cm2"]),
        "pd_optimal_load": float(tio2_pd["optimal_load"]),
        "pd_optimal_fom": float(tio2_pd["optimal_fom"]),
        "pd_optimal_load_asr": float(tio2_pd["newman_asr"]["optimal_load_asr"]),
        "pd_min_asr_ohm_cm2": float(tio2_pd["newman_asr"]["min_asr_ohm_cm2"]),
    }

    return {
        "patch_hashes": patch_hashes,
        "sample_prob_probes": sample_prob_probes,
        "manifest_summary": manifest_summary,
        "eval_heldout_tio2_0p026": eval_numbers,
        "clamping_tio2": clamp_numbers,
    }


def generate_golden_fixtures_once(work_dir: Path) -> None:
    """Record golden checkpoints and reference SHA-256 / JSON numbers at e99ff55."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_records: dict[str, Any] = {}

    for name, spec in _checkpoint_specs().items():
        cfg = spec["config"]
        torch.manual_seed(int(spec["seed"]))
        model = ContinuousLoadConditionedUNet(
            channels=cfg["channels"],
            attention_levels=cfg["attention_levels"],
            num_res_blocks=cfg["num_res_blocks"],
            norm_num_groups=cfg["norm_groups"],
            load_min=cfg["load_min"],
            load_max=cfg["load_max"],
            use_flash_attention=False,
            conditioning_mode=cfg["conditioning_mode"],
            fourier_max_period=cfg["fourier_max_period"],
            num_phases=cfg["num_phases"],
            num_materials=cfg["num_materials"],
            ref_voxel_size_um=cfg["ref_voxel_size_um"],
            use_ordinal_material_channel=cfg["use_ordinal_material_channel"],
            use_z_coord_channel=cfg["use_z_coord_channel"],
            cfg_mode=cfg["cfg_mode"],
        )
        # Populate non-zero weights on zero-init conv gates so every submodule contributes to forward_cfg
        gen = torch.Generator(device="cpu").manual_seed(int(spec["seed"]) + 17)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
        model.eval()
        ema = EMAModel(model, decay=0.99)
        ema.update(model)

        if spec["filename_pth"]:
            torch.save(
                {"epoch": 1, "global_step": 10, "config": cfg, "model": model.state_dict(), "ema": ema.state_dict()},
                FIXTURES_DIR / spec["filename_pth"],
            )
        if spec["filename_sf"]:
            save_ema_safetensors(ema, cfg, FIXTURES_DIR / spec["filename_sf"])

        load_file = FIXTURES_DIR / (spec["filename_sf"] or spec["filename_pth"])
        loaded_payload = load_checkpoint_payload(load_file, map_location="cpu")
        loaded_model, _ = build_trained_unet_from_payload(loaded_payload, device=torch.device("cpu"), prefer_ema=True)
        sd = loaded_model.state_dict()
        ckpt_records[name] = {
            "state_dict_keys": list(sd.keys()),
            "state_dict_shapes": {k: list(v.shape) for k, v in sd.items()},
            "probe_forward_cfg": _eval_model_probe(loaded_model, cfg["num_phases"], int(spec["seed"])),
        }

    pipeline_ref = _run_pipeline_for_parity(work_dir)
    GOLDEN_JSON.write_text(
        json.dumps(
            {
                "recorded_at_commit": "e99ff55",
                "checkpoints": ckpt_records,
                "pipeline": pipeline_ref,
            },
            indent=2,
        )
    )


def test_v053_checkpoint_state_dict_and_forward_parity() -> None:
    """Ensure model refactors preserve exact pre-refactor state_dict keys, shapes, and forward_cfg outputs."""
    assert GOLDEN_JSON.is_file(), f"Missing golden reference {GOLDEN_JSON}"
    golden = json.loads(GOLDEN_JSON.read_text())["checkpoints"]

    for name, spec in _checkpoint_specs().items():
        expected = golden[name]
        files_to_check = [
            FIXTURES_DIR / fn
            for fn in (spec["filename_pth"], spec["filename_sf"])
            if fn is not None
        ]
        for ckpt_file in files_to_check:
            assert ckpt_file.is_file(), f"Missing fixture checkpoint {ckpt_file}"
            payload = load_checkpoint_payload(ckpt_file, map_location="cpu")
            model, _ = build_trained_unet_from_payload(payload, device=torch.device("cpu"), prefer_ema=True)
            sd = model.state_dict()
            assert list(sd.keys()) == expected["state_dict_keys"], f"state_dict keys drifted for {name}"
            assert {k: list(v.shape) for k, v in sd.items()} == expected["state_dict_shapes"]

            probe = _eval_model_probe(model, int(spec["config"]["num_phases"]), int(spec["seed"]))
            assert probe == pytest.approx(expected["probe_forward_cfg"], rel=1e-5, abs=1e-5)


def test_v053_end_to_end_patch_hashes_and_evaluation_numerical_parity(tmp_path: Path) -> None:
    """Ensure dataset bundling RNG order, patch arrays, evaluation metrics, and clamping optima do not drift."""
    assert GOLDEN_JSON.is_file(), f"Missing golden reference {GOLDEN_JSON}"
    golden_pipe = json.loads(GOLDEN_JSON.read_text())["pipeline"]
    actual_pipe = _run_pipeline_for_parity(tmp_path)

    # 1. Bit-exact SHA-256 parity on train/patches.npy, val/patches.npy, and val/tall_patches.npy
    assert actual_pipe["patch_hashes"] == golden_pipe["patch_hashes"]
    assert actual_pipe["manifest_summary"] == golden_pipe["manifest_summary"]
    assert actual_pipe["sample_prob_probes"] == pytest.approx(
        golden_pipe["sample_prob_probes"], rel=1e-5, abs=1e-5
    )

    # 2. Numerical parity on held-out evaluation metrics and clamping optima
    exp_eval = golden_pipe["eval_heldout_tio2_0p026"]
    act_eval = actual_pipe["eval_heldout_tio2_0p026"]
    for key in ("real_solid_fraction", "real_ssa_pore_coating_mc", "real_geodesic_tortuosity_z"):
        assert act_eval[key] == pytest.approx(exp_eval[key], rel=1e-6, abs=1e-6)
    for m_name, exp_m in exp_eval["methods"].items():
        act_m = act_eval["methods"][m_name]
        tol = 2e-3 if m_name == "porousdiff" else 1e-6
        for m_key, exp_val in exp_m.items():
            assert act_m[m_key] == pytest.approx(exp_val, rel=tol, abs=tol), f"Drift in {m_name}.{m_key}"

    exp_clamp = golden_pipe["clamping_tio2"]
    act_clamp = actual_pipe["clamping_tio2"]
    for c_key, exp_val in exp_clamp.items():
        tol = 2e-3 if c_key.startswith("pd_") else 1e-6
        assert act_clamp[c_key] == pytest.approx(exp_val, rel=tol, abs=tol), f"Drift in clamping.{c_key}"


def test_scanspec_roundtrip_and_load_scan_specs(tmp_path: Path) -> None:
    """Verify ScanSpec serialization round-trip and unified manifest / --states loading."""
    from porousdiff.data import ScanSpec, load_scan_specs

    spec = ScanSpec(
        state="DLS_I12__TiO2_0p026mVV",
        material="tio2_anode",
        beamline="DLS_I12",
        load_value=221.0,
        load_unit="kPa",
        voxel_size_um=3.2,
        num_phases=3,
        patch_dir_name="DLS_I12__TiO2_0p026mVV_binary_patches16_parity_v1",
        strain_z=0.14,
    )
    as_dict = spec.to_dict()
    assert ScanSpec.from_mapping(as_dict) == spec
    assert spec["load_value"] == 221.0
    assert spec.get("used_stress_kpa") is True

    cli_specs, max_ph, ref_vox, used_kpa = load_scan_specs(
        states=["Virgin_0p010mVV", "TiO2_0p030mVV=255.0"],
        beamline="DLS_I12",
        use_stress_kpa=True,
        default_voxel_size_um=3.2,
        sort_by_load=True,
    )
    assert len(cli_specs) == 2
    assert max_ph == 3
    assert ref_vox == pytest.approx(3.2)
    assert used_kpa is True
    assert [s.material for s in cli_specs] == ["tio2_anode", "virgin_carbon"]

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "effective_voxel_size_um": 3.2,
                "scans": [
                    {
                        "state": "Virgin_high",
                        "material": "virgin_carbon",
                        "beamline": "DLS_I12",
                        "load_mv_per_v": 0.04,
                        "stress_kpa": 340.0,
                        "num_phases": 2,
                    },
                    {
                        "state": "Virgin_low",
                        "material": "virgin_carbon",
                        "beamline": "DLS_I12",
                        "load_mv_per_v": 0.01,
                        "stress_kpa": 85.0,
                        "num_phases": 2,
                    },
                ],
            }
        )
    )
    m_specs, m_ph, m_vox, m_kpa = load_scan_specs(
        manifest_json=manifest_path,
        use_stress_kpa=True,
        min_scans=2,
        sort_by_load=True,
    )
    assert [s.state for s in m_specs] == ["Virgin_low", "Virgin_high"]
    assert [s.load_value for s in m_specs] == [85.0, 340.0]
    assert m_ph == 2
    assert m_vox == pytest.approx(3.2)
    assert m_kpa is True
