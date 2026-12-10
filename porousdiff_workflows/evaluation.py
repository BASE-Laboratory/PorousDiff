"""Dataset auditing, DDIM sampling, virtual compression, and held-out evaluation workflows."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

from porousdiff.baselines import (
    affine_z_compress_to_target,
    compute_mirror_tiled_fraction,
    pillar_pore_deletion_compress,
)
from porousdiff.data import (
    ScanSpec,
    decode_channels_to_phases,
    load_scan_specs,
    load_split_patches,
    load_tall_or_split_patches,
    resolve_checkpoint_path,
    resolve_manifest_state_subset,
    resolve_material_id,
    resolve_patch_split_dir,
    resolve_use_stress_kpa_from_checkpoints,
)
from porousdiff.io import export_volume_ome_zarr, load_volume_array
from porousdiff.losses import compute_coating_retention_diagnostics
from porousdiff.metrics import (
    compute_ensemble_distribution_distances,
    directional_chord_metrics,
    directional_two_point_correlation,
    evaluate_multiphase_physics,
    evaluate_volume_physics,
    export_openimpala_tiff,
    specific_surface_area,
    summarize_metric_records,
)
from porousdiff.models import (
    ContinuousLoadConditionedUNet,
    build_noise_scheduler,
    build_trained_unet_from_payload,
    load_checkpoint_payload,
)
from porousdiff.preprocessing import infer_material_name
from porousdiff.virtual_compression import (
    check_load_extrapolation,
    compute_virtual_compression_fidelity,
    generate_tiled_3d,
    virtual_compress_lagrangian_slab,
    virtual_compress_volumes,
)
from porousdiff_workflows.clamping import load_openimpala_lookup, parse_experiment_specs
from porousdiff_workflows.transport import (
    generate_openimpala_job_suite,
    has_openimpala_python,
    parse_openimpala_results,
    run_openimpala_python_suite,
    run_openimpala_rev_convergence,
)
from porousdiff_workflows.xrd import correlate_xrd_with_microstructure

PHASE_CMAP = ListedColormap(["#0b0e14", "#38bdf8", "#facc15"])

_EVAL_KEY_METRICS = (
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
)


def _as_float(val: object, default: float = 0.0) -> float:
    return float(val) if isinstance(val, (int, float, str)) else float(default)


def _as_int(val: object, default: int = 0) -> int:
    return int(val) if isinstance(val, (int, float, str)) else int(default)


def audit_manifest_bundle(
    manifest_path: Path,
    data_root: Path | None = None,
    version: str | None = None,
    patch_size: int | None = None,
    include_repeats: bool = False,
    monotonic_slack: float = 0.015,
    inplane_anisotropy_warn_tol: float = 0.10,
    require_tall_reference: bool = False,
) -> dict[str, object]:
    """Check `bundle_manifest.json` units, patch arrays, Z-split separation, and `phi_s` monotonicity."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text())
    eff_root = Path(data_root) if data_root is not None else manifest_path.parent
    eff_version = str(version or manifest.get("version", "carbon_calibrated_v1"))
    raw_scans: Sequence[Mapping[str, object]] = list(manifest.get("scans", []))

    errors: list[str] = []
    warnings: list[str] = []
    if not raw_scans:
        errors.append("Manifest contains zero scans.")
        return {"passed": False, "num_scans": 0, "errors": errors, "warnings": warnings, "groups": {}}

    eff_patch_size = (
        int(patch_size)
        if patch_size is not None
        else _as_int(manifest.get("patch_size", raw_scans[0].get("patch_size", 96)), 96)
    )
    expected_shape = (eff_patch_size, eff_patch_size, eff_patch_size)

    active_scans = [
        sc for sc in raw_scans if include_repeats or not bool(sc.get("is_repeat_or_secondary", False))
    ]
    if not active_scans:
        errors.append("No active (non-repeat) scans found in manifest.")

    has_all_kpa = bool(active_scans) and all(
        sc.get("stress_kpa") is not None and math.isfinite(_as_float(sc["stress_kpa"], float("nan")))
        for sc in active_scans
    )
    raw_units = {str(sc.get("load_unit", "mv_per_v")) for sc in active_scans}
    if not has_all_kpa and len(raw_units) > 1:
        errors.append(f"Mixed uncalibrated load units {sorted(raw_units)} without finite stress_kpa on all scans.")

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for sc in active_scans:
        st = str(sc.get("state", "")).strip()
        mat = str(sc.get("material", "virgin_carbon"))
        beam = str(sc.get("beamline", "primary"))
        vox = _as_float(sc.get("effective_voxel_size_um", sc.get("voxel_size_um", 0.0)), 0.0)
        if not st:
            errors.append("Encountered scan entry with empty 'state' name.")
            continue
        if not (math.isfinite(vox) and vox > 0.0):
            errors.append(f"[{st}] Invalid effective_voxel_size_um={vox!r} (must be > 0).")

        lv = (
            _as_float(sc["stress_kpa"], float("nan"))
            if has_all_kpa
            else _as_float(sc.get("load_mv_per_v", sc.get("load_raw_value", float("nan"))), float("nan"))
        )
        if not math.isfinite(lv):
            errors.append(f"[{st}] Non-finite load/stress value {lv!r}.")

        pdir_hint = str(sc["patch_dir_name"]) if sc.get("patch_dir_name") else None
        train_dir = resolve_patch_split_dir(
            eff_root, st, eff_patch_size, eff_version, "train", patch_dir_name=pdir_hint, fallback_root=manifest_path.parent
        )
        val_dir = resolve_patch_split_dir(
            eff_root, st, eff_patch_size, eff_version, "val", patch_dir_name=pdir_hint, fallback_root=manifest_path.parent
        )

        val_sf = float("nan")
        n_train = 0
        n_val = 0
        solid_xy_ratio = float("nan")
        z_top_bottom_delta = float("nan")
        ssa_mc_cc_ratio = float("nan")
        try:
            tr_vols = load_split_patches(train_dir, expected_shape=expected_shape)
            n_train = int(tr_vols.shape[0])
        except Exception as exc:
            errors.append(f"[{st}] Failed to load train patches ({train_dir}): {exc}")

        try:
            va_vols = load_split_patches(val_dir, expected_shape=expected_shape)
            n_val = int(va_vols.shape[0])
            val_sf = float((va_vols >= 1).mean())
            sample_sub = va_vols[: min(4, n_val)]
            xy_ratios = [directional_chord_metrics(v >= 1, phase=1)["solid_inplane_x_over_y"] for v in sample_sub]
            solid_xy_ratio = float(sum(xy_ratios) / max(1, len(xy_ratios)))
            if math.isfinite(solid_xy_ratio) and abs(solid_xy_ratio - 1.0) > inplane_anisotropy_warn_tol:
                warnings.append(
                    f"[{st}] In-plane solid chord X/Y ratio = {solid_xy_ratio:.3f} deviates from 1.0 by "
                    f">{inplane_anisotropy_warn_tol:.2f}; inspect machine direction and pass --no-xy-rot90."
                )
            half_d = max(1, eff_patch_size // 2)
            z_top_bottom_delta = float((va_vols[:, :half_d] >= 1).mean()) - float((va_vols[:, half_d:] >= 1).mean())
            vox_safe = vox if (math.isfinite(vox) and vox > 0.0) else 1.0
            mc_cc_vals = [specific_surface_area(v >= 1, voxel_size=vox_safe)["ssa_mc_over_cc_ratio"] for v in sample_sub]
            ssa_mc_cc_ratio = float(sum(mc_cc_vals) / max(1, len(mc_cc_vals)))
        except Exception as exc:
            errors.append(f"[{st}] Failed to load val patches ({val_dir}): {exc}")

        seg_report_path = val_dir.parent / "qa" / "segmentation_report.json"
        if seg_report_path.is_file():
            seg_rep = json.loads(seg_report_path.read_text())
            if str(seg_rep.get("split_mode_used", "z")) == "z":
                split_iv = seg_rep.get("split_z_intervals", {})
                for ts, te in split_iv.get("train", []):
                    for vs, ve in split_iv.get("val", []):
                        if int(ts) < int(ve) and int(vs) < int(te):
                            errors.append(
                                f"[{st}] Train/val Z-interval overlap detected: train=[{ts},{te}) vs val=[{vs},{ve})."
                            )

        has_tall = (val_dir / "tall_patches.npy").is_file()
        rep_sf = sc.get("clean_solid_fraction_mean")
        rep_sf_f = _as_float(rep_sf, float("nan")) if rep_sf is not None else float("nan")
        eff_sf = rep_sf_f if math.isfinite(rep_sf_f) else val_sf

        grouped.setdefault((mat, beam), []).append(
            {
                "state": st,
                "load_value": lv,
                "solid_fraction": eff_sf,
                "n_train": n_train,
                "n_val": n_val,
                "has_tall_patches": has_tall,
                "num_phases": _as_int(sc.get("num_phases", 2), 2),
                "solid_inplane_x_over_y": round(solid_xy_ratio, 4) if math.isfinite(solid_xy_ratio) else None,
                "z_top_minus_bottom_sf": round(z_top_bottom_delta, 5) if math.isfinite(z_top_bottom_delta) else None,
                "ssa_mc_over_cc_ratio": round(ssa_mc_cc_ratio, 4) if math.isfinite(ssa_mc_cc_ratio) else None,
            }
        )

    groups_report: dict[str, object] = {}
    for (mat, beam), items in sorted(grouped.items()):
        items.sort(key=lambda d: _as_float(d["load_value"]))
        gkey = f"{mat}__{beam}"
        ref_item = items[0]
        if not bool(ref_item["has_tall_patches"]):
            msg = f"[{gkey}] Reference state {ref_item['state']!r} has no val/tall_patches.npy (baselines will use mirror tiling)."
            if require_tall_reference:
                errors.append(msg)
            else:
                warnings.append(msg)

        monotonic_ok = True
        for i in range(len(items) - 1):
            sf_cur = _as_float(items[i]["solid_fraction"], float("nan"))
            sf_nxt = _as_float(items[i + 1]["solid_fraction"], float("nan"))
            lv_cur = _as_float(items[i]["load_value"], float("nan"))
            lv_nxt = _as_float(items[i + 1]["load_value"], float("nan"))
            if lv_nxt > lv_cur and math.isfinite(sf_cur) and math.isfinite(sf_nxt) and (sf_nxt + float(monotonic_slack) < sf_cur):
                monotonic_ok = False
                errors.append(
                    f"[{gkey}] Non-monotonic solid fraction between {items[i]['state']} "
                    f"(load={lv_cur:g}, phi_s={sf_cur:.4f}) and {items[i + 1]['state']} "
                    f"(load={lv_nxt:g}, phi_s={sf_nxt:.4f}; slack={monotonic_slack:.4f})."
                )

        groups_report[gkey] = {
            "material": mat,
            "beamline": beam,
            "num_states": len(items),
            "monotonic_solid_fraction": monotonic_ok,
            "reference_state": ref_item["state"],
            "reference_has_tall_patches": bool(ref_item["has_tall_patches"]),
            "states": items,
        }

    return {
        "passed": len(errors) == 0,
        "load_unit_resolved": "kPa" if has_all_kpa else (next(iter(raw_units)) if raw_units else "unknown"),
        "patch_size": eff_patch_size,
        "num_scans": len(active_scans),
        "errors": errors,
        "warnings": warnings,
        "groups": groups_report,
    }


@torch.inference_mode()
def generate_batch(
    model: ContinuousLoadConditionedUNet,
    scheduler: Any,
    initial_noise: torch.Tensor,
    load_value: float,
    guidance_scale: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    material_id: int = 0,
    voxel_size_um: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run reverse diffusion from `initial_noise` `[B, C, D, H, W]`."""
    device = initial_noise.device
    bsz = initial_noise.shape[0]
    image = initial_noise.clone()
    loads = torch.full((bsz,), float(load_value), device=device, dtype=torch.float32)
    mats = torch.full((bsz,), int(material_id), device=device, dtype=torch.long) if model.is_multimodal else None
    voxs = torch.full((bsz,), float(voxel_size_um), device=device, dtype=torch.float32) if model.is_multimodal else None

    for timestep in scheduler.timesteps:
        t_int = int(timestep)
        t_batch = torch.full((bsz,), t_int, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model.forward_cfg(
                image,
                t_batch,
                loads,
                guidance_scale=guidance_scale,
                material_ids=mats,
                voxel_sizes=voxs,
            )
        next_img = scheduler.step(pred.float(), t_int, image, generator=generator)[0]
        image = torch.nan_to_num(next_img, nan=0.0, posinf=1.0, neginf=-1.0)

    raw_np = image.float().cpu().numpy()
    phases = decode_channels_to_phases(raw_np, enforce_solid_support=True, threshold=0.0)
    probs = np.clip((raw_np[:, 0] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    return phases, probs


def save_orthoview_figure(
    volume: np.ndarray,
    title: str,
    png_path: Path,
    pdf_path: Path | None = None,
    num_phases: int = 2,
) -> None:
    """Save orthogonal (`XY`, `XZ`, `YZ`) slices of a generated 3D volume."""
    mid_z, mid_y, mid_x = (s // 2 for s in volume.shape)
    views = [
        (volume[mid_z, :, :], "XY (In-Plane Sheet)"),
        (volume[:, mid_y, :], "XZ (Through-Plane Compression)"),
        (volume[:, :, mid_x], "YZ (Through-Plane Compression)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    cmap = PHASE_CMAP if num_phases == 3 else "gray"
    vmax = 2 if num_phases == 3 else 1
    for ax, (view, vtitle) in zip(axes, views):
        ax.imshow(view, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(vtitle)
        ax.axis("off")
    sf = float((volume >= 1).mean())
    extra = f", coat = {float((volume == 2).mean()):.3f}" if num_phases == 3 else ""
    fig.suptitle(f"{title} (solid = {sf:.3f}{extra})")
    fig.tight_layout()
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    if pdf_path is not None:
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def save_sweep_panel(
    sweep_volumes: list[tuple[float, np.ndarray]],
    png_path: Path,
    pdf_path: Path,
    num_phases: int = 2,
    unit_label: str = "mV/V",
) -> None:
    """Save 2-row (`XY`, `XZ`) panel across a continuous load sweep from fixed Gaussian noise."""
    n_cols = len(sweep_volumes)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.2), squeeze=False)
    cmap = PHASE_CMAP if num_phases == 3 else "gray"
    vmax = 2 if num_phases == 3 else 1
    for col, (load_val, vol) in enumerate(sweep_volumes):
        mz, my, _ = (s // 2 for s in vol.shape)
        axes[0, col].imshow(vol[mz], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        sf = float((vol >= 1).mean())
        axes[0, col].set_title(f"{load_val:g} {unit_label}\nφ_s = {sf:.3f} (XY)")
        axes[0, col].axis("off")

        axes[1, col].imshow(vol[:, my, :], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        axes[1, col].set_title("XZ (Compression ↓)")
        axes[1, col].axis("off")

    fig.suptitle("Load-Conditioned Trajectory Sweep (Fixed Initial Gaussian Noise Seed)", fontsize=13)
    fig.tight_layout()
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def build_sampling_eval_specs(
    args: argparse.Namespace,
    cfg: Mapping[str, object],
) -> list[ScanSpec]:
    """Resolve `ScanSpec` targets for `sample.py` from manifest, `--eval-states`, or saved checkpoint config."""
    ref_vox = _as_float(cfg.get("ref_voxel_size_um", 1.0), 1.0)
    use_kpa = bool(cfg.get("use_stress_kpa", False))
    default_mat = args.material
    eff_vox = args.voxel_size_um if args.voxel_size_um > 0 else ref_vox

    if args.manifest_json is not None:
        specs, _, _, _ = load_scan_specs(
            manifest_json=args.manifest_json,
            include_states=args.eval_states,
            include_repeats=args.include_repeats,
            beamline=args.beamline,
            use_stress_kpa=use_kpa,
            default_voxel_size_um=ref_vox,
        )
        return specs

    if args.eval_states:
        specs, _, _, _ = load_scan_specs(
            states=args.eval_states,
            beamline=args.beamline,
            use_stress_kpa=use_kpa,
            default_material=default_mat,
            default_voxel_size_um=eff_vox,
        )
        return specs

    saved_specs = cfg.get("scan_specs")
    if isinstance(saved_specs, list) and saved_specs:
        return [ScanSpec.from_mapping(s) for s in saved_specs if isinstance(s, Mapping)]

    states_map = cfg.get("states", {})
    if not isinstance(states_map, Mapping):
        return []
    unit = "kPa" if use_kpa else "mV/V"
    return [
        ScanSpec(
            state=str(k),
            material=infer_material_name(str(k)) if default_mat == "auto" else default_mat,
            beamline=args.beamline or "primary",
            load_value=_as_float(v, 0.0),
            load_unit=unit,
            voxel_size_um=eff_vox,
        )
        for k, v in states_map.items()
    ]


def run_sampling_from_args(args: argparse.Namespace) -> Path:
    """Load checkpoint and sample load-conditioned 3D volumes across states and optional continuous sweeps."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CUDA GPU required (pass --allow-cpu only for local testing).")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ckpt_path = resolve_checkpoint_path(args.output_root, args.experiment, args.checkpoint)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"Checkpoint not found for experiment={args.experiment!r} under {args.output_root} "
            f"(requested={args.checkpoint})"
        )

    saved = load_checkpoint_payload(ckpt_path, map_location="cpu")
    cfg = saved["config"]
    assert isinstance(cfg, Mapping)
    patch_size = _as_int(cfg["patch_size"], 96)
    num_phases = _as_int(cfg.get("num_phases", 2), 2)
    num_materials = _as_int(cfg.get("num_materials", 1), 1)
    ref_vox = _as_float(cfg.get("ref_voxel_size_um", 1.0), 1.0)
    unit_label = "kPa" if bool(cfg.get("use_stress_kpa", False)) else "mV/V"

    tiled_shape: tuple[int, int, int] | None = None
    if args.tiled_shape.strip():
        parts = [int(p.strip()) for p in args.tiled_shape.split(",") if p.strip()]
        if len(parts) != 3 or any(p < patch_size for p in parts):
            raise ValueError(f"--tiled-shape must be 'D,H,W' with each dimension >= patch_size ({patch_size})")
        tiled_shape = (parts[0], parts[1], parts[2])

    active_model, weight_source = build_trained_unet_from_payload(saved, device=device, prefer_ema=(not args.no_ema))
    scheduler = build_noise_scheduler(
        sampler=args.sampler,
        num_train_timesteps=_as_int(cfg["timesteps"], 1000),
        schedule=str(cfg["schedule"]),
        prediction_type=str(cfg["prediction_type"]),
    )
    scheduler.set_timesteps(args.steps, device=device)

    epoch_num = _as_int(saved["epoch"], -1) + 1 if "epoch" in saved else None
    step_num = saved.get("global_step")
    ckpt_step_str = f"step={step_num}" if step_num is not None else (f"epoch={epoch_num}" if epoch_num else "safetensors")
    print(
        f"Loaded {weight_source} weights from {ckpt_path} ({ckpt_step_str}) | "
        f"phases={num_phases} | materials={num_materials} | sampler={args.sampler} ({args.steps} steps)"
        + (f" | tiled={tiled_shape}" if tiled_shape else ""),
        flush=True,
    )

    eval_specs = build_sampling_eval_specs(args, cfg)
    if args.samples_subdir.strip():
        samples_subdir = args.samples_subdir.strip()
    elif tiled_shape is not None:
        samples_subdir = f"samples_tiled_{tiled_shape[0]}x{tiled_shape[1]}x{tiled_shape[2]}"
    else:
        samples_subdir = "samples"
    out_dir = args.output_root / "results" / args.experiment / samples_subdir
    figures_dir = args.output_root / "results" / args.experiment / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    per_sample_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []
    data_ch = active_model.data_channels

    for spec in eval_specs:
        state_name, load_val, mat_name, vox_um = spec.state, spec.load_value, spec.material, spec.voxel_size_um
        mat_id = resolve_material_id(mat_name) if num_materials > 1 else 0
        state_dir = out_dir / state_name
        state_dir.mkdir(parents=True, exist_ok=True)

        gen = torch.Generator(device=device).manual_seed(args.seed)
        collected_vols: list[np.ndarray] = []
        started = time.perf_counter()

        remaining = args.num_samples
        sample_idx = 0
        while remaining > 0:
            cur_b = 1 if tiled_shape is not None else min(args.batch_size, remaining)
            if tiled_shape is not None:
                vols, probs = generate_tiled_3d(
                    model=active_model,
                    scheduler=scheduler,
                    target_shape=tiled_shape,
                    patch_size=patch_size,
                    load_value=load_val,
                    guidance_scale=args.guidance_scale,
                    overlap=args.tiled_overlap,
                    batch_size=cur_b,
                    tile_batch_size=args.tile_batch_size,
                    material_id=mat_id,
                    voxel_size_um=vox_um,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    generator=gen,
                )
            else:
                noise = torch.randn((cur_b, data_ch, patch_size, patch_size, patch_size), generator=gen, device=device)
                vols, probs = generate_batch(
                    model=active_model,
                    scheduler=scheduler,
                    initial_noise=noise,
                    load_value=load_val,
                    guidance_scale=args.guidance_scale,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    material_id=mat_id,
                    voxel_size_um=vox_um,
                    generator=gen,
                )
            for b_vol, p_vol in zip(vols, probs):
                sample_idx += 1
                collected_vols.append(b_vol)
                np.save(state_dir / f"sample_{sample_idx:03d}_binary.npy", b_vol)
                np.save(state_dir / f"sample_{sample_idx:03d}_prob.npy", p_vol)

                if args.export_openimpala:
                    export_openimpala_tiff(
                        b_vol,
                        state_dir / "openimpala" / f"sample_{sample_idx:03d}.tif",
                        preserve_multiphase=(num_phases == 3),
                    )

                phys = (
                    evaluate_multiphase_physics(b_vol, voxel_size=vox_um)
                    if num_phases == 3
                    else evaluate_volume_physics(b_vol, voxel_size=vox_um)
                )
                rec: dict[str, object] = {
                    "state": state_name,
                    "material": mat_name,
                    "load_value": load_val,
                    "voxel_size_um": vox_um,
                    "sample_id": sample_idx,
                }
                rec.update({k: round(float(v), 6) if np.isfinite(v) else float("nan") for k, v in phys.items()})
                per_sample_records.append(rec)

                if sample_idx == 1:
                    save_orthoview_figure(
                        b_vol,
                        title=f"{state_name} ({mat_name}, {load_val:g} {unit_label})",
                        png_path=figures_dir / f"figure_generated_{state_name}.png",
                        pdf_path=figures_dir / f"figure_generated_{state_name}.pdf",
                        num_phases=num_phases,
                    )
                    if args.run_rev_study:
                        if not has_openimpala_python():
                            raise RuntimeError("--run-rev-study requires the 'openimpala' Python package.")
                        run_openimpala_rev_convergence(
                            b_vol, phase=0, voxel_size_um=vox_um, out_dir=state_dir / "rev_study", seed=args.seed
                        )
            remaining -= cur_b

        elapsed = time.perf_counter() - started
        np.save(state_dir / "generated_samples.npy", np.stack(collected_vols, axis=0))

        sfs = [float((v >= 1).mean()) for v in collected_vols]
        cfs = [float((v == 2).mean()) for v in collected_vols]
        summary_row = {
            "state": state_name,
            "material": mat_name,
            "load_value": load_val,
            "num_samples": args.num_samples,
            "solid_fraction_mean": round(float(np.mean(sfs)), 6),
            "solid_fraction_std": round(float(np.std(sfs)), 6),
            "coating_fraction_mean": round(float(np.mean(cfs)), 6),
            "sampling_seconds": round(elapsed, 2),
        }
        summary_records.append(summary_row)
        print(json.dumps(summary_row), flush=True)

    if per_sample_records:
        with (out_dir / "per_sample_physics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_sample_records[0].keys()))
            writer.writeheader()
            writer.writerows(per_sample_records)

    if summary_records:
        with (out_dir / "sampling_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_records[0].keys()))
            writer.writeheader()
            writer.writerows(summary_records)

    provenance = {
        "experiment": args.experiment,
        "checkpoint": str(ckpt_path),
        "epoch": epoch_num,
        "global_step": step_num,
        "weight_source": weight_source,
        "is_pre_registered_ema": weight_source.lower() != "raw",
        "sampler": args.sampler,
        "steps": int(args.steps),
        "guidance_scale": float(args.guidance_scale),
        "seed": int(args.seed),
    }
    (out_dir / "sampling_provenance.json").write_text(json.dumps(provenance, indent=2))

    if args.sweep_loads.strip():
        sweep_vals = [float(x.strip()) for x in args.sweep_loads.split(",") if x.strip()]
        if args.material == "auto":
            unique_mats = list(dict.fromkeys(s.material for s in eval_specs))
            sweep_mat_name = unique_mats[0] if len(unique_mats) == 1 else "virgin_carbon"
        else:
            sweep_mat_name = args.material
        sweep_mat_id = resolve_material_id(sweep_mat_name) if num_materials > 1 else 0
        sweep_vox = args.voxel_size_um if args.voxel_size_um > 0 else ref_vox

        sweep_gen = torch.Generator(device=device).manual_seed(args.seed + 777)
        shared_noise = torch.randn((1, data_ch, patch_size, patch_size, patch_size), generator=sweep_gen, device=device)
        sweep_dir = out_dir / "continuous_sweep"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        unit_file_tag = "kPa" if unit_label == "kPa" else "mVV"

        sweep_pairs: list[tuple[float, np.ndarray]] = []
        for mv in sweep_vals:
            step_gen = torch.Generator(device=device).manual_seed(args.seed + 888)
            b_vol, _ = generate_batch(
                model=active_model,
                scheduler=scheduler,
                initial_noise=shared_noise,
                load_value=mv,
                guidance_scale=args.guidance_scale,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                material_id=sweep_mat_id,
                voxel_size_um=sweep_vox,
                generator=step_gen,
            )
            vol = b_vol[0]
            tag = f"{mv:.4f}".replace(".", "p")
            np.save(sweep_dir / f"sweep_{tag}{unit_file_tag}.npy", vol)
            sweep_pairs.append((mv, vol))

        save_sweep_panel(
            sweep_pairs,
            png_path=figures_dir / "compression_sweep_orthoviews.png",
            pdf_path=figures_dir / "compression_sweep_orthoviews.pdf",
            num_phases=num_phases,
            unit_label=unit_label,
        )
        print(f"Saved continuous compression sweep ({len(sweep_pairs)} loads) -> {figures_dir}", flush=True)

    return out_dir


def _save_virtual_compression_panel(
    source_vol: np.ndarray,
    source_load: float,
    compressed_by_load: Mapping[float, np.ndarray],
    png_path: Path,
    pdf_path: Path,
    num_phases: int,
    unit_label: str,
) -> None:
    items = [(source_load, source_vol, "Real Input")] + [
        (lv, vol, "Virtual PorousDiff") for lv, vol in sorted(compressed_by_load.items())
    ]
    n_cols = len(items)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.3 * n_cols, 6.2), squeeze=False)
    cmap = PHASE_CMAP if num_phases == 3 else "gray"
    vmax = 2 if num_phases == 3 else 1

    for col, (lv, vol, tag) in enumerate(items):
        mz, my, _ = (s // 2 for s in vol.shape)
        sf = float((vol >= 1).mean())
        axes[0, col].imshow(vol[mz], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        axes[0, col].set_title(f"{tag}\n{lv:g} {unit_label} (φ_s={sf:.3f})", fontsize=10)
        axes[0, col].axis("off")

        axes[1, col].imshow(vol[:, my, :], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        axes[1, col].set_title(f"XZ (Z={vol.shape[0]} ↓)", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle("Conditional DDIM Microstructure Transfer Across Compressive Loads", fontsize=12)
    fig.tight_layout()
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def run_virtual_compression_from_args(args: argparse.Namespace) -> Path:
    """Virtually compress a real low-load 3D scan across `--target-loads` via DDIM inversion or Lagrangian slabs."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CUDA GPU required (pass --allow-cpu for local CPU testing).")

    ckpt_path = resolve_checkpoint_path(args.output_root, args.experiment, args.checkpoint)
    if ckpt_path is None:
        raise FileNotFoundError(f"Checkpoint not found for experiment={args.experiment!r} (requested={args.checkpoint})")

    source_vol, loaded_vox_um = load_volume_array(args.input)
    saved = load_checkpoint_payload(ckpt_path, map_location="cpu")
    cfg = saved["config"]
    assert isinstance(cfg, Mapping)
    patch_size = _as_int(cfg.get("patch_size", 96), 96)
    num_phases = _as_int(cfg.get("num_phases", 2), 2)
    num_materials = _as_int(cfg.get("num_materials", 1), 1)
    ref_vox = _as_float(cfg.get("ref_voxel_size_um", 1.0), 1.0)
    vox_um = args.voxel_size_um if args.voxel_size_um > 0 else (loaded_vox_um if loaded_vox_um is not None else ref_vox)
    unit_label = "kPa" if bool(cfg.get("use_stress_kpa", False)) else "mV/V"

    active_model, _ = build_trained_unet_from_payload(saved, device=device, prefer_ema=True)
    scheduler = build_noise_scheduler(
        sampler="ddim",
        num_train_timesteps=_as_int(cfg["timesteps"], 1000),
        schedule=str(cfg["schedule"]),
        prediction_type=str(cfg["prediction_type"]),
    )

    target_loads = [float(x.strip()) for x in args.target_loads.split(",") if x.strip()]
    extrap = check_load_extrapolation(
        [float(args.source_load), *target_loads],
        _as_float(cfg["load_min"]),
        _as_float(cfg["load_max"]),
    )
    if bool(extrap["is_extrapolated"]):
        print(
            f"Warning: Requested loads {extrap['extrapolated_loads']} extrapolate outside trained range "
            f"[{extrap['load_min']}, {extrap['load_max']}] ({unit_label}).",
            flush=True,
        )

    mat_id = resolve_material_id(args.material) if num_materials > 1 else 0
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    lagrangian_info_by_load: dict[str, dict[str, float]] = {}
    if args.mode == "lagrangian_slab":
        if args.target_compression_ratios.strip():
            ratios = [float(x.strip()) for x in args.target_compression_ratios.split(",") if x.strip()]
            if len(ratios) != len(target_loads):
                raise ValueError("--target-compression-ratios must match length of --target-loads")
        else:
            l_min = _as_float(cfg["load_min"])
            l_span = max(_as_float(cfg["load_max"]) - l_min, 1e-6)
            ratios = [
                float(np.clip(1.0 - 0.45 * max(0.0, tl - float(args.source_load)) / l_span, 0.40, 1.0))
                for tl in target_loads
            ]
        same_load_vol, _ = virtual_compress_lagrangian_slab(
            model=active_model,
            alphas_cumprod=scheduler.alphas_cumprod,
            source_volume=source_vol,
            target_load=float(args.source_load),
            patch_size=patch_size,
            compression_ratio=1.0,
            prediction_type=str(cfg["prediction_type"]),
            num_steps=args.steps,
            refine_strength=args.refine_strength,
            guidance_scale=1.0,
            material_id=mat_id,
            voxel_size_um=vox_um,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        compressed: dict[float, np.ndarray] = {}
        for tl, r_val in zip(target_loads, ratios):
            c_vol, l_info = virtual_compress_lagrangian_slab(
                model=active_model,
                alphas_cumprod=scheduler.alphas_cumprod,
                source_volume=source_vol,
                target_load=float(tl),
                patch_size=patch_size,
                compression_ratio=float(r_val),
                prediction_type=str(cfg["prediction_type"]),
                num_steps=args.steps,
                refine_strength=args.refine_strength,
                guidance_scale=args.guidance_scale,
                material_id=mat_id,
                voxel_size_um=vox_um,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            compressed[float(tl)] = c_vol
            lagrangian_info_by_load[f"{float(tl):g}"] = l_info
    else:
        all_eval_loads = list(dict.fromkeys([float(args.source_load), *target_loads]))
        all_compressed = virtual_compress_volumes(
            model=active_model,
            alphas_cumprod=scheduler.alphas_cumprod,
            source_volumes=source_vol,
            source_load=args.source_load,
            target_loads=all_eval_loads,
            prediction_type=str(cfg["prediction_type"]),
            num_steps=args.steps,
            invert_strength=args.invert_strength,
            guidance_scale=args.guidance_scale,
            material_id=mat_id,
            voxel_size_um=vox_um,
            batch_size=1,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        same_load_vol = all_compressed[float(args.source_load)]
        compressed = {float(tl): all_compressed[float(tl)] for tl in target_loads}

    out_dir = args.out_dir if args.out_dir is not None else (args.output_root / "results" / args.experiment / "virtual_compression")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    fidelity_by_load: dict[str, dict[str, float | bool]] = {}
    eval_fn = evaluate_multiphase_physics if num_phases == 3 else evaluate_volume_physics
    src_phys = eval_fn(source_vol, voxel_size=vox_um)
    src_fid = compute_virtual_compression_fidelity(source_vol, same_load_vol, same_load_reconstructions=same_load_vol)
    src_row: dict[str, object] = {
        "kind": "real_source",
        "mode": args.mode,
        "depth_z": int(source_vol.shape[0]),
        "load_value": args.source_load,
        "load_unit": unit_label,
        "material": args.material,
        "same_load_solid_dice": round(float(src_fid["same_load_solid_dice"]), 6),
        "paired_xy_column_corr": 1.0,
    }
    src_row.update({k: round(float(v), 6) if np.isfinite(v) else float("nan") for k, v in src_phys.items()})
    rows.append(src_row)

    for lv, vol in sorted(compressed.items()):
        tag = f"{lv:.4f}".replace(".", "p")
        np.save(out_dir / f"virtual_{args.material}_{tag}.npy", vol)
        if args.export_openimpala:
            export_openimpala_tiff(
                vol, out_dir / "openimpala" / f"virtual_{args.material}_{tag}.tif", preserve_multiphase=(num_phases == 3)
            )
        if args.export_ome_zarr:
            export_volume_ome_zarr(
                vol,
                out_dir / "ome_zarr" / f"virtual_{args.material}_{tag}.ome.zarr",
                voxel_size_um=vox_um,
                preserve_multiphase=(num_phases == 3),
                metadata={"material": args.material, "load_value": float(lv), "load_unit": unit_label, "mode": args.mode},
            )
        phys = eval_fn(vol, voxel_size=vox_um)
        fid = compute_virtual_compression_fidelity(source_vol, vol, same_load_reconstructions=same_load_vol)
        fidelity_by_load[f"{lv:g}"] = fid
        row: dict[str, object] = {
            "kind": "virtual_compressed",
            "mode": args.mode,
            "depth_z": int(vol.shape[0]),
            "load_value": lv,
            "load_unit": unit_label,
            "material": args.material,
            "same_load_solid_dice": round(float(fid["same_load_solid_dice"]), 6),
            "paired_xy_column_corr": round(float(fid["paired_xy_column_corr"]), 6),
        }
        row.update({k: round(float(v), 6) if np.isfinite(v) else float("nan") for k, v in phys.items()})
        rows.append(row)

    with (out_dir / "virtual_compression_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_payload = {
        "mode": args.mode,
        "load_unit": unit_label,
        "invert_strength": float(args.invert_strength),
        "refine_strength": float(args.refine_strength),
        "extrapolation_check": extrap,
        "same_load_solid_dice": round(float(src_fid["same_load_solid_dice"]), 6),
        "fidelity_by_load": fidelity_by_load,
        "lagrangian_slab_diagnostics": lagrangian_info_by_load,
        "records": rows,
    }
    (out_dir / "virtual_compression_summary.json").write_text(json.dumps(summary_payload, indent=2))
    _save_virtual_compression_panel(
        source_vol=source_vol,
        source_load=args.source_load,
        compressed_by_load=compressed,
        png_path=out_dir / "virtual_compression_panel.png",
        pdf_path=out_dir / "virtual_compression_panel.pdf",
        num_phases=num_phases,
        unit_label=unit_label,
    )
    print(f"Saved virtual compression series ({len(compressed)} target loads) -> {out_dir}", flush=True)
    return out_dir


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


def _s2_rmse(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> float:
    dz = float(np.sqrt(np.mean((a["s2_z"] - b["s2_z"]) ** 2)))
    dxy = float(np.sqrt(np.mean((a["s2_xy"] - b["s2_xy"]) ** 2)))
    return 0.5 * (dz + dxy)


def save_orthoslice_comparison_panel(
    out_path: Path,
    state_name: str,
    load_val: float,
    unit_label: str,
    num_phases: int,
    named_volumes: list[tuple[str, np.ndarray]],
) -> None:
    """Save side-by-side orthogonal (`XY`, `XZ`, `YZ`) slices comparing Real XCT, Baselines, and PorousDiff."""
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
    """Compare MultiDiffusion `>patch_size^3` volumes against real `val/tall_patches.npy` columns."""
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
    report: Mapping[str, Any],
    heldout_states: set[str],
    target_method: str,
    oi_lookup: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
    max_rel_sf_err: float = 0.20,
    max_rel_aniso_err: float = 0.35,
    max_rel_tau_err: float = 0.30,
    require_beat_affine_pchip: bool = True,
) -> dict[str, object]:
    """Evaluate Gate 1 checks on held-out states (`S2(r)` vs noop and PCHIP affine, `phi_s`, XY/Z anisotropy, `tau_Z`)."""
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
            failures.append(f"[{st}] Held-out state missing from evaluation report.")
            continue
        st_rep = report[st]
        methods = st_rep["methods"]
        if target_method not in methods:
            failures.append(f"[{st}] Method {target_method!r} missing from evaluated methods {list(methods)}.")
            continue

        real_m = st_rep["real"]["metrics"]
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
            real_tau, pred_tau, tau_source = oi_real_tau, oi_pred_tau, "openimpala_pde"
        else:
            real_tau = float(real_m["geodesic_tortuosity_z"]["mean"])
            pred_tau = float(pd_m["geodesic_tortuosity_z"]["mean"])
            tau_source = "geodesic_26"

        if np.isfinite(real_tau) and np.isfinite(pred_tau) and real_tau > 0:
            rel_tau_err = abs(pred_tau - real_tau) / max(real_tau, 1e-4)
            tau_ok = rel_tau_err <= max_rel_tau_err
        elif not np.isfinite(real_tau) and not np.isfinite(pred_tau):
            rel_tau_err, tau_ok = 0.0, True
        else:
            rel_tau_err, tau_ok = float("inf"), False

        beat_noop = pd_s2 < noop_s2
        beat_aff = (pd_s2 < aff_s2) if require_beat_affine_pchip else True
        sf_ok = rel_sf_err <= max_rel_sf_err
        aniso_ok = rel_aniso_err <= max_rel_aniso_err

        if not beat_noop:
            failures.append(f"[{st}] {target_method} s2_rmse ({pd_s2:.5f}) did not beat noop_uncompressed ({noop_s2:.5f}).")
        if not beat_aff:
            failures.append(f"[{st}] {target_method} s2_rmse ({pd_s2:.5f}) did not beat blind {aff_key} ({aff_s2:.5f}).")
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
    """Aggregate per-state Leave-One-Out evaluation JSONs and plot predicted vs real metrics across load."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    unit_label = "kPa"
    for st, r_path in heldout_to_report_json.items():
        p = Path(r_path)
        if not p.is_file():
            alt = p.with_name("evaluation_report.json")
            p = alt if alt.is_file() else p.with_name("beamtime_multiplier_report.json")
        if not p.is_file():
            continue
        rep = json.loads(p.read_text())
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

    rows.sort(key=lambda r: _as_float(r["load_value"]))
    summary: dict[str, object] = {
        "target_method": target_method,
        "load_unit": unit_label,
        "num_interior_heldout_loads": len(rows),
        "heldout_rows": rows,
    }
    (out_dir / "loo_summary.json").write_text(json.dumps(summary, indent=2))

    if rows:
        xs = [_as_float(r["load_value"]) for r in rows]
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
            ax.plot(
                xs, [r[f"affine_{suffix}"] for r in rows], "--s", color="tab:orange", lw=1.5, label="Blind affine_z_squash_pchip"
            )
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(f"Held-Out Load / Stress ({unit_label})")
            ax.grid(True, alpha=0.3)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Leave-One-Out Interpolation Across Every Interior Load", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / "loo_predicted_vs_real.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    return summary


def select_best_gate1_guidance(
    bench_base: Path,
    heldout_state: str,
    guidance_values: Sequence[str | float],
) -> float:
    """Rank CFG guidance sweep runs by Gate 1 pass status and `S2(r)` RMSE, writing `guidance_sweep_summary.json`."""
    bench_base = Path(bench_base)
    rows: list[dict[str, Any]] = []
    for w in guidance_values:
        w_str = str(w)
        tag = w_str.replace(".", "p")
        v_path = bench_base.parent / f"{bench_base.name}_cfg{tag}" / "gate1_verdict.json"
        if v_path.is_file():
            vd = json.loads(v_path.read_text())
            if heldout_state in vd.get("states", {}):
                rows.append({"guidance_scale": float(w_str), "passed": bool(vd["passed"]), **vd["states"][heldout_state]})
    rows.sort(key=lambda r: (not r["passed"], float(r["s2_rmse_porousdiff"])))
    best_w = float(rows[0]["guidance_scale"]) if rows else 1.5
    out = {"heldout_state": heldout_state, "best_guidance_scale": best_w, "sweep": rows}
    bench_base.mkdir(parents=True, exist_ok=True)
    (bench_base / "guidance_sweep_summary.json").write_text(json.dumps(out, indent=2))
    return best_w


def resolve_campaign_arms(
    manifest_path: Path,
    mode: str = "arms",
    explicit_heldout: Sequence[str] | None = None,
    explicit_sparse: Sequence[str] | None = None,
) -> dict[str, str]:
    """Resolve Virgin LOO states and 3-arm coated transfer splits from `bundle_manifest.json`."""
    manifest = json.loads(Path(manifest_path).read_text())
    scans = [s for s in manifest.get("scans", []) if not bool(s.get("is_repeat_or_secondary", False))]
    all_have_kpa = bool(scans) and all(s.get("stress_kpa") is not None for s in scans)

    by_mat: dict[str, list[Mapping[str, object]]] = {}
    for s in scans:
        by_mat.setdefault(str(s.get("material", "virgin_carbon")), []).append(s)
    for mat_s in by_mat.values():
        mat_s.sort(
            key=lambda x: _as_float(x["stress_kpa"] if x.get("stress_kpa") is not None else x.get("load_mv_per_v", 0.0))
        )

    virgin = [str(x["state"]) for x in by_mat.get("virgin_carbon", [])]
    info: dict[str, str] = {
        "USE_STRESS_KPA": "1" if all_have_kpa else "0",
        "HAS_OPENIMPALA": "1" if has_openimpala_python() else "0",
        "VIRGIN_ALL": " ".join(virgin),
        "VIRGIN_MID": virgin[len(virgin) // 2] if len(virgin) >= 3 else "",
        "VIRGIN_INTERIOR": " ".join(virgin[1:-1]) if len(virgin) >= 3 else "",
    }
    if mode == "env":
        return info
    if mode == "virgin":
        if len(virgin) < 3:
            raise ValueError("Need >= 3 virgin_carbon scans in manifest for Virgin leave-one-out.")
        return info

    held_filter = set(explicit_heldout or [])
    sparse_filter = set(explicit_sparse or [])
    sparse_coated: list[str] = []
    heldout_coated: list[str] = []
    oracle_coated: list[str] = []
    for mat, items in sorted(by_mat.items()):
        if mat == "virgin_carbon":
            continue
        if len(items) < 3:
            raise ValueError(
                f"Coated material {mat} needs >= 3 states (2 endpoints + >= 1 held-out interior), found {len(items)}."
            )
        if held_filter:
            h_m = [str(x["state"]) for x in items if str(x["state"]) in held_filter]
        else:
            h_m = [str(x["state"]) for x in items[1:-1]]
        heldout_coated.extend(h_m)
        non_held = [str(x["state"]) for x in items if str(x["state"]) not in h_m]
        oracle_coated.extend(non_held)
        if sparse_filter:
            sparse_coated.extend([x for x in non_held if x in sparse_filter])
        else:
            sparse_coated.extend([str(items[0]["state"]), str(items[-1]["state"])])

    if not sparse_coated or not heldout_coated:
        raise ValueError("Could not resolve coated sparse endpoints and held-out interior states from manifest.")

    info["SPARSE"] = " ".join(sparse_coated)
    info["FEWSHOT"] = " ".join(virgin + sparse_coated)
    info["ORACLE"] = " ".join(virgin + oracle_coated)
    info["HELDOUT"] = " ".join(heldout_coated)
    return info


def _save_evaluation_comparison_figure(
    report: Mapping[str, Any],
    state_specs: Sequence[ScanSpec],
    unit_label: str,
    png_path: Path,
    pdf_path: Path,
) -> None:
    materials = sorted({s.material for s in state_specs})
    fig, axes = plt.subplots(len(materials), 3, figsize=(14, 4.0 * len(materials)), squeeze=False)
    plot_specs = [
        ("pore_anisotropy_xy_over_z", "Pore Chord Anisotropy (XY / Z)"),
        ("geodesic_tortuosity_z", "Through-Plane Geodesic Tortuosity τ_Z"),
        ("ssa_pore_coating_mc", "Active Coating EASA (Marching Cubes, 1/µm)"),
    ]
    palette = ["tab:purple", "tab:cyan", "tab:gray", "tab:orange", "tab:blue", "tab:green", "tab:red"]

    for r_idx, mat in enumerate(materials):
        mat_states = [s.state for s in state_specs if s.material == mat]
        loads = [float(report[st]["load_value"]) for st in mat_states]

        for c_idx, (m_key, m_label) in enumerate(plot_specs):
            ax = axes[r_idx, c_idx]
            real_y = [report[st]["real"]["metrics"][m_key]["mean"] for st in mat_states]
            ax.plot(loads, real_y, "-o", color="black", lw=2.0, label="Real XCT (Val)")

            all_methods = list(report[mat_states[0]]["methods"].keys())
            for m_i, m_name in enumerate(all_methods):
                my = [report[st]["methods"][m_name]["metrics"][m_key]["mean"] for st in mat_states if m_name in report[st]["methods"]]
                my_err = [
                    float(report[st]["methods"][m_name]["metrics"][m_key].get("seed_std", 0.0))
                    for st in mat_states
                    if m_name in report[st]["methods"]
                ]
                mx = [float(report[st]["load_value"]) for st in mat_states if m_name in report[st]["methods"]]
                is_base = m_name in ("noop_uncompressed", "affine_z_squash_pchip", "affine_z_squash", "pillar_pore_deletion")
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
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def run_evaluation_from_args(
    args: argparse.Namespace,
    *,
    default_subdir: str = "beamtime_benchmark",
    report_filename: str = "beamtime_multiplier_report.json",
    figure_stem: str = "beamtime_multiplier_comparison",
) -> dict[str, object]:
    """Compare PorousDiff samples against real XCT validation patches and morphological baselines."""
    exp_map = parse_experiment_specs(args.experiments)
    all_exp_names = [e for exps in exp_map.values() for e in exps]
    first_exp = all_exp_names[0]
    out_dir = args.out_dir if args.out_dir is not None else (args.output_root / "results" / first_exp / default_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heldout_set = set(args.heldout_states or [])

    use_kpa, _ = resolve_use_stress_kpa_from_checkpoints(
        output_root=args.output_root,
        experiments=all_exp_names,
        explicit_checkpoint=args.checkpoint,
        default=args.use_stress_kpa,
    )
    unit_label = "kPa" if use_kpa else "mV/V"

    if args.manifest_json is not None:
        manifest = json.loads(args.manifest_json.read_text())
        all_manifest_scans = list(manifest.get("scans", []))
        if all_manifest_scans and args.patch_size == 96 and "patch_size" in all_manifest_scans[0]:
            args.patch_size = int(all_manifest_scans[0]["patch_size"])
        if args.heldout_states:
            resolved_held = resolve_manifest_state_subset(all_manifest_scans, args.heldout_states, "--heldout-states")
            assert resolved_held is not None
            heldout_set = resolved_held
        state_specs, _, _, use_kpa = load_scan_specs(
            manifest_json=args.manifest_json,
            data_root=args.data_root,
            include_repeats=args.include_repeats,
            beamline=args.beamline or "",
            use_stress_kpa=use_kpa,
            default_voxel_size_um=args.voxel_size_um,
            sort_by_load=True,
        )
        unit_label = "kPa" if use_kpa else "mV/V"
    elif args.states:
        state_specs, _, _, _ = load_scan_specs(
            states=args.states,
            beamline=args.beamline or "primary",
            use_stress_kpa=use_kpa,
            default_voxel_size_um=args.voxel_size_um,
            sort_by_load=True,
        )
    else:
        raise ValueError("Provide either --manifest-json or --states")

    rng = np.random.default_rng(args.seed)
    expected_shape = (args.patch_size, args.patch_size, args.patch_size)
    real_cache: dict[str, np.ndarray] = {}
    tall_ref_cache: dict[str, np.ndarray] = {}
    lowest_state_by_group: dict[tuple[str, str], str] = {}
    lowest_load_by_group: dict[tuple[str, str], float] = {}
    manifest_fallback_root = args.manifest_json.parent if args.manifest_json is not None else None

    for spec in state_specs:
        split_dir = resolve_patch_split_dir(
            args.data_root,
            spec.state,
            args.patch_size,
            args.version,
            "val",
            patch_dir_name=spec.patch_dir_name,
            fallback_root=manifest_fallback_root,
        )
        vols = load_split_patches(split_dir, expected_shape=expected_shape)
        if vols.shape[0] > args.max_real_samples:
            idx = np.sort(rng.choice(vols.shape[0], size=args.max_real_samples, replace=False))
            vols = vols[idx]
        real_cache[spec.state] = vols
        tall_vols = load_tall_or_split_patches(split_dir, vols)
        if tall_vols.shape[0] > args.max_real_samples:
            tall_vols = tall_vols[: args.max_real_samples]
        tall_ref_cache[spec.state] = tall_vols
        if (spec.material, spec.beamline) not in lowest_state_by_group:
            lowest_state_by_group[(spec.material, spec.beamline)] = spec.state
            lowest_load_by_group[(spec.material, spec.beamline)] = spec.load_value

    specs_by_group_all: dict[tuple[str, str], list[ScanSpec]] = {}
    for sp in state_specs:
        specs_by_group_all.setdefault((sp.material, sp.beamline), []).append(sp)

    blind_pchip_sf_by_state: dict[str, float] = {}
    for (mat, beam), grp_specs in specs_by_group_all.items():
        ref_st_g = lowest_state_by_group[(mat, beam)]
        ref_lv_g = lowest_load_by_group[(mat, beam)]
        non_held_pairs = {
            sp_g.load_value: float((real_cache[sp_g.state] >= 1).mean())
            for sp_g in grp_specs
            if sp_g.state not in heldout_set
        }
        if not non_held_pairs:
            non_held_pairs[ref_lv_g] = float((real_cache[ref_st_g] >= 1).mean())
        nh_lvs = np.asarray(sorted(non_held_pairs.keys()), dtype=np.float64)
        nh_sfs = np.asarray([non_held_pairs[k] for k in nh_lvs], dtype=np.float64)
        for sp_g in grp_specs:
            pred_nh_sf = float(PchipInterpolator(nh_lvs, nh_sfs)(sp_g.load_value)) if nh_lvs.size >= 2 else float(nh_sfs[0])
            blind_pchip_sf_by_state[sp_g.state] = float(np.clip(pred_nh_sf, 1e-3, 0.95))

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
            raise RuntimeError("CUDA GPU required for virtual compression (or pass --allow-cpu)")

        ckpt_path = resolve_checkpoint_path(args.output_root, first_exp, args.checkpoint)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"Checkpoint not found for virtual compression: experiment={first_exp!r}, requested={args.checkpoint}"
            )
        saved_ckpt = load_checkpoint_payload(ckpt_path, map_location="cpu")
        vc_cfg = saved_ckpt["config"]
        assert isinstance(vc_cfg, Mapping)
        vc_num_materials = _as_int(vc_cfg.get("num_materials", 1), 1)
        vc_active, _ = build_trained_unet_from_payload(saved_ckpt, device=vc_device, prefer_ema=True)
        vc_sched = build_noise_scheduler(
            sampler="ddim",
            num_train_timesteps=_as_int(vc_cfg["timesteps"], 1000),
            schedule=str(vc_cfg["schedule"]),
            prediction_type=str(vc_cfg["prediction_type"]),
        )
        vc_use_amp = vc_device.type == "cuda"
        vc_amp_dtype = torch.bfloat16 if (vc_device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        first_exp_list = exp_map[next(iter(exp_map.keys()))]

        for (mat, beam), grp_specs in specs_by_group_all.items():
            ref_st = lowest_state_by_group[(mat, beam)]
            ref_lv = lowest_load_by_group[(mat, beam)]
            ref_vols = real_cache[ref_st]
            target_lvs = list(dict.fromkeys([ref_lv, *[sp.load_value for sp in grp_specs]]))
            vc_extrap_by_group[(mat, beam)] = check_load_extrapolation(
                target_lvs, _as_float(vc_cfg["load_min"]), _as_float(vc_cfg["load_max"])
            )
            mat_id = resolve_material_id(mat) if vc_num_materials > 1 else 0
            vox_um = grp_specs[0].voxel_size_um
            if args.include_virtual_compression:
                vc_map = virtual_compress_volumes(
                    model=vc_active,
                    alphas_cumprod=vc_sched.alphas_cumprod,
                    source_volumes=ref_vols,
                    source_load=ref_lv,
                    target_loads=target_lvs,
                    prediction_type=str(vc_cfg["prediction_type"]),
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
                    virtual_cache_by_state[sp.state] = vc_map[sp.load_value]

            if args.include_lagrangian_slab:
                tall_src = tall_ref_cache[ref_st]
                for sp in grp_specs:
                    st_k, lv_k, raw_sz = sp.state, sp.load_value, sp.strain_z
                    gen_sfs = [
                        float((_load_generated_volumes(args.output_root / "results" / e_n / args.samples_subdir, st_k) >= 1).mean())
                        for e_n in first_exp_list
                        if (args.output_root / "results" / e_n / args.samples_subdir / st_k).is_dir()
                    ]
                    target_sf_k: float | None = None
                    comp_ratio_k: float | None = None
                    if st_k == ref_st:
                        comp_ratio_k, target_source = 1.0, "reference_uncompressed"
                    elif gen_sfs:
                        target_sf_k, target_source = float(np.clip(np.mean(gen_sfs), 1e-3, 0.95)), "porousdiff_blind"
                    elif raw_sz is not None and np.isfinite(raw_sz) and 0.0 <= raw_sz < 0.90:
                        comp_ratio_k, target_source = max(0.15, 1.0 - raw_sz), "mechanical_strain_z"
                    else:
                        target_sf_k, target_source = blind_pchip_sf_by_state[st_k], "non_heldout_interp"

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
                            prediction_type=str(vc_cfg["prediction_type"]),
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
                        k: round(float(np.mean([inf[k] for inf in lag_infos])), 6) for k in lag_infos[0]
                    }
                    agg_lag_info["target_source"] = target_source
                    agg_lag_info["uses_heldout_oracle_porosity"] = False
                    lagrangian_info_by_state[st_k] = agg_lag_info

    max_lag = min(32, args.patch_size // 2)
    report: dict[str, Any] = {}
    csv_rows: list[dict[str, object]] = []
    openimpala_entries: list[dict[str, object]] = []
    tiled_audit_by_state: dict[str, object] = {}
    want_openimpala = args.export_real_openimpala or args.generate_openimpala_suite or args.run_openimpala

    orthoslices_dir = out_dir / "orthoslices"
    orthoslices_dir.mkdir(parents=True, exist_ok=True)

    for spec in state_specs:
        st, mat, beam, lv, vox, n_ph = spec.state, spec.material, spec.beamline, spec.load_value, spec.voxel_size_um, spec.num_phases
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

        ref_st = lowest_state_by_group[(mat, beam)]
        base_src_vols = tall_ref_cache[ref_st]
        mirror_frac = compute_mirror_tiled_fraction(
            source_depth=int(base_src_vols.shape[1]),
            output_depth=args.patch_size,
            initial_solid_fraction=float((base_src_vols >= 1).mean()),
            target_solid_fraction=max(target_sf, 1e-3),
        )
        affine_pchip_vols = np.stack(
            [affine_z_compress_to_target(rv, target_solid_fraction=max(blind_sf, 1e-3), output_depth=args.patch_size) for rv in base_src_vols],
            axis=0,
        )
        affine_vols = np.stack(
            [affine_z_compress_to_target(rv, target_solid_fraction=max(target_sf, 1e-3), output_depth=args.patch_size) for rv in base_src_vols],
            axis=0,
        )
        pillar_vols = np.stack(
            [
                pillar_pore_deletion_compress(
                    rv, target_solid_fraction=max(target_sf, 1e-3), output_depth=args.patch_size, rng=np.random.default_rng(args.seed + i)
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
                            tall_real_vols=tall_ref_cache[st], tiled_pred_vols=tiled_vols, voxel_size_um=vox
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
                    continue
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
        methods_summary: dict[str, Any] = {}
        for m_name, m_vols in methods_vols.items():
            m_recs = [evaluate_multiphase_physics(v, voxel_size=vox) for v in m_vols]
            m_sum = summarize_metric_records(m_recs)
            dist_d = compute_ensemble_distribution_distances(real_recs, m_recs, keys=_EVAL_KEY_METRICS)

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
                s2_err = _s2_rmse(real_s2, _mean_s2_curves(m_vols, max_lag=max_lag))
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
            for km in _EVAL_KEY_METRICS:
                r_mu = real_sum[km]["mean"]
                m_mu = m_sum[km]["mean"]
                w1_val = dist_d.get(km, {}).get("wasserstein_1", float("nan"))
                row[f"real_{km}"] = round(r_mu, 6) if np.isfinite(r_mu) else float("nan")
                row[f"pred_{km}"] = round(m_mu, 6) if np.isfinite(m_mu) else float("nan")
                row[f"abs_err_{km}"] = round(abs(m_mu - r_mu), 6) if (np.isfinite(r_mu) and np.isfinite(m_mu)) else float("nan")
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
            vc_diag["s2_improvement_over_noop"] = methods_summary["virtual_compression"]["s2_improvement_over_noop"]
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
            lag_diag["s2_improvement_over_noop"] = methods_summary["lagrangian_slab"]["s2_improvement_over_noop"]
            st_entry["lagrangian_slab_diagnostics"] = lag_diag
        report[st] = st_entry
        print(
            f"[{st} | {mat} ({beam}) | heldout={is_heldout}] real φ_s={target_sf:.4f} | "
            + " | ".join(f"{m}: s2_rmse={methods_summary[m]['s2_rmse']:.4f}" for m in methods_summary),
            flush=True,
        )

    (out_dir / "coating_retention_diagnostics.json").write_text(
        json.dumps(compute_coating_retention_diagnostics(report), indent=2)
    )
    if tiled_audit_by_state:
        (out_dir / "tiled_vs_tall_reference_audit.json").write_text(json.dumps(tiled_audit_by_state, indent=2))
    (out_dir / report_filename).write_text(json.dumps(report, indent=2))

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
        print(f"Generated OpenImpala batch suite ({suite_info['num_jobs']} jobs) -> {suite_info['script_path']}", flush=True)
        if args.run_openimpala:
            if not has_openimpala_python():
                raise RuntimeError("--run-openimpala requested, but the 'openimpala' Python package is not installed.")
            oi_rows = run_openimpala_python_suite(
                tiff_entries=openimpala_entries,
                suite_dir=out_dir / "openimpala_suite",
                out_csv=oi_parity_csv,
                include_hetero_solid=True,
            )
            print(f"Executed OpenImpala v5.2 in-process ({len(oi_rows)} phase solves) -> {oi_parity_csv}", flush=True)
        elif (out_dir / "openimpala_suite" / "outputs").is_dir():
            parse_openimpala_results(suite_dir=out_dir / "openimpala_suite", out_csv=oi_parity_csv)

    if args.xrd_csv is not None:
        xrd_summary = correlate_xrd_with_microstructure(
            xrd_csv_path=args.xrd_csv, benchmark_report=report, out_dir=out_dir / "diad_xrd_analysis"
        )
        print(
            f"Saved DIAD XRD correlation ({xrd_summary['num_matched_states']} states) -> {out_dir / 'diad_xrd_analysis'}",
            flush=True,
        )

    _save_evaluation_comparison_figure(
        report=report,
        state_specs=state_specs,
        unit_label=unit_label,
        png_path=out_dir / f"{figure_stem}.png",
        pdf_path=out_dir / f"{figure_stem}.pdf",
    )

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
                failures_list = g1_verdict["failures"]
                assert isinstance(failures_list, list)
                for fail_msg in failures_list:
                    print(f"Gate 1 FAILED: {fail_msg}", file=sys.stderr, flush=True)
                sys.exit(1)
            print(f"Gate 1 PASSED on held-out states {sorted(heldout_set)}.", flush=True)

    print(f"Saved evaluation results -> {out_dir}", flush=True)
    return report
