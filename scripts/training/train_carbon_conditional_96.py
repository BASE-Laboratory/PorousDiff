"""Train PorousDiff continuous load/stress-conditioned 3D diffusion models (single or multi-electrode).

Supports:
  - Single-material binary training (`--states ...`) for backward-compatible Virgin Felt runs,
  - Unified multi-electrode 3-phase training (`--manifest-json bundle_manifest.json`) across
    `virgin_carbon`, `tio2_anode`, and `cuhcf_cathode` with balanced material/state sampling,
  - Few-Shot "Beamtime Multiplier" filtering (`--include-states` / `--exclude-states`) holding
    out intermediate coated-electrode loads while leveraging dense Virgin Felt scaffold physics,
  - Zero-Terminal-SNR `v_prediction`, EMA, GH200 `bf16` AMP, and full RNG `--resume`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from porousdiff.data import (
    MATERIAL_TO_ID,
    LoadConditionedPatchDataset,
    MultiElectrodePatchDataset,
    capture_rng_states,
    decode_channels_to_phases,
    default_project_root,
    resolve_manifest_state_subset,
    resolve_scan_load_value,
    restore_rng_states,
)
from porousdiff.losses import PhysicsInformedDiffusionLoss, reconstruct_x0
from porousdiff.metrics import directional_two_point_correlation
from porousdiff.models import (
    ContinuousLoadConditionedUNet,
    EMAModel,
    build_noise_scheduler,
    save_ema_safetensors,
)
from porousdiff.preprocessing import parse_load_value

DEFAULT_CARBON_STATES = {
    "Op008mVV": 0.008,
    "Op018mVV": 0.018,
    "Op033mVV": 0.033,
}


def parse_states_arg(
    entries: list[str] | None, states_json: Path | None
) -> dict[str, float]:
    if states_json is not None:
        with states_json.open("r") as f:
            raw = json.load(f)
        return {str(k): float(v) for k, v in raw.items()}
    if not entries:
        return dict(DEFAULT_CARBON_STATES)

    mapping: dict[str, float] = {}
    for item in entries:
        if "=" in item:
            name, val_s = item.split("=", 1)
            mapping[name.strip()] = float(val_s.strip())
        else:
            name = item.strip()
            mapping[name] = parse_load_value(name)
    return mapping


def load_manifest_specs(
    manifest_path: Path,
    data_root: Path,
    include_states: set[str] | None = None,
    exclude_states: set[str] | None = None,
    include_repeats: bool = False,
    use_stress_kpa: bool = False,
) -> tuple[list[dict[str, object]], int, float]:
    with manifest_path.open("r") as f:
        manifest = json.load(f)

    all_scans = list(manifest.get("scans", []))
    inc_resolved = resolve_manifest_state_subset(
        all_scans, sorted(include_states) if include_states is not None else None, "--include-states"
    )
    exc_resolved = resolve_manifest_state_subset(
        all_scans, sorted(exclude_states) if exclude_states is not None else None, "--exclude-states"
    )

    specs: list[dict[str, object]] = []
    max_phases = 2
    vox_list: list[float] = []

    filtered_scans: list[dict[str, object]] = []
    for scan in all_scans:
        st = str(scan["state"])
        if not include_repeats and bool(scan.get("is_repeat_or_secondary", False)):
            if inc_resolved is None or st not in inc_resolved:
                continue
        if inc_resolved is not None and st not in inc_resolved:
            continue
        if exc_resolved is not None and st in exc_resolved:
            continue
        filtered_scans.append(scan)

    if len(filtered_scans) < 2:
        raise ValueError(f"Manifest filtering yielded < 2 training states ({len(filtered_scans)} found)")

    eff_use_kpa = bool(use_stress_kpa)
    units_seen = {str(sc.get("load_unit", "mv_per_v")).lower() for sc in filtered_scans}
    beams_seen = {str(sc.get("beamline", "primary")) for sc in filtered_scans}
    all_have_kpa = all(sc.get("stress_kpa") is not None for sc in filtered_scans)

    if eff_use_kpa and not all_have_kpa:
        missing = [str(sc["state"]) for sc in filtered_scans if sc.get("stress_kpa") is None]
        raise ValueError(
            f"--use-stress-kpa requested, but manifest scans lack calibrated stress_kpa: {missing}. "
            "Supply --kpa-per-mvv / --punch-diameter-mm or stress_kpa in --loads-csv."
        )

    if not eff_use_kpa and (len(units_seen) > 1 or len(beams_seen) > 1):
        if all_have_kpa:
            print(
                f"Notice: Multi-unit ({sorted(units_seen)}) or multi-beamline ({sorted(beams_seen)}) "
                "manifest detected; automatically conditioning on calibrated stress_kpa.",
                flush=True,
            )
            eff_use_kpa = True
        else:
            missing = [str(sc["state"]) for sc in filtered_scans if sc.get("stress_kpa") is None]
            raise ValueError(
                f"Cannot mix uncalibrated load units {sorted(units_seen)} or beamlines {sorted(beams_seen)} "
                f"without stress_kpa (missing on {missing}). Calibrate stress_kpa via --kpa-per-mvv, "
                "--punch-diameter-mm, or --loads-csv before multi-rig training."
            )

    for scan in filtered_scans:
        st = str(scan["state"])
        load_val = resolve_scan_load_value(scan, eff_use_kpa)

        eff_vox = float(scan.get("effective_voxel_size_um", manifest.get("effective_voxel_size_um", 1.0)))  # type: ignore[arg-type]
        n_ph = int(scan.get("num_phases", 2))  # type: ignore[arg-type]
        max_phases = max(max_phases, n_ph)
        vox_list.append(eff_vox)

        patch_dir_name = scan.get("patch_dir_name")
        patch_dir = (data_root / str(patch_dir_name)) if patch_dir_name else None

        specs.append(
            {
                "state": st,
                "material": str(scan.get("material", "virgin_carbon")),
                "load_value": load_val,
                "used_stress_kpa": eff_use_kpa,
                "voxel_size_um": eff_vox,
                "num_phases": n_ph,
                "patch_dir": str(patch_dir) if (patch_dir and patch_dir.is_dir()) else None,
            }
        )

    ref_vox = float(np.median(vox_list)) if vox_list else 1.0
    return specs, max_phases, ref_vox


def validate_resume_config(saved_cfg: dict[str, object], current_cfg: dict[str, object]) -> None:
    """Prevent held-out state leakage or load-unit drift when auto-resuming a checkpoint."""
    mismatches: list[str] = []
    for key in ("use_stress_kpa", "num_phases", "num_materials", "conditioning_mode"):
        if key in saved_cfg and saved_cfg.get(key) != current_cfg.get(key):
            mismatches.append(f"{key}: saved={saved_cfg.get(key)!r} vs current={current_cfg.get(key)!r}")

    for list_key in ("heldout_states", "include_states"):
        if list_key in saved_cfg and saved_cfg.get(list_key) != current_cfg.get(list_key):
            mismatches.append(
                f"{list_key}: saved={saved_cfg.get(list_key)!r} vs current={current_cfg.get(list_key)!r}"
            )

    def _norm_states(d: object) -> dict[str, float]:
        if not isinstance(d, dict):
            return {}
        return {str(k): round(float(v), 6) for k, v in sorted(d.items())}

    if _norm_states(saved_cfg.get("states")) != _norm_states(current_cfg.get("states")):
        mismatches.append(
            f"states: saved={_norm_states(saved_cfg.get('states'))} vs current={_norm_states(current_cfg.get('states'))}"
        )

    def _norm_specs(items: object) -> list[tuple[str, float, str]]:
        if not isinstance(items, list):
            return []
        return sorted(
            (str(s["state"]), round(float(s["load_value"]), 6), str(s.get("material", "virgin_carbon")))
            for s in items
            if isinstance(s, dict)
        )

    if _norm_specs(saved_cfg.get("scan_specs")) != _norm_specs(current_cfg.get("scan_specs")):
        mismatches.append("scan_specs (training states, loads, or materials) differ from checkpoint")

    if mismatches:
        raise ValueError(
            "Refusing --resume because checkpoint configuration does not match current invocation "
            "(risk of held-out data leakage or unit drift): " + "; ".join(mismatches)
            + ". Use a new --experiment name or pass --allow-config-mismatch to override."
        )


def atomic_torch_save(payload: dict[str, object], target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)


def compute_lr_multiplier(
    step: int,
    total_steps: int,
    schedule_kind: str,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Compute warmup + cosine (or constant) learning-rate multiplier at 0-based `step`."""
    if schedule_kind == "constant" or total_steps <= 1:
        return 1.0
    eff_warmup = max(0, min(int(warmup_steps), total_steps // 5))
    if eff_warmup > 0 and step < eff_warmup:
        return float(step + 1) / float(eff_warmup)
    if total_steps <= eff_warmup + 1:
        return 1.0
    progress = min(1.0, max(0.0, float(step - eff_warmup) / float(total_steps - eff_warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate_sample_validation_score(
    ema_model: ContinuousLoadConditionedUNet,
    val_loader: DataLoader,
    num_train_timesteps: int,
    schedule: str,
    prediction_type: str,
    ddim_steps: int,
    max_samples: int,
    guidance_scale: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    seed: int,
) -> dict[str, float]:
    """Generate a few DDIM samples on validation loads to score solid fraction & S2(r) directly."""
    device = next(ema_model.parameters()).device
    ddim = build_noise_scheduler(
        sampler="ddim",
        num_train_timesteps=num_train_timesteps,
        schedule=schedule,
        prediction_type=prediction_type,
    )
    ddim.set_timesteps(max(4, int(ddim_steps)), device=device)

    first_batch = next(iter(val_loader))
    if len(first_batch) == 4:
        imgs, lds, mats, voxs = first_batch
        mats = mats[:max_samples].to(device)
        voxs = voxs[:max_samples].to(device)
    else:
        imgs, lds = first_batch
        mats, voxs = None, None
    imgs = imgs[:max_samples].to(device)
    lds = lds[:max_samples].to(device)
    n = int(imgs.shape[0])

    gen = torch.Generator(device=device).manual_seed(int(seed))
    cur = torch.randn(imgs.shape, generator=gen, device=device, dtype=torch.float32)
    for ts in ddim.timesteps:
        t_int = int(ts)
        t_batch = torch.full((n,), t_int, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = ema_model.forward_cfg(
                cur,
                t_batch,
                lds,
                guidance_scale=guidance_scale,
                material_ids=mats,
                voxel_sizes=voxs,
            )
        step_out = ddim.step(pred.float(), t_int, cur, generator=gen)[0]
        cur = torch.nan_to_num(step_out, nan=0.0, posinf=1.0, neginf=-1.0)

    pred_phases = decode_channels_to_phases(cur.float().cpu().numpy(), enforce_solid_support=True)
    real_phases = decode_channels_to_phases(imgs.float().cpu().numpy(), enforce_solid_support=True)

    sf_errs: list[float] = []
    s2_errs: list[float] = []
    max_lag = max(2, min(16, pred_phases.shape[1] // 2))
    for p_v, r_v in zip(pred_phases, real_phases):
        sf_errs.append(abs(float((p_v >= 1).mean()) - float((r_v >= 1).mean())))
        c_p = directional_two_point_correlation(p_v >= 1, max_lag=max_lag)
        c_r = directional_two_point_correlation(r_v >= 1, max_lag=max_lag)
        dz = float(np.sqrt(np.mean((c_p["s2_z"] - c_r["s2_z"]) ** 2)))
        dxy = float(
            np.sqrt(
                np.mean((0.5 * (c_p["s2_x"] + c_p["s2_y"]) - 0.5 * (c_r["s2_x"] + c_r["s2_y"])) ** 2)
            )
        )
        s2_errs.append(0.5 * (dz + dxy))

    sf_mae = float(np.mean(sf_errs))
    s2_rmse = float(np.mean(s2_errs))
    return {
        "sample_sf_mae": round(sf_mae, 6),
        "sample_s2_rmse": round(s2_rmse, 6),
        "sample_composite_score": round(sf_mae + s2_rmse, 6),
    }


def main() -> None:
    proj_root = default_project_root()
    parser = argparse.ArgumentParser(
        description="Train continuous load/stress-conditioned 3D diffusion model (PorousDiff)"
    )
    parser.add_argument("--experiment", default="carbon_conditional_96_v2")
    parser.add_argument("--data-root", type=Path, default=proj_root / "data" / "carbon_virgin")
    parser.add_argument("--output-root", type=Path, default=proj_root)
    parser.add_argument("--version", default="carbon_calibrated_v1")
    parser.add_argument(
        "--states",
        nargs="+",
        default=None,
        help="Dataset=load pairs (e.g. Op008mVV=0.008 Op018mVV=0.018 Op033mVV=0.033) or folder names",
    )
    parser.add_argument("--states-json", type=Path, default=None)
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=None,
        help="Multi-electrode bundle_manifest.json activating material + 3-phase + voxel-size conditioning",
    )
    parser.add_argument("--include-states", nargs="*", default=None, help="Explicit subset of manifest states to train on")
    parser.add_argument("--exclude-states", nargs="*", default=None, help="Held-out manifest states to exclude from training")
    parser.add_argument("--include-repeats", action="store_true", help="Include replicate/secondary scans from manifest")
    parser.add_argument("--use-stress-kpa", action="store_true", help="Condition on calibrated stress_kpa from manifest")
    parser.add_argument("--num-phases", type=int, default=0, choices=[0, 2, 3], help="0=infer from manifest (or 2 for legacy --states)")
    parser.add_argument("--balanced-sampling", action="store_true", help="Equalize gradient weight across materials and states")

    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--channels", default="32,64,128")
    parser.add_argument("--attention-levels", default="0,0,1")
    parser.add_argument("--num-res-blocks", type=int, default=2)
    parser.add_argument("--norm-groups", type=int, default=16)

    parser.add_argument("--schedule", default="zero_snr_scaled_linear")
    parser.add_argument("--prediction-type", default="v_prediction", choices=["v_prediction", "epsilon"])
    parser.add_argument(
        "--conditioning-mode",
        default="multiscale_fourier",
        choices=["multiscale_fourier", "smooth_mlp", "legacy_crossattn"],
    )
    parser.add_argument(
        "--fourier-max-period",
        type=float,
        default=1.5,
        help="Maximum sinusoidal half-period multiple in [-1, 1] (default 1.5 avoids both sparse-load hash memorization and pi endpoint aliasing; legacy=16.0)",
    )
    parser.add_argument(
        "--use-z-coord-channel",
        action="store_true",
        help="Concatenate normalized Z-elevation ramp [-1, 1] to capture continuous plunger-to-base compaction gradients",
    )
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--cfg-drop-prob", type=float, default=0.10)
    parser.add_argument(
        "--cfg-mode",
        default="auto",
        choices=["auto", "load_only", "all"],
        help="CFG dropout masking: 'load_only' keeps material_id & voxel_size anchored during unconditional passes (auto='load_only' for multi-modal)",
    )
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument(
        "--physics-loss",
        action="store_true",
        help="Enable physics-informed x0_hat training loss (Min-SNR-gamma + 3D interfacial gradient + solid support + catalyst loading conservation)",
    )
    parser.add_argument("--snr-gamma", type=float, default=5.0)
    parser.add_argument("--interface-weight", type=float, default=0.05)
    parser.add_argument("--support-weight", type=float, default=0.05)
    parser.add_argument("--loading-weight", type=float, default=0.05)

    parser.add_argument("--epochs", type=int, default=100, help="Epoch cap when --max-train-steps is 0")
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=0,
        help="Total optimizer-step budget across the full training run (overrides epoch count so campaign cost is scan-count invariant)",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=["auto", "cosine", "constant"],
        default="auto",
        help="Learning rate schedule ('auto' uses warmup + cosine decay when --max-train-steps > 0 or --epochs > 1)",
    )
    parser.add_argument("--warmup-steps", type=int, default=200, help="Linear LR warmup optimizer steps")
    parser.add_argument("--min-lr-ratio", type=float, default=0.05, help="Final cosine LR floor as fraction of --lr")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--allow-z-flip",
        action="store_true",
        help="Enable Z-axis reflection augmentation (disabled by default to preserve plunger-to-base compaction gradients)",
    )
    parser.add_argument(
        "--no-z-flip",
        action="store_true",
        help="Disable Z-axis reflection augmentation (default behaviour; retained for backward CLI compatibility)",
    )
    parser.add_argument(
        "--no-xy-rot90",
        action="store_true",
        help="Restrict XY symmetries to 180-deg rotations and X/Y flips when felt has machine-direction anisotropy",
    )
    parser.add_argument(
        "--ordinal-material-channel",
        action="store_true",
        help="Legacy flag to concatenate an ordinal chemistry scalar spatial channel alongside learned embedding",
    )
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--allow-cpu", action="store_true")

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--sample-val-every-steps",
        type=int,
        default=0,
        help=">0 runs periodic DDIM sample validation every N optimizer steps and saves best_sample.pth",
    )
    parser.add_argument("--sample-val-count", type=int, default=4)
    parser.add_argument("--sample-val-ddim-steps", type=int, default=20)
    parser.add_argument("--sample-val-guidance", type=float, default=1.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-config-mismatch",
        action="store_true",
        help="Override --resume safety check if training states/units intentionally changed",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Cap micro-batches per epoch for smoke tests")
    parser.add_argument("--max-val-steps", type=int, default=0)
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.experiment):
        parser.error("Invalid --experiment name")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        parser.error("--epochs, --batch-size, and --grad-accum must be >= 1")
    if args.max_train_steps < 0:
        parser.error("--max-train-steps must be >= 0")
    if not 0.0 <= args.cfg_drop_prob < 1.0:
        parser.error("--cfg-drop-prob must be in [0, 1)")

    eff_allow_z_flip = bool(args.allow_z_flip and not args.no_z_flip)
    eff_allow_xy_rot90 = not bool(args.no_xy_rot90)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CUDA GPU required (pass --allow-cpu only for local smoke tests).")

    use_amp = False
    amp_dtype = torch.float32
    if device.type == "cuda" and args.amp != "off":
        if args.amp == "bf16" or (args.amp == "auto" and torch.cuda.is_bf16_supported()):
            use_amp = True
            amp_dtype = torch.bfloat16
        else:
            use_amp = True
            amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    attention_levels = tuple(bool(int(a.strip())) for a in args.attention_levels.split(","))
    if len(channels) != len(attention_levels):
        raise ValueError("--channels and --attention-levels must have matching length")

    result_dir = args.output_root / "results" / args.experiment
    checkpoint_dir = args.output_root / "checkpoints" / args.experiment
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | "
        f"AMP: {amp_dtype if use_amp else 'fp32'}",
        flush=True,
    )

    pin = device.type == "cuda"
    workers = args.num_workers if device.type == "cuda" else 0
    is_multielectrode = args.manifest_json is not None

    if is_multielectrode:
        inc_set = set(args.include_states) if args.include_states else None
        exc_set = set(args.exclude_states) if args.exclude_states else None
        scan_specs, inferred_phases, ref_vox = load_manifest_specs(
            manifest_path=args.manifest_json,
            data_root=args.data_root,
            include_states=inc_set,
            exclude_states=exc_set,
            include_repeats=args.include_repeats,
            use_stress_kpa=args.use_stress_kpa,
        )
        if scan_specs and bool(scan_specs[0].get("used_stress_kpa", False)):
            args.use_stress_kpa = True
        num_phases = args.num_phases if args.num_phases in (2, 3) else inferred_phases
        num_materials = len(MATERIAL_TO_ID)
        states = {str(s["state"]): float(s["load_value"]) for s in scan_specs}  # type: ignore[arg-type]
        load_min = min(states.values())
        load_max = max(states.values())
        if load_max <= load_min:
            load_max = load_min + 1.0

        train_data_mm = MultiElectrodePatchDataset(
            data_root=args.data_root,
            scan_specs=scan_specs,
            split="train",
            patch_size=args.patch_size,
            version=args.version,
            num_phases=num_phases,
            augment=not args.no_augment,
            allow_z_flip=eff_allow_z_flip,
            allow_xy_rot90=eff_allow_xy_rot90,
        )
        val_data_mm = MultiElectrodePatchDataset(
            data_root=args.data_root,
            scan_specs=scan_specs,
            split="val",
            patch_size=args.patch_size,
            version=args.version,
            num_phases=num_phases,
            augment=False,
        )
        print(
            f"Multi-electrode train: {len(train_data_mm)} patches | materials={train_data_mm.material_counts}",
            flush=True,
        )
        print(f"Multi-electrode val:   {len(val_data_mm)} patches", flush=True)

        if args.balanced_sampling:
            weights = train_data_mm.build_balanced_weights()
            sampler = WeightedRandomSampler(weights, num_samples=len(train_data_mm), replacement=True)
            train_loader: DataLoader = DataLoader(
                train_data_mm,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=workers,
                pin_memory=pin,
            )
        else:
            train_loader = DataLoader(
                train_data_mm,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=workers,
                pin_memory=pin,
            )
        val_loader: DataLoader = DataLoader(
            val_data_mm,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin,
        )
    else:
        states = parse_states_arg(args.states, args.states_json)
        if len(states) < 2:
            raise ValueError("Conditional training requires at least 2 distinct load states")
        load_min = min(states.values())
        load_max = max(states.values())
        num_phases = args.num_phases if args.num_phases in (2, 3) else 2
        num_materials = 1
        ref_vox = 1.0
        scan_specs = []

        train_data = LoadConditionedPatchDataset(
            data_root=args.data_root,
            states=states,
            split="train",
            patch_size=args.patch_size,
            version=args.version,
            augment=not args.no_augment,
            num_phases=num_phases,
            allow_z_flip=eff_allow_z_flip,
            allow_xy_rot90=eff_allow_xy_rot90,
        )
        val_data = LoadConditionedPatchDataset(
            data_root=args.data_root,
            states=states,
            split="val",
            patch_size=args.patch_size,
            version=args.version,
            augment=False,
            num_phases=num_phases,
        )
        print(f"Train patches: {len(train_data)} ({train_data.state_counts})", flush=True)
        print(f"Val patches:   {len(val_data)} ({val_data.state_counts})", flush=True)

        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=pin,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin,
        )

    latest_path = checkpoint_dir / "latest.pth"
    best_path = checkpoint_dir / "best_val.pth"
    best_sample_path = checkpoint_dir / "best_sample.pth"
    safetensors_path = checkpoint_dir / "ema_weights.safetensors"

    saved_resume: dict[str, object] | None = None
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"Cannot --resume; missing {latest_path}")
        saved_resume = dict(torch.load(latest_path, map_location=device, weights_only=False))

    if args.cfg_mode == "auto":
        if saved_resume is not None:
            peek_cfg = saved_resume.get("config", {})
            eff_cfg_mode = str(peek_cfg.get("cfg_mode", "all"))  # type: ignore[union-attr]
        else:
            eff_cfg_mode = "load_only" if (num_phases == 3 or num_materials > 1) else "all"
    else:
        eff_cfg_mode = str(args.cfg_mode)

    eff_fourier_max_period = float(args.fourier_max_period)
    if saved_resume is not None and "--fourier-max-period" not in sys.argv:
        peek_cfg = saved_resume.get("config", {})
        if isinstance(peek_cfg, dict) and "fourier_max_period" in peek_cfg:
            eff_fourier_max_period = float(peek_cfg["fourier_max_period"])

    model = ContinuousLoadConditionedUNet(
        channels=channels,
        attention_levels=attention_levels,
        num_res_blocks=args.num_res_blocks,
        norm_num_groups=args.norm_groups,
        load_min=load_min,
        load_max=load_max,
        use_flash_attention=(device.type == "cuda" and use_amp),
        conditioning_mode=args.conditioning_mode,
        fourier_max_period=eff_fourier_max_period,
        num_phases=num_phases,
        num_materials=num_materials,
        ref_voxel_size_um=ref_vox,
        use_ordinal_material_channel=args.ordinal_material_channel,
        use_z_coord_channel=args.use_z_coord_channel,
        cfg_mode=eff_cfg_mode,
    ).to(device)

    ema = EMAModel(model, decay=args.ema_decay)
    scheduler = build_noise_scheduler(
        sampler="ddpm",
        num_train_timesteps=args.timesteps,
        schedule=args.schedule,
        prediction_type=args.prediction_type,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    batches_per_epoch = (
        min(len(train_loader), args.max_steps) if args.max_steps > 0 else len(train_loader)
    )
    opt_steps_per_epoch = max(1, math.ceil(batches_per_epoch / float(args.grad_accum)))
    total_opt_steps = (
        int(args.max_train_steps)
        if args.max_train_steps > 0
        else int(args.epochs * opt_steps_per_epoch)
    )
    eff_epochs = (
        max(args.epochs, math.ceil(total_opt_steps / float(opt_steps_per_epoch)) + 2)
        if args.max_train_steps > 0
        else int(args.epochs)
    )
    eff_lr_schedule = (
        ("cosine" if (args.max_train_steps > 0 or args.epochs > 1) else "constant")
        if args.lr_schedule == "auto"
        else str(args.lr_schedule)
    )

    physics_criterion: PhysicsInformedDiffusionLoss | None = None
    if args.physics_loss:
        physics_criterion = PhysicsInformedDiffusionLoss(
            alphas_cumprod=scheduler.alphas_cumprod,
            prediction_type=args.prediction_type,
            snr_gamma=args.snr_gamma,
            interface_weight=args.interface_weight,
            support_weight=args.support_weight,
            loading_weight=args.loading_weight,
        ).to(device)
        print(
            f"Physics-informed loss enabled: snr_gamma={args.snr_gamma}, "
            f"iface={args.interface_weight}, support={args.support_weight}, loading={args.loading_weight}",
            flush=True,
        )

    model_config = {
        "patch_size": args.patch_size,
        "channels": list(channels),
        "attention_levels": list(attention_levels),
        "num_res_blocks": args.num_res_blocks,
        "norm_groups": args.norm_groups,
        "load_min": load_min,
        "load_max": load_max,
        "schedule": args.schedule,
        "prediction_type": args.prediction_type,
        "conditioning_mode": args.conditioning_mode,
        "fourier_max_period": eff_fourier_max_period,
        "num_phases": num_phases,
        "num_materials": num_materials,
        "ref_voxel_size_um": ref_vox,
        "use_stress_kpa": args.use_stress_kpa,
        "allow_z_flip": eff_allow_z_flip,
        "allow_xy_rot90": eff_allow_xy_rot90,
        "use_ordinal_material_channel": bool(args.ordinal_material_channel),
        "use_z_coord_channel": bool(args.use_z_coord_channel),
        "cfg_mode": eff_cfg_mode,
        "heldout_states": sorted(args.exclude_states) if args.exclude_states else [],
        "include_states": sorted(args.include_states) if args.include_states else None,
        "physics_loss": args.physics_loss,
        "snr_gamma": args.snr_gamma if args.physics_loss else 0.0,
        "timesteps": args.timesteps,
        "lr": args.lr,
        "lr_schedule": eff_lr_schedule,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
        "max_train_steps": int(args.max_train_steps),
        "total_opt_steps_planned": total_opt_steps,
        "states": states,
        "scan_specs": scan_specs,
        "version": args.version,
    }

    history: list[dict[str, object]] = []
    start_epoch = 0
    global_step = 0
    resume_skip_batches = 0
    best_val_loss = float("inf")
    best_sample_score = float("inf")

    if saved_resume is not None:
        if not args.allow_config_mismatch:
            validate_resume_config(saved_resume.get("config", {}), model_config)  # type: ignore[arg-type]
        model.load_state_dict(saved_resume["model"])  # type: ignore[arg-type]
        ema.load_state_dict(saved_resume["ema"])  # type: ignore[arg-type]
        optimizer.load_state_dict(saved_resume["optimizer"])  # type: ignore[arg-type]
        if "scaler" in saved_resume and scaler.is_enabled():
            scaler.load_state_dict(saved_resume["scaler"])  # type: ignore[arg-type]
        history = list(saved_resume["history"])  # type: ignore[arg-type]
        global_step = int(saved_resume.get("global_step", int(saved_resume["epoch"] + 1) * opt_steps_per_epoch))  # type: ignore[arg-type,operator]
        if bool(saved_resume.get("preempted_mid_epoch", False)):
            start_epoch = int(saved_resume["epoch"])  # type: ignore[arg-type]
            resume_skip_batches = int(saved_resume.get("batch_in_epoch", 0))  # type: ignore[arg-type]
        else:
            start_epoch = int(saved_resume["epoch"]) + 1  # type: ignore[arg-type]
        best_val_loss = float(saved_resume.get("best_val_loss", float("inf")))  # type: ignore[arg-type]
        best_sample_score = float(saved_resume.get("best_sample_score", float("inf")))  # type: ignore[arg-type]
        restore_rng_states(saved_resume["rng_states"])  # type: ignore[arg-type]
        print(
            f"Resumed from epoch={start_epoch} global_step={global_step}/{total_opt_steps} "
            f"(skip_batches={resume_skip_batches}, best_val={best_val_loss:.6f})",
            flush=True,
        )
    elif latest_path.exists():
        raise FileExistsError(
            f"{latest_path} already exists; pass --resume or a new --experiment name."
        )

    stop_requested = False

    def _handle_preempt(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        print(
            f"Received preemption signal {signum}; will checkpoint immediately after current optimizer step.",
            flush=True,
        )
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_preempt)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handle_preempt)

    def _set_step_lr(opt_step_idx: int) -> float:
        mult = compute_lr_multiplier(
            step=opt_step_idx,
            total_steps=total_opt_steps,
            schedule_kind=eff_lr_schedule,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
        )
        cur_lr = float(args.lr * mult)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    def _build_ckpt_payload(
        epoch_idx: int,
        batch_idx: int,
        preempted_mid_epoch: bool,
    ) -> dict[str, object]:
        return {
            "epoch": epoch_idx,
            "batch_in_epoch": batch_idx,
            "preempted_mid_epoch": preempted_mid_epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_sample_score": best_sample_score,
            "config": model_config,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "rng_states": capture_rng_states(),
        }

    def _write_throughput_summary(wall_elapsed: float, steps_this_session: int) -> None:
        sec_per_step = wall_elapsed / max(1, steps_this_session)
        steps_per_sec = float(steps_this_session) / max(wall_elapsed, 1e-6)
        peak_alloc = (
            round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            if device.type == "cuda"
            else 0.0
        )
        peak_res = (
            round(torch.cuda.max_memory_reserved() / 1024**3, 3)
            if device.type == "cuda"
            else 0.0
        )
        summary = {
            "experiment": args.experiment,
            "global_step": global_step,
            "total_opt_steps_planned": total_opt_steps,
            "steps_this_session": steps_this_session,
            "wall_seconds_this_session": round(wall_elapsed, 3),
            "sec_per_optimizer_step": round(sec_per_step, 4),
            "optimizer_steps_per_sec": round(steps_per_sec, 4),
            "estimated_gpu_hours_per_10k_steps": round(sec_per_step * 10_000.0 / 3600.0, 3),
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "patch_size": args.patch_size,
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
        }
        txt = json.dumps(summary, indent=2)
        (result_dir / "throughput_summary.json").write_text(txt)
        (checkpoint_dir / "throughput_summary.json").write_text(txt)

    def _unpack_batch(
        batch: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if len(batch) == 4:
            imgs, lds, mats, voxs = batch
            return (
                imgs.to(device, non_blocking=True),
                lds.to(device, non_blocking=True),
                mats.to(device, non_blocking=True),
                voxs.to(device, non_blocking=True),
            )
        imgs, lds = batch
        return imgs.to(device, non_blocking=True), lds.to(device, non_blocking=True), None, None

    def compute_batch_loss(
        batch: tuple[torch.Tensor, ...],
        is_train: bool,
    ) -> torch.Tensor:
        images, loads, mats, voxs = _unpack_batch(batch)
        bsz = images.shape[0]
        noise = torch.randn_like(images)
        timesteps = torch.randint(0, args.timesteps, (bsz,), device=device).long()
        if is_train and args.cfg_drop_prob > 0.0:
            keep = torch.rand(bsz, device=device) >= args.cfg_drop_prob
            cond_mask = keep.to(torch.float32)
        else:
            cond_mask = torch.ones(bsz, device=device, dtype=torch.float32)

        noisy = scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)
        target = (
            scheduler.get_velocity(images, noise, timesteps)
            if args.prediction_type == "v_prediction"
            else noise
        )

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(
                noisy,
                timesteps,
                loads,
                cond_mask=cond_mask,
                material_ids=mats,
                voxel_sizes=voxs,
            )
            if physics_criterion is not None:
                loss, _ = physics_criterion(
                    model_pred=pred,
                    target=target,
                    x_t=noisy,
                    x_0=images,
                    timesteps=timesteps,
                    cond_mask=cond_mask,
                )
            else:
                loss = F.mse_loss(pred.float(), target.float())
        return loss

    session_start = time.perf_counter()
    steps_this_session = 0
    budget_reached = args.max_train_steps > 0 and global_step >= args.max_train_steps

    for epoch in range(start_epoch, eff_epochs):
        if budget_reached:
            break
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_total = 0.0
        train_steps = 0
        accum_micro = 0
        cur_lr = _set_step_lr(global_step)
        last_sample_metrics: dict[str, float] = {}

        for step_idx, batch in enumerate(train_loader, start=1):
            if resume_skip_batches > 0 and step_idx <= resume_skip_batches:
                continue

            raw_loss = compute_batch_loss(batch, is_train=True)
            scaled_loss = raw_loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            train_total += float(raw_loss.item())
            train_steps += 1
            accum_micro += 1

            is_last_batch = (step_idx == len(train_loader)) or (
                bool(args.max_steps) and train_steps >= args.max_steps
            )
            will_hit_budget = (
                args.max_train_steps > 0 and (global_step + 1) >= args.max_train_steps
            )
            if (accum_micro >= args.grad_accum) or is_last_batch or stop_requested or will_hit_budget:
                cur_lr = _set_step_lr(global_step)
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                global_step += 1
                steps_this_session += 1
                accum_micro = 0

                if args.log_every > 0 and global_step % args.log_every == 0:
                    elapsed_s = time.perf_counter() - session_start
                    sps = elapsed_s / max(1, steps_this_session)
                    print(
                        f"Step {global_step}/{total_opt_steps} (epoch {epoch + 1}): "
                        f"loss={raw_loss.item():.6f} lr={cur_lr:.2e} sec/step={sps:.3f}",
                        flush=True,
                    )

                if args.sample_val_every_steps > 0 and global_step % args.sample_val_every_steps == 0:
                    ema.shadow_model.eval()
                    last_sample_metrics = evaluate_sample_validation_score(
                        ema_model=ema.shadow_model,
                        val_loader=val_loader,
                        num_train_timesteps=args.timesteps,
                        schedule=args.schedule,
                        prediction_type=args.prediction_type,
                        ddim_steps=args.sample_val_ddim_steps,
                        max_samples=args.sample_val_count,
                        guidance_scale=args.sample_val_guidance,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        seed=args.seed + 30_011,
                    )
                    comp_score = last_sample_metrics["sample_composite_score"]
                    print(
                        f"[Sample Check @ step {global_step}] {json.dumps(last_sample_metrics)}",
                        flush=True,
                    )
                    if comp_score < best_sample_score:
                        best_sample_score = comp_score
                        sp_payload = _build_ckpt_payload(epoch, step_idx, preempted_mid_epoch=False)
                        atomic_torch_save(sp_payload, best_sample_path)
                        save_ema_safetensors(
                            ema,
                            model_config,
                            checkpoint_dir / "best_sample.safetensors",
                            extra_metadata={"global_step": str(global_step)},
                        )
                    model.train()

                if stop_requested and not is_last_batch:
                    mid_payload = _build_ckpt_payload(epoch, step_idx, preempted_mid_epoch=True)
                    atomic_torch_save(mid_payload, latest_path)
                    save_ema_safetensors(
                        ema,
                        model_config,
                        safetensors_path,
                        extra_metadata={"global_step": str(global_step), "preempted": "true"},
                    )
                    _write_throughput_summary(time.perf_counter() - session_start, steps_this_session)
                    print(
                        f"Mid-epoch preemption checkpoint saved cleanly at epoch={epoch + 1}, "
                        f"batch={step_idx}, global_step={global_step}.",
                        flush=True,
                    )
                    return

                if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                    budget_reached = True
                    break

            if args.max_steps and train_steps >= args.max_steps:
                break

        resume_skip_batches = 0
        ema_model = ema.shadow_model
        ema_model.eval()
        val_gen = torch.Generator(device=device).manual_seed(args.seed + 10_007)
        val_total = 0.0
        val_sf_mae_total = 0.0
        val_steps = 0

        with torch.no_grad():
            for batch in val_loader:
                images, loads, mats, voxs = _unpack_batch(batch)
                bsz = images.shape[0]
                noise = torch.randn(images.shape, generator=val_gen, device=device, dtype=images.dtype)
                timesteps = torch.randint(
                    0, args.timesteps, (bsz,), generator=val_gen, device=device
                ).long()
                noisy = scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)
                target = (
                    scheduler.get_velocity(images, noise, timesteps)
                    if args.prediction_type == "v_prediction"
                    else noise
                )
                ones = torch.ones(bsz, device=device, dtype=torch.float32)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = ema_model(
                        noisy,
                        timesteps,
                        loads,
                        cond_mask=ones,
                        material_ids=mats,
                        voxel_sizes=voxs,
                    )
                    v_loss = F.mse_loss(pred.float(), target.float())
                x0_hat = reconstruct_x0(
                    x_t=noisy,
                    model_pred=pred,
                    timesteps=timesteps,
                    alphas_cumprod=scheduler.alphas_cumprod,
                    prediction_type=args.prediction_type,
                )
                sf_hat = (x0_hat[:, 0] > 0.0).float().mean(dim=(1, 2, 3))
                sf_true = (images[:, 0] > 0.0).float().mean(dim=(1, 2, 3))
                val_sf_mae_total += float((sf_hat - sf_true).abs().mean().item())
                val_total += float(v_loss.item())
                val_steps += 1
                if args.max_val_steps and val_steps >= args.max_val_steps:
                    break

        if device.type == "cuda":
            torch.cuda.synchronize()

        val_loss = val_total / max(1, val_steps)
        val_x0_sf_mae = val_sf_mae_total / max(1, val_steps)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        epoch_elapsed = time.perf_counter() - started
        opt_steps_this_epoch = max(1, math.ceil(max(1, train_steps) / float(args.grad_accum)))
        record: dict[str, object] = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "lr": round(cur_lr, 8),
            "train_loss": round(train_total / max(1, train_steps), 6),
            "val_loss_ema": round(val_loss, 6),
            "val_x0_sf_mae": round(val_x0_sf_mae, 6),
            "best_val_loss": round(best_val_loss, 6),
            "best_sample_score": (
                round(best_sample_score, 6) if math.isfinite(best_sample_score) else None
            ),
            "epoch_seconds": round(epoch_elapsed, 2),
            "sec_per_step": round(epoch_elapsed / float(opt_steps_this_epoch), 4),
            "peak_allocated_gib": (
                round(torch.cuda.max_memory_allocated() / 1024**3, 3)
                if device.type == "cuda"
                else 0.0
            ),
            "peak_reserved_gib": (
                round(torch.cuda.max_memory_reserved() / 1024**3, 3)
                if device.type == "cuda"
                else 0.0
            ),
        }
        record.update(last_sample_metrics)
        history.append(record)
        print(json.dumps(record), flush=True)

        all_fields: list[str] = []
        for h_row in history:
            for fk in h_row.keys():
                if fk not in all_fields:
                    all_fields.append(fk)
        with (result_dir / "losses.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_fields)
            writer.writeheader()
            writer.writerows(history)

        ckpt_payload = _build_ckpt_payload(epoch, 0, preempted_mid_epoch=False)
        atomic_torch_save(ckpt_payload, latest_path)
        save_ema_safetensors(
            ema,
            model_config,
            safetensors_path,
            extra_metadata={"global_step": str(global_step)},
        )
        if is_best:
            atomic_torch_save(ckpt_payload, best_path)
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            atomic_torch_save(ckpt_payload, checkpoint_dir / f"epoch_{epoch + 1:03d}.pth")

        if stop_requested:
            _write_throughput_summary(time.perf_counter() - session_start, steps_this_session)
            print(
                f"Clean exit after saving epoch {epoch + 1} (global_step={global_step}) checkpoint.",
                flush=True,
            )
            return

    _write_throughput_summary(time.perf_counter() - session_start, steps_this_session)
    print(f"Training completed at global_step={global_step}.", flush=True)


if __name__ == "__main__":
    main()
