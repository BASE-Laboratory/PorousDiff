"""RAM-cached datasets, multi-phase hierarchical encoding, symmetries, and RNG helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

MATERIAL_TO_ID: dict[str, int] = {
    "virgin_carbon": 0,
    "tio2_anode": 1,
    "cuhcf_cathode": 2,
}
ID_TO_MATERIAL: dict[int, str] = {v: k for k, v in MATERIAL_TO_ID.items()}


def resolve_material_id(material: str | int) -> int:
    """Map canonical material name or integer index to `[0, 1, 2]`."""
    if isinstance(material, int):
        if material not in ID_TO_MATERIAL:
            raise ValueError(f"Unknown material_id {material}; valid={list(ID_TO_MATERIAL)}")
        return material
    key = material.strip().lower()
    if key in MATERIAL_TO_ID:
        return MATERIAL_TO_ID[key]
    raise ValueError(f"Unknown material {material!r}; choose from {list(MATERIAL_TO_ID)}")


def default_project_root() -> Path:
    """Resolve data/checkpoint root via `POROUSDIFF_ROOT` environment variable or CWD."""
    env = os.environ.get("POROUSDIFF_ROOT")
    if env:
        return Path(env).expanduser()
    return Path.cwd()


def resolve_scan_load_value(scan: Mapping[str, object], use_stress_kpa: bool) -> float:
    """Extract physical load or calibrated compressive stress (`kPa`) without unit mixing."""
    st = str(scan.get("state", "<unknown>"))
    if use_stress_kpa:
        val = scan.get("stress_kpa")
        if val is None:
            raise ValueError(
                f"use_stress_kpa=True, but scan {st!r} has stress_kpa=None. "
                "Ensure all manifest scans carry calibrated stress_kpa."
            )
        if not isinstance(val, (int, float, str)):
            raise TypeError(f"Invalid stress_kpa={val!r} on scan {st!r}")
        return float(val)

    val_mv = scan.get("load_mv_per_v")
    if val_mv is None:
        raise ValueError(f"use_stress_kpa=False, but scan {st!r} has load_mv_per_v=None.")
    if not isinstance(val_mv, (int, float, str)):
        raise TypeError(f"Invalid load_mv_per_v={val_mv!r} on scan {st!r}")
    return float(val_mv)


def _as_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, (int, float, str)):
        return float(val)
    return float(default)


def _as_int(val: object, default: int = 0) -> int:
    if isinstance(val, (int, float, str)):
        return int(val)
    return int(default)


@dataclass(frozen=True)
class ScanSpec:
    """Typed metadata for one compression scan."""

    state: str
    material: str
    beamline: str
    load_value: float
    load_unit: str = "kPa"
    voxel_size_um: float = 1.0
    num_phases: int = 2
    patch_dir_name: str | None = None
    patch_dir: str | None = None
    strain_z: float | None = None
    is_repeat: bool = False

    @property
    def used_stress_kpa(self) -> bool:
        return self.load_unit == "kPa"

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "material": self.material,
            "beamline": self.beamline,
            "load_value": self.load_value,
            "load_unit": self.load_unit,
            "used_stress_kpa": self.used_stress_kpa,
            "voxel_size_um": self.voxel_size_um,
            "num_phases": self.num_phases,
            "patch_dir_name": self.patch_dir_name,
            "patch_dir": self.patch_dir,
            "strain_z": self.strain_z,
            "is_repeat": self.is_repeat,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> ScanSpec:
        used_kpa = bool(raw.get("used_stress_kpa", str(raw.get("load_unit", "")).lower() == "kpa"))
        unit_raw = raw.get("load_unit")
        if used_kpa:
            unit = "kPa"
        elif unit_raw:
            unit = str(unit_raw)
        else:
            unit = "mV/V"
        sz = raw.get("strain_z")
        pdir = raw.get("patch_dir")
        pname = raw.get("patch_dir_name")
        return cls(
            state=str(raw["state"]),
            material=str(raw.get("material", "virgin_carbon")),
            beamline=str(raw.get("beamline", "primary")),
            load_value=_as_float(raw.get("load_value"), 0.0),
            load_unit=unit,
            voxel_size_um=_as_float(raw.get("voxel_size_um", raw.get("effective_voxel_size_um")), 1.0),
            num_phases=_as_int(raw.get("num_phases"), 2),
            patch_dir_name=str(pname) if pname else None,
            patch_dir=str(pdir) if pdir else None,
            strain_z=float(sz) if isinstance(sz, (int, float, str)) else None,
            is_repeat=bool(raw.get("is_repeat", raw.get("is_repeat_or_secondary", False))),
        )

    def __getitem__(self, key: str) -> object:
        return self.to_dict()[key]

    def get(self, key: str, default: object = None) -> object:
        return self.to_dict().get(key, default)


def parse_state_entries(
    entries: Sequence[str] | None,
    states_json: Path | None = None,
    default_states: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Parse `state=load` or `state` CLI entries or a JSON mapping into `{state: load_value}`."""
    import json
    from porousdiff.preprocessing import parse_load_value

    if states_json is not None:
        raw = json.loads(Path(states_json).read_text())
        return {str(k): _as_float(v) for k, v in raw.items()}
    if not entries:
        return {str(k): float(v) for k, v in (default_states or {}).items()}

    mapping: dict[str, float] = {}
    for item in entries:
        if "=" in item:
            name, val_s = item.split("=", 1)
            mapping[name.strip()] = float(val_s.strip())
        else:
            name = item.strip()
            mapping[name] = parse_load_value(name)
    return mapping


def load_scan_specs(
    manifest_json: Path | None = None,
    data_root: Path | None = None,
    states: Sequence[str] | None = None,
    states_json: Path | None = None,
    include_states: Sequence[str] | set[str] | None = None,
    exclude_states: Sequence[str] | set[str] | None = None,
    include_repeats: bool = False,
    beamline: str = "",
    use_stress_kpa: bool = False,
    default_material: str = "auto",
    default_voxel_size_um: float = 1.0,
    min_scans: int = 1,
    sort_by_load: bool = False,
) -> tuple[list[ScanSpec], int, float, bool]:
    """Load typed `ScanSpec` records from `bundle_manifest.json` or `--states` / `--states-json`.

    Returns `(specs, max_num_phases, ref_voxel_size_um, effective_use_stress_kpa)`.
    """
    import json
    from porousdiff.preprocessing import infer_material_name

    if manifest_json is not None:
        manifest = json.loads(Path(manifest_json).read_text())
        all_scans: list[Mapping[str, object]] = list(manifest.get("scans", []))
        inc_resolved = resolve_manifest_state_subset(
            all_scans,
            sorted(include_states) if include_states is not None else None,
            "--include-states",
        )
        exc_resolved = resolve_manifest_state_subset(
            all_scans,
            sorted(exclude_states) if exclude_states is not None else None,
            "--exclude-states",
        )

        filtered_scans: list[Mapping[str, object]] = []
        for scan in all_scans:
            st = str(scan["state"])
            sc_beam = str(scan.get("beamline", "primary"))
            if beamline and sc_beam != beamline:
                continue
            if not include_repeats and bool(scan.get("is_repeat_or_secondary", False)):
                if inc_resolved is None or st not in inc_resolved:
                    continue
            if inc_resolved is not None and st not in inc_resolved:
                continue
            if exc_resolved is not None and st in exc_resolved:
                continue
            filtered_scans.append(scan)

        if len(filtered_scans) < min_scans:
            raise ValueError(
                f"Manifest filtering yielded < {min_scans} states ({len(filtered_scans)} found)"
            )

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

        specs: list[ScanSpec] = []
        max_phases = 2
        vox_list: list[float] = []
        manifest_default_vox = _as_float(manifest.get("effective_voxel_size_um"), default_voxel_size_um)
        eff_root = Path(data_root) if data_root is not None else Path(manifest_json).parent

        for scan in filtered_scans:
            st = str(scan["state"])
            load_val = resolve_scan_load_value(scan, eff_use_kpa)
            eff_vox = _as_float(scan.get("effective_voxel_size_um"), manifest_default_vox)
            n_ph = _as_int(scan.get("num_phases"), 2)
            max_phases = max(max_phases, n_ph)
            vox_list.append(eff_vox)

            pname = str(scan["patch_dir_name"]) if scan.get("patch_dir_name") else None
            pdir_path = (eff_root / pname) if pname else None
            raw_sz = scan.get("strain_z")

            specs.append(
                ScanSpec(
                    state=st,
                    material=str(scan.get("material", "virgin_carbon")),
                    beamline=str(scan.get("beamline", "primary")),
                    load_value=load_val,
                    load_unit="kPa" if eff_use_kpa else "mV/V",
                    voxel_size_um=eff_vox,
                    num_phases=n_ph,
                    patch_dir_name=pname,
                    patch_dir=str(pdir_path) if (pdir_path and pdir_path.is_dir()) else None,
                    strain_z=float(raw_sz) if isinstance(raw_sz, (int, float, str)) else None,
                    is_repeat=bool(scan.get("is_repeat_or_secondary", False)),
                )
            )

        if sort_by_load:
            specs.sort(key=lambda s: (s.material, s.beamline, s.load_value))
        ref_vox = float(np.median(vox_list)) if vox_list else float(default_voxel_size_um)
        return specs, max_phases, ref_vox, eff_use_kpa

    parsed = parse_state_entries(states, states_json=states_json)
    if len(parsed) < min_scans:
        raise ValueError(f"State specification yielded < {min_scans} states ({len(parsed)} found)")

    unit = "kPa" if use_stress_kpa else "mV/V"
    specs = []
    max_phases = 2
    for st, lv in parsed.items():
        mat = infer_material_name(st) if default_material == "auto" else default_material
        n_ph = 3 if mat != "virgin_carbon" else 2
        max_phases = max(max_phases, n_ph)
        specs.append(
            ScanSpec(
                state=st,
                material=mat,
                beamline=beamline or "primary",
                load_value=float(lv),
                load_unit=unit,
                voxel_size_um=float(default_voxel_size_um),
                num_phases=n_ph,
            )
        )
    if sort_by_load:
        specs.sort(key=lambda s: (s.material, s.beamline, s.load_value))
    return specs, max_phases, float(default_voxel_size_um), bool(use_stress_kpa)


def resolve_checkpoint_path(
    output_root: Path,
    experiment: str,
    explicit_checkpoint: Path | None = None,
) -> Path | None:
    """Locate `explicit_checkpoint`, `best_sample.pth`, `latest.pth`, `ema_weights.safetensors`, or `best_val.pth`.

    Prioritizes sample-validated (`best_sample.pth`) and converged EMA (`latest.pth` / `ema_weights.safetensors`)
    over single-timestep denoising MSE (`best_val.pth`), since low single-step denoising loss does not
    guarantee realistic porous topology.
    """
    ckpt_dir = Path(output_root) / "checkpoints" / experiment
    if explicit_checkpoint is not None:
        if explicit_checkpoint.is_file():
            return explicit_checkpoint
        rel_cand = ckpt_dir / explicit_checkpoint
        return rel_cand if rel_cand.is_file() else None
    for name in ("best_sample.pth", "latest.pth", "ema_weights.safetensors", "best_val.pth"):
        cand = ckpt_dir / name
        if cand.is_file():
            return cand
    return None


def resolve_manifest_state_subset(
    scans: Sequence[Mapping[str, object]],
    requested: Sequence[str] | None,
    flag_name: str = "--states",
) -> set[str] | None:
    """Resolve user-supplied state names against manifest `state`, `source_folder`/`folder`, or beamline-stripped suffix.

    Raises `ValueError` if any requested name matches zero scans or ambiguously matches multiple
    beamline-prefixed scans, preventing silent held-out data leakage from prefixes or typos.
    """
    if requested is None:
        return None
    req_list = [str(r).strip() for r in requested if str(r).strip()]
    if not req_list:
        return set()

    resolved: set[str] = set()
    available = [str(sc.get("state", "")) for sc in scans]
    for req in req_list:
        exact = [str(sc["state"]) for sc in scans if str(sc.get("state")) == req]
        if exact:
            resolved.update(exact)
            continue
        sub = [
            str(sc["state"])
            for sc in scans
            if str(sc.get("folder", "")) == req
            or str(sc.get("source_folder", "")) == req
            or str(sc.get("state", "")).split("__", 1)[-1] == req
        ]
        if len(sub) == 1:
            resolved.add(sub[0])
        elif len(sub) > 1:
            raise ValueError(
                f"Ambiguous state {req!r} in {flag_name}; matches multiple beamlines: {sub}. "
                "Specify the full beamline-prefixed state name."
            )
        else:
            raise ValueError(
                f"Unknown state {req!r} in {flag_name}; available manifest states: {available}"
            )
    return resolved


def _read_checkpoint_config_only(ckpt_path: Path) -> dict[str, object]:
    """Read `config` dict from either `.safetensors` header metadata or `.pth` checkpoint."""
    if ckpt_path.suffix.lower() == ".safetensors":
        import json
        from safetensors import safe_open

        with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
        cfg_raw = meta.get("config_json", "")
        if cfg_raw:
            return dict(json.loads(cfg_raw))
        sidecar = ckpt_path.with_name("config.json")
        return dict(json.loads(sidecar.read_text())) if sidecar.is_file() else {}
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = saved.get("config", {})
    return dict(cfg) if isinstance(cfg, Mapping) else {}


def resolve_use_stress_kpa_from_checkpoints(
    output_root: Path,
    experiments: Sequence[str],
    explicit_checkpoint: Path | None = None,
    default: bool = False,
) -> tuple[bool, bool]:
    """Read `use_stress_kpa` directly from saved checkpoint config(s) as single source of truth.

    Returns `(use_stress_kpa, found_any_checkpoint)`. Raises `ValueError` if multiple
    compared checkpoints were trained with incompatible load units (`kPa` vs `mV/V`).
    """
    units_by_exp: dict[str, bool] = {}
    for idx, exp in enumerate(experiments):
        ckpt_p = resolve_checkpoint_path(
            output_root=output_root,
            experiment=exp,
            explicit_checkpoint=explicit_checkpoint if idx == 0 else None,
        )
        if ckpt_p is not None:
            cfg = _read_checkpoint_config_only(ckpt_p)
            units_by_exp[exp] = bool(cfg.get("use_stress_kpa", False))

    if not units_by_exp:
        return bool(default), False

    unique_units = set(units_by_exp.values())
    if len(unique_units) > 1:
        raise ValueError(
            f"Cannot compare checkpoints trained with incompatible load units (use_stress_kpa={units_by_exp})."
        )
    return next(iter(unique_units)), True


def symmetry_group_order(allow_z_flip: bool = False, allow_xy_rot90: bool = True) -> int:
    """Return number of distinct symmetries under `(allow_z_flip, allow_xy_rot90)`."""
    inplane = 8 if allow_xy_rot90 else 4
    return inplane * (2 if allow_z_flip else 1)


def apply_compression_safe_symmetry(
    patch: np.ndarray,
    sym_id: int,
    allow_z_flip: bool = False,
    allow_xy_rot90: bool = True,
) -> np.ndarray:
    """Apply compression-axis-preserving symmetries in `D_4(XY)` (`8`) or `D_2(XY)` (`4`) x `Z_2(Z)`.

    Axis 0 (`Z`) is the vertical compression plunger axis; axes 1 and 2 (`Y, X`)
    span the sheet plane. Never swaps `Z` with `X` or `Y`.
    - `allow_z_flip=False` (default) preserves directional plunger-to-base Z compaction gradients.
    - `allow_xy_rot90=False` restricts in-plane symmetries to `180°` rotations and `X`/`Y` flips
      (`D_2(XY)`, never swapping `X` with `Y`), preserving carded/needled machine-direction anisotropy.
    """
    order = symmetry_group_order(allow_z_flip=allow_z_flip, allow_xy_rot90=allow_xy_rot90)
    code = int(sym_id) % order
    out = patch

    if allow_xy_rot90:
        rot_k = code & 0b11
        flip_y = bool((code >> 2) & 0b1)
        flip_z = bool((code >> 3) & 0b1) if allow_z_flip else False
        if rot_k:
            out = np.rot90(out, k=rot_k, axes=(1, 2))
        if flip_y:
            out = np.flip(out, axis=1)
        if flip_z:
            out = np.flip(out, axis=0)
    else:
        flip_x = bool(code & 0b1)
        flip_y = bool((code >> 1) & 0b1)
        flip_z = bool((code >> 2) & 0b1) if allow_z_flip else False
        if flip_x:
            out = np.flip(out, axis=2)
        if flip_y:
            out = np.flip(out, axis=1)
        if flip_z:
            out = np.flip(out, axis=0)

    return np.ascontiguousarray(out)


def encode_phases_to_channels(patch: np.ndarray, num_phases: int = 2) -> torch.Tensor:
    """Encode `{0, 1}` or `{0, 1, 2}` `uint8` 3D volume into `{-1.0, +1.0}` float32 channels.

    For `num_phases == 3`, uses hierarchical 2-channel parameterization:
      - Channel 0 (`c_solid`): `+1` if `patch >= 1` (`carbon` OR `coating`), `-1` if `pore` (`0`).
      - Channel 1 (`c_coating`): `+1` if `patch == 2` (`active_coating`), `-1` otherwise.
    """
    if num_phases == 2:
        return (
            torch.from_numpy((patch > 0).astype(np.float32))
            .unsqueeze(0)
            .mul_(2.0)
            .sub_(1.0)
        )
    if num_phases == 3:
        solid = (patch >= 1).astype(np.float32) * 2.0 - 1.0
        coating = (patch == 2).astype(np.float32) * 2.0 - 1.0
        return torch.from_numpy(np.stack([solid, coating], axis=0))
    raise ValueError(f"Unsupported num_phases={num_phases}; expected 2 or 3")


def decode_channels_to_phases(
    tensor: torch.Tensor | np.ndarray,
    enforce_solid_support: bool = True,
    threshold: float = 0.0,
) -> np.ndarray:
    """Decode continuous diffusion output `[C, D, H, W]` or `[B, C, D, H, W]` to `uint8` phases."""
    arr = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    if arr.ndim not in (4, 5):
        raise ValueError(f"Expected 4D [C,D,H,W] or 5D [B,C,D,H,W] array, got {arr.shape}")

    c_axis = 0 if arr.ndim == 4 else 1
    n_ch = arr.shape[c_axis]
    if n_ch == 1:
        slc = arr[0] if arr.ndim == 4 else arr[:, 0]
        return (slc > threshold).astype(np.uint8)
    if n_ch == 2:
        s_raw = arr[0] if arr.ndim == 4 else arr[:, 0]
        c_raw = arr[1] if arr.ndim == 4 else arr[:, 1]
        solid = s_raw > threshold
        coat = c_raw > threshold
        if enforce_solid_support:
            coat = coat & solid
        return (solid.astype(np.uint8) + coat.astype(np.uint8)).astype(np.uint8)
    raise ValueError(f"Unsupported channel count {n_ch}; expected 1 or 2")


def resolve_patch_split_dir(
    data_root: Path,
    state_name: str,
    patch_size: int,
    version: str,
    split: str,
    patch_dir_name: str | None = None,
    fallback_root: Path | None = None,
) -> Path:
    """Resolve `<state>_{binary,multiphase}_patches<P>_<version>/<split>` directory."""
    roots = [data_root]
    if fallback_root is not None and fallback_root != data_root:
        roots.append(fallback_root)
    candidates: list[Path] = []
    for root in roots:
        if patch_dir_name:
            candidates.append(root / patch_dir_name / split)
        candidates.extend(
            [
                root / f"{state_name}_binary_patches{patch_size}_{version}" / split,
                root / f"{state_name}_multiphase_patches{patch_size}_{version}" / split,
            ]
        )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def load_split_patches(
    split_dir: Path,
    expected_shape: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Load `[N, D, H, W]` `uint8` patches from stacked `patches.npy` or individual `.npy` files."""
    stacked_path = split_dir / "patches.npy"
    if stacked_path.is_file():
        arr = np.load(stacked_path)
        if arr.ndim != 4 or arr.dtype != np.uint8:
            raise ValueError(f"Expected 4D uint8 array in {stacked_path}, got {arr.shape} {arr.dtype}")
        if expected_shape is not None and arr.shape[1:] != expected_shape:
            raise ValueError(f"Expected patch shape {expected_shape} in {stacked_path}, got {arr.shape[1:]}")
        return arr

    files = sorted(
        p for p in split_dir.glob("*.npy") if p.name not in ("patches.npy", "tall_patches.npy")
    )
    if not files:
        raise RuntimeError(f"No patches found in {split_dir}")

    patches = []
    for path in files:
        p = np.load(path)
        if p.dtype != np.uint8:
            raise ValueError(f"Expected uint8 patch in {path}, got {p.dtype}")
        if expected_shape is not None and p.shape != expected_shape:
            raise ValueError(f"Expected patch shape {expected_shape} in {path}, got {p.shape}")
        patches.append(p)
    return np.stack(patches, axis=0)


def load_tall_or_split_patches(
    split_dir: Path,
    fallback_patches: np.ndarray,
) -> np.ndarray:
    """Load full-clean-height `[N, D_tall, H, W]` `tall_patches.npy` if available for mirror-free baselines."""
    tall_path = Path(split_dir) / "tall_patches.npy"
    if tall_path.is_file():
        arr = np.load(tall_path)
        if (
            arr.ndim == 4
            and arr.dtype == np.uint8
            and arr.shape[0] >= 1
            and arr.shape[1] >= fallback_patches.shape[1]
            and arr.shape[2:] == fallback_patches.shape[2:]
        ):
            return arr
    return fallback_patches


class LoadConditionedPatchDataset(Dataset):
    """RAM-cached 3D microstructure dataset paired with continuous load values."""

    def __init__(
        self,
        data_root: Path,
        states: Mapping[str, float],
        split: str,
        patch_size: int = 96,
        version: str = "carbon_calibrated_v1",
        augment: bool = False,
        num_phases: int = 2,
        allow_z_flip: bool = False,
        allow_xy_rot90: bool = True,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"Invalid split {split!r}; expected 'train' or 'val'")
        if not states:
            raise ValueError("states mapping must not be empty")

        self.data_root = Path(data_root)
        self.states = {str(k): float(v) for k, v in states.items()}
        self.split = split
        self.patch_size = patch_size
        self.version = version
        self.augment = augment
        self.num_phases = num_phases
        self.allow_z_flip = allow_z_flip
        self.allow_xy_rot90 = allow_xy_rot90

        expected_shape = (patch_size, patch_size, patch_size)
        volume_blocks: list[np.ndarray] = []
        load_blocks: list[np.ndarray] = []
        self.state_counts: dict[str, int] = {}

        for state_name, load_val in self.states.items():
            split_dir = resolve_patch_split_dir(
                self.data_root, state_name, patch_size, version, split
            )
            arr = load_split_patches(split_dir, expected_shape=expected_shape)
            volume_blocks.append(arr)
            load_blocks.append(np.full(arr.shape[0], load_val, dtype=np.float32))
            self.state_counts[state_name] = int(arr.shape[0])

        self.patches = np.concatenate(volume_blocks, axis=0)
        self.loads = np.concatenate(load_blocks, axis=0)

    def __len__(self) -> int:
        return int(self.patches.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[index]
        if self.augment:
            order = symmetry_group_order(
                allow_z_flip=self.allow_z_flip, allow_xy_rot90=self.allow_xy_rot90
            )
            sym_id = random.randrange(order)
            patch = apply_compression_safe_symmetry(
                patch,
                sym_id,
                allow_z_flip=self.allow_z_flip,
                allow_xy_rot90=self.allow_xy_rot90,
            )

        image = encode_phases_to_channels(patch, num_phases=self.num_phases)
        load_val = torch.tensor(float(self.loads[index]), dtype=torch.float32)
        return image, load_val


class MultiElectrodePatchDataset(Dataset):
    """Unified RAM-cached dataset across Virgin, TiO2-Anode, and CuHCF-Cathode scans.

    Each entry in `scan_specs` specifies:
      - `state`: dataset state identifier
      - `load_value`: scalar load or calibrated compressive stress (`kPa` or `mV/V`)
      - `material`: `'virgin_carbon'`, `'tio2_anode'`, `'cuhcf_cathode'` (or int `0..2`)
      - `voxel_size_um`: effective voxel size in micrometers (default `1.0`)
      - `patch_dir` (optional): explicit patch directory override
    """

    def __init__(
        self,
        data_root: Path,
        scan_specs: Sequence[ScanSpec | Mapping[str, object]],
        split: str,
        patch_size: int = 96,
        version: str = "carbon_calibrated_v1",
        num_phases: int = 3,
        augment: bool = False,
        allow_z_flip: bool = False,
        allow_xy_rot90: bool = True,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"Invalid split {split!r}; expected 'train' or 'val'")
        if not scan_specs:
            raise ValueError("scan_specs must not be empty")

        self.data_root = Path(data_root)
        self.split = split
        self.patch_size = patch_size
        self.version = version
        self.num_phases = num_phases
        self.augment = augment
        self.allow_z_flip = allow_z_flip
        self.allow_xy_rot90 = allow_xy_rot90

        expected_shape = (patch_size, patch_size, patch_size)
        vol_blocks: list[np.ndarray] = []
        load_blocks: list[np.ndarray] = []
        mat_blocks: list[np.ndarray] = []
        vox_blocks: list[np.ndarray] = []
        group_ids: list[np.ndarray] = []
        self.state_counts: dict[str, int] = {}
        self.material_counts: dict[str, int] = {}

        for group_idx, raw_spec in enumerate(scan_specs):
            spec = raw_spec if isinstance(raw_spec, ScanSpec) else ScanSpec.from_mapping(raw_spec)
            state_name = spec.state
            load_val = spec.load_value
            mat_id = resolve_material_id(spec.material)
            mat_name = ID_TO_MATERIAL[mat_id]
            vox_um = spec.voxel_size_um

            if spec.patch_dir is not None:
                split_dir = Path(spec.patch_dir) / split
            else:
                split_dir = resolve_patch_split_dir(
                    self.data_root,
                    state_name,
                    patch_size,
                    version,
                    split,
                    patch_dir_name=spec.patch_dir_name,
                )

            arr = load_split_patches(split_dir, expected_shape=expected_shape)
            n = int(arr.shape[0])
            vol_blocks.append(arr)
            load_blocks.append(np.full(n, load_val, dtype=np.float32))
            mat_blocks.append(np.full(n, mat_id, dtype=np.int64))
            vox_blocks.append(np.full(n, vox_um, dtype=np.float32))
            group_ids.append(np.full(n, group_idx, dtype=np.int64))

            self.state_counts[state_name] = n
            self.material_counts[mat_name] = self.material_counts.get(mat_name, 0) + n

        self.patches = np.concatenate(vol_blocks, axis=0)
        self.loads = np.concatenate(load_blocks, axis=0)
        self.materials = np.concatenate(mat_blocks, axis=0)
        self.voxel_sizes = np.concatenate(vox_blocks, axis=0)
        self._group_ids = np.concatenate(group_ids, axis=0)

    def __len__(self) -> int:
        return int(self.patches.shape[0])

    def build_balanced_weights(self) -> torch.Tensor:
        """Compute per-sample weights giving equal gradient share to each material class
        and each state within a material (prevents 12-load Virgin from drowning 2-load Few-Shot)."""
        weights = np.zeros(len(self), dtype=np.float64)
        unique_mats = np.unique(self.materials)
        for mat_id in unique_mats:
            mat_mask = self.materials == mat_id
            mat_groups = np.unique(self._group_ids[mat_mask])
            for g_id in mat_groups:
                g_mask = mat_mask & (self._group_ids == g_id)
                count = int(np.count_nonzero(g_mask))
                if count > 0:
                    weights[g_mask] = 1.0 / (len(unique_mats) * len(mat_groups) * count)
        return torch.from_numpy(weights)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        patch = self.patches[index]
        if self.augment:
            order = symmetry_group_order(
                allow_z_flip=self.allow_z_flip, allow_xy_rot90=self.allow_xy_rot90
            )
            sym_id = random.randrange(order)
            patch = apply_compression_safe_symmetry(
                patch,
                sym_id,
                allow_z_flip=self.allow_z_flip,
                allow_xy_rot90=self.allow_xy_rot90,
            )

        image = encode_phases_to_channels(patch, num_phases=self.num_phases)
        load_val = torch.tensor(float(self.loads[index]), dtype=torch.float32)
        mat_id = torch.tensor(int(self.materials[index]), dtype=torch.long)
        vox_um = torch.tensor(float(self.voxel_sizes[index]), dtype=torch.float32)
        return image, load_val, mat_id, vox_um


def capture_rng_states() -> dict[str, object]:
    """Capture Python, NumPy, CPU Torch, and all CUDA Torch RNG states."""
    state: dict[str, object] = {
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["rng_torch_cuda"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_states(state: Mapping[str, object]) -> None:
    """Restore RNG states saved by `capture_rng_states` (cross-device tolerant)."""
    if "rng_python" in state:
        random.setstate(state["rng_python"])  # type: ignore[arg-type]
    if "rng_numpy" in state:
        np.random.set_state(state["rng_numpy"])  # type: ignore[arg-type]
    if "rng_torch_cpu" in state:
        torch.set_rng_state(state["rng_torch_cpu"].cpu())  # type: ignore[union-attr]
    elif "rng_torch" in state:
        torch.set_rng_state(state["rng_torch"].cpu())  # type: ignore[union-attr]

    if torch.cuda.is_available() and "rng_torch_cuda" in state:
        saved_cuda = state["rng_torch_cuda"]
        if isinstance(saved_cuda, list) and len(saved_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in saved_cuda])
