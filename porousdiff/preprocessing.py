"""Physics-consistent XCT segmentation, artifact gating, and stratified 3D patch extraction."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, gaussian_filter


@dataclass(frozen=True)
class CalibrationMetadata:
    """Physical calibration linking beamline XCT coordinates and load-cell readings."""

    voxel_size_um: float = 1.0
    spatial_bin: int = 1
    kpa_per_mvv: float | None = None
    punch_diameter_mm: float | None = None
    zero_offset_mvv: float = 0.0
    reference_thickness_slices: int | None = None
    beamline: str = "primary"

    @property
    def effective_voxel_size_um(self) -> float:
        return float(self.voxel_size_um * max(1, self.spatial_bin))

    def load_to_stress_kpa(self, load_mv_v: float) -> float | None:
        if self.kpa_per_mvv is None:
            return None
        return float(max(0.0, (load_mv_v - self.zero_offset_mvv) * self.kpa_per_mvv))

    def resolve_stress_kpa(self, value: float, unit: str = "mv_per_v") -> float | None:
        """Convert parsed load (`mv_per_v`, `kpa`, or `newton`) to mechanical stress in kPa."""
        u = unit.lower()
        if u == "kpa":
            return float(max(0.0, value))
        if u == "newton":
            if self.punch_diameter_mm is None or self.punch_diameter_mm <= 0:
                return None
            radius_m = 0.5 * float(self.punch_diameter_mm) * 1e-3
            area_m2 = float(np.pi * (radius_m**2))
            return float(max(0.0, (value / area_m2) * 1e-3))
        return self.load_to_stress_kpa(value)

    def estimate_strain_z(self, clean_thickness_slices: int) -> float | None:
        if self.reference_thickness_slices is None or self.reference_thickness_slices <= 0:
            return None
        ratio = float(clean_thickness_slices) / float(self.reference_thickness_slices)
        return float(np.clip(1.0 - ratio, 0.0, 0.95))


def has_explicit_material_keyword(text: str) -> bool:
    """Return True if `text` explicitly names TiO2/anode, CuHCF/cathode, or virgin/carbon."""
    low = text.lower()
    keywords = (
        "tio2",
        "titania",
        "anode",
        "cuhcf",
        "cuchf",
        "hexacyano",
        "prussian",
        "cathode",
        "virgin",
        "crbon",
        "carbon",
    )
    return any(k in low for k in keywords)


def infer_material_name(name_or_path: str | Path) -> str:
    """Infer canonical electrode material key from folder name or relative/full path."""
    low = str(name_or_path).replace("\\", "/").lower()
    if any(k in low for k in ("tio2", "titania", "anode")):
        return "tio2_anode"
    if any(k in low for k in ("cuhcf", "cuchf", "hexacyano", "prussian", "cathode")):
        return "cuhcf_cathode"
    return "virgin_carbon"


def make_collision_safe_state_name(
    scan_dir: Path | str,
    material: str,
    beamline: str = "primary",
    existing_names: set[str] | None = None,
) -> str:
    """Build a canonical state key avoiding collisions across generic leaf folders (e.g. `Op001mVV`)."""
    leaf = Path(scan_dir).name.strip().rstrip("_")
    parts: list[str] = []
    if beamline and beamline != "primary" and beamline.lower() not in leaf.lower():
        parts.append(beamline.strip())
    if material != "virgin_carbon" and not has_explicit_material_keyword(leaf):
        parts.append(material)
    parts.append(leaf)
    candidate = "__".join(parts)

    if existing_names is not None and candidate in existing_names:
        if material not in candidate:
            candidate = f"{material}__{candidate}"
        idx = 2
        base = candidate
        while candidate in existing_names:
            candidate = f"{base}_{idx}"
            idx += 1
    return candidate


def _decode_p_number(token: str) -> float:
    norm = re.sub(r"^[Oo](?=p\d)", "0", token.strip())
    return float(norm.replace("p", ".").replace("P", "."))


def load_overrides_table(path: Path) -> dict[str, tuple[float, str]]:
    """Load explicit folder->`(value, unit)` overrides from a `.csv` or `.json` file."""
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text())
        out: dict[str, tuple[float, str]] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                out[str(k)] = (float(v["value"]), str(v.get("unit", "mv_per_v")))
            else:
                out[str(k)] = (float(v), "mv_per_v")
        return out

    out = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (
                row.get("state")
                or row.get("folder")
                or row.get("dataset")
                or row.get("scan")
                or ""
            ).strip()
            val_str = (
                row.get("load")
                or row.get("value")
                or row.get("stress_kpa")
                or row.get("load_mv_per_v")
                or ""
            ).strip()
            if not key or not val_str:
                continue
            default_unit = "kpa" if ("stress_kpa" in row and row.get("stress_kpa")) else "mv_per_v"
            unit = (row.get("unit") or default_unit).strip()
            out[key] = (float(val_str), unit)
    return out


def parse_load_with_unit(
    name: str,
    overrides: dict[str, tuple[float, str]] | None = None,
) -> tuple[float, str]:
    """Parse mechanical load and physical unit (`mv_per_v`, `kpa`, or `newton`) from folder/path.

    Supports:
      - `0p048mVV`, `Op026mVV`, `15mV` -> `("mv_per_v")`
      - `200kPa`, `0p25MPa` (`250 kPa`), `2p5bar` (`250 kPa`) -> `("kpa")`
      - `50N`, `12p5N` -> `("newton")`
      - Explicit CSV/JSON override table entries
    """
    clean = name.strip().rstrip("_")
    leaf = Path(clean.replace("\\", "/")).name
    if overrides:
        for candidate in (clean, name, leaf):
            if candidate in overrides:
                return overrides[candidate]

    match_mvv = re.search(r"((?:0|[Oo]|\d+)p\d+|\d+(?:\.\d+)?)mVV", clean)
    if match_mvv:
        return _decode_p_number(match_mvv.group(1)), "mv_per_v"

    match_mv = re.search(r"((?:0|[Oo]|\d+)p\d+|\d+(?:\.\d+)?)\s*mV(?!V)", clean, flags=re.IGNORECASE)
    if match_mv:
        val = _decode_p_number(match_mv.group(1))
        return (val / 1000.0 if val >= 1.0 else val), "mv_per_v"

    match_mpa = re.search(r"((?:0|[Oo]|\d+)p\d+|\d+(?:\.\d+)?)\s*MPa", clean, flags=re.IGNORECASE)
    if match_mpa:
        return _decode_p_number(match_mpa.group(1)) * 1000.0, "kpa"

    match_kpa = re.search(r"((?:0|[Oo]|\d+)p\d+|\d+(?:\.\d+)?)\s*kPa", clean, flags=re.IGNORECASE)
    if match_kpa:
        return _decode_p_number(match_kpa.group(1)), "kpa"

    match_bar = re.search(r"((?:0|[Oo]|\d+)p\d+|\d+(?:\.\d+)?)\s*bar", clean, flags=re.IGNORECASE)
    if match_bar:
        return _decode_p_number(match_bar.group(1)) * 100.0, "kpa"

    match_n = re.search(r"(?:^|[_\-\s])((?:0|[Oo]|\d+)p\d+|\d+(?:\.\d+)?)\s*N(?:$|[_\-\s])", clean)
    if match_n:
        return _decode_p_number(match_n.group(1)), "newton"

    raise ValueError(
        f"Cannot parse load value from {name!r}; supply --loads-csv or an explicit states mapping."
    )


def parse_load_value(
    name: str,
    overrides: dict[str, tuple[float, str]] | None = None,
) -> float:
    """Parse scalar load value from folder/state names (`mV/V`, `kPa`, `MPa`, `bar`, `N`)."""
    val, _ = parse_load_with_unit(name, overrides=overrides)
    return val


def resolve_tiff_directory(dataset_path: Path) -> Path:
    """Locate `.tif` files directly in `dataset_path` or inside `rec_16bit_Paganin`."""
    direct = list(dataset_path.glob("*.tif")) + list(dataset_path.glob("*.tiff"))
    if direct:
        return dataset_path
    paganin = dataset_path / "rec_16bit_Paganin"
    if paganin.is_dir():
        sub = list(paganin.glob("*.tif")) + list(paganin.glob("*.tiff"))
        if sub:
            return paganin
    raise FileNotFoundError(f"No TIFF slices found under {dataset_path}")


def make_circular_mask(
    shape_hw: tuple[int, int],
    radius_fraction: float = 0.70,
    center: tuple[float, float] | None = None,
) -> np.ndarray:
    """Boolean mask for the inscribed circular electrode punch inside a square XCT slice."""
    if not 0.0 < radius_fraction <= 1.0:
        raise ValueError("radius_fraction must be in (0, 1]")
    h, w = shape_hw
    yc, xc = center if center is not None else (h / 2.0, w / 2.0)
    radius = 0.5 * min(h, w) * radius_fraction
    yy, xx = np.ogrid[:h, :w]
    return ((yy - yc) ** 2 + (xx - xc) ** 2) <= (radius**2)


def estimate_pore_mode(values: np.ndarray) -> tuple[float, float]:
    """Estimate the dominant pore/air intensity mode and robust spread (MAD).

    In porous electrodes (porosity > 50%), the lower/primary histogram mode inside
    the sample ROI corresponds to the pore phase.
    """
    flat = np.asarray(values, dtype=np.float32).ravel()
    if flat.size == 0:
        raise ValueError("Cannot estimate pore mode on empty array")

    lo, hi = np.percentile(flat, [0.5, 90.0])
    if hi <= lo:
        med = float(np.median(flat))
        return med, 1.0

    # Restrict search for the pore peak to below the 75th percentile so dense solid
    # phases never hijack the mode even under heavy compression.
    upper_search = float(np.percentile(flat, 75.0))
    sub = flat[(flat >= lo) & (flat <= max(upper_search, lo + 1.0))]
    if sub.size < 32:
        sub = flat

    hist, edges = np.histogram(sub, bins=128)
    smooth_hist = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
    peak_idx = int(np.argmax(smooth_hist))
    pore_mode = 0.5 * float(edges[peak_idx] + edges[peak_idx + 1])

    pore_side = flat[flat <= pore_mode + (pore_mode - float(np.percentile(flat, 5.0)))]
    if pore_side.size < 16:
        pore_side = sub
    mad = float(np.median(np.abs(pore_side - pore_mode))) * 1.4826
    return pore_mode, max(mad, 1.0)


def compute_pore_referenced_delta(
    image: np.ndarray,
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
) -> tuple[np.ndarray, float, float]:
    """Subtract gentle low-frequency pore background without hollowing out dense fibers.

    Clamping bright fiber pixels near `pore_mode + 2 * pore_std` before Gaussian
    smoothing removes slice-to-slice synchrotron beam flicker and Paganin radial
    cupping while keeping high fiber-packing regions intact under compression.
    """
    img = np.asarray(image, dtype=np.float32)
    roi_vals = img[roi_mask] if roi_mask is not None else img
    pore_mode, pore_std = estimate_pore_mode(roi_vals)

    if sigma > 0:
        clamped = np.minimum(img, pore_mode + 2.0 * pore_std)
        if roi_mask is not None:
            clamped = np.where(roi_mask, clamped, pore_mode)
        background = gaussian_filter(clamped, sigma=sigma)
    else:
        background = np.full_like(img, pore_mode)

    delta = img - background
    return delta, pore_mode, pore_std


def _plateau_isodata_threshold(vals: np.ndarray, nbins: int = 512) -> float:
    """Compute a gap-centered Otsu threshold refined to the half-maximum class midpoint.

    Standard `skimage.filters.threshold_otsu` selects the *leftmost* histogram bin on
    empty intensity gaps and shifts toward the dominant mode under 90%+ class imbalance.
    Centering the optimal Otsu plateau and refining via 1D IsoData yields the unbiased
    50% partial-volume iso-contour `0.5 * (mu_low + mu_high)` for Paganin XCT interfaces.
    """
    hist, bin_edges = np.histogram(vals, bins=nbins)
    hist_f = hist.astype(np.float64)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(hist_f)
    w1 = w0[-1] - w0
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return float(np.median(vals))

    csum = np.cumsum(hist_f * centers)
    m0 = csum[valid] / w0[valid]
    m1 = (csum[-1] - csum[valid]) / w1[valid]
    var_between = w0[valid] * w1[valid] * (m0 - m1) ** 2
    best = var_between >= 0.999 * var_between.max()
    best_centers = centers[valid][best]
    thresh = float(0.5 * (best_centers[0] + best_centers[-1]))

    for _ in range(3):
        lo = vals[vals <= thresh]
        hi = vals[vals > thresh]
        if lo.size == 0 or hi.size == 0:
            break
        thresh = float(0.5 * (lo.mean() + hi.mean()))
    return thresh


def calibrate_delta_threshold(
    reference_slices: Iterable[np.ndarray],
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
) -> float:
    """Calibrate a single shared `delta_threshold` from reference XCT slices."""
    pooled = []
    pore_stds: list[float] = []
    rng = np.random.default_rng(0)
    for slc in reference_slices:
        delta, _, p_std = compute_pore_referenced_delta(slc, roi_mask=roi_mask, sigma=sigma)
        pore_stds.append(p_std)
        vals = delta[roi_mask] if roi_mask is not None else delta.ravel()
        if vals.size > 50_000:
            vals = rng.choice(vals, size=50_000, replace=False)
        pooled.append(vals)

    if not pooled:
        raise ValueError("No reference slices provided for threshold calibration")

    all_vals = np.concatenate(pooled)
    med_pstd = max(float(np.median(pore_stds)), 1.0)
    lo, hi = np.percentile(all_vals, [1.0, 99.8])
    clipped = all_vals[(all_vals >= lo) & (all_vals <= hi)]
    return float(max(_plateau_isodata_threshold(clipped), 3.5 * med_pstd))


def calibrate_multiphase_thresholds(
    reference_slices: Iterable[np.ndarray],
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
    fixed_delta_carbon: float | None = None,
) -> tuple[float, float]:
    """Calibrate `(delta_carbon, delta_coating)` thresholds for 3-phase coated electrodes.

    Gating above `4 * pore_std` isolates solid voxels (`carbon_fiber + active_coating`)
    from the 80–95% pore background so `delta_coating` cleanly splits carbon (`Z=6`) vs
    high-Z coating (`TiO2`/`CuHCF`), and `delta_carbon` lands on the unbiased 50%
    partial-volume midpoint between pore and carbon without high-Z skew.
    """
    pooled: list[np.ndarray] = []
    pore_stds: list[float] = []
    rng = np.random.default_rng(0)
    for slc in reference_slices:
        delta, _, p_std = compute_pore_referenced_delta(slc, roi_mask=roi_mask, sigma=sigma)
        pore_stds.append(p_std)
        vals = delta[roi_mask] if roi_mask is not None else delta.ravel()
        if vals.size > 80_000:
            vals = rng.choice(vals, size=80_000, replace=False)
        pooled.append(vals)

    if not pooled:
        raise ValueError("No reference slices provided for multiphase calibration")

    all_vals = np.concatenate(pooled)
    med_pstd = max(float(np.median(pore_stds)), 1.0)
    solid_gate = 4.0 * med_pstd

    if fixed_delta_carbon is not None:
        delta_carbon = float(fixed_delta_carbon)
        solid_candidates = all_vals[all_vals > delta_carbon]
    else:
        solid_candidates = all_vals[all_vals > solid_gate]

    if solid_candidates.size < 32:
        d_carb = float(fixed_delta_carbon) if fixed_delta_carbon is not None else max(solid_gate, 1000.0)
        return d_carb, d_carb + max(4.0 * med_pstd, 2000.0)

    hi_solid = float(np.percentile(solid_candidates, 99.9))
    solid_clipped = solid_candidates[solid_candidates <= hi_solid]
    if solid_clipped.size < 32 or float(solid_clipped.max() - solid_clipped.min()) < 1e-3:
        d_carb = float(fixed_delta_carbon) if fixed_delta_carbon is not None else max(solid_gate, 1000.0)
        return d_carb, d_carb + max(4.0 * med_pstd, 2000.0)

    delta_coating = _plateau_isodata_threshold(solid_clipped)

    if fixed_delta_carbon is None:
        pore_vals = all_vals[all_vals <= solid_gate]
        carbon_vals = solid_clipped[solid_clipped <= delta_coating]
        if pore_vals.size > 0 and carbon_vals.size > 0:
            delta_carbon = max(
                0.5 * (float(pore_vals.mean()) + float(carbon_vals.mean())),
                3.5 * med_pstd,
            )
        else:
            delta_carbon = max(_plateau_isodata_threshold(all_vals), 3.5 * med_pstd)

    delta_coating = max(float(delta_coating), float(delta_carbon) + max(2.0 * med_pstd, 500.0))
    return float(delta_carbon), float(delta_coating)


def segment_slice_calibrated(
    image: np.ndarray,
    delta_threshold: float = 5500.0,
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Segment a 2D XCT slice using a consistent pore-referenced physical threshold."""
    if delta_threshold <= 0:
        raise ValueError("delta_threshold must be positive")

    delta, pore_mode, pore_std = compute_pore_referenced_delta(
        image, roi_mask=roi_mask, sigma=sigma
    )
    binary = (delta > delta_threshold).astype(np.uint8)
    if roi_mask is not None:
        binary = np.where(roi_mask, binary, 0).astype(np.uint8)
        solid_fraction = float(binary[roi_mask].mean())
    else:
        solid_fraction = float(binary.mean())

    stats = {
        "pore_mode": pore_mode,
        "pore_std": pore_std,
        "solid_fraction": solid_fraction,
    }
    return binary, stats


def strip_partial_volume_carbon_halo(
    labels: np.ndarray,
    delta: np.ndarray,
    delta_carbon: float,
    delta_coating: float,
    halo_px: int = 1,
) -> np.ndarray:
    """Remove thin partial-volume phase-`1` blur shells wrapping phase-`2` coating at pore boundaries.

    Supports both **3D volumes `(Z, Y, X)`** (using an isotropic `3 x 3 x 3` structuring element so
    through-plane `Z` interfaces are treated identically to in-plane `X, Y`) and **2D slices `(Y, X)`**
    (for single-slice preview diagnostics). Eroding `labels == 1` isolates genuine carbon-fibre spines
    (`>= 3 px` diameter) so real fibres and their `0-1-2` triple-phase boundaries stay protected while
    partial-volume rinds are reassigned across `0.5 * (delta_carbon + delta_coating)`.
    """
    if labels.ndim not in (2, 3) or delta.shape != labels.shape:
        raise ValueError(
            f"Expected matching 2D or 3D labels/delta shapes, got {labels.shape} vs {delta.shape}"
        )
    if halo_px < 1:
        return labels
    carb = labels == 1
    coat = labels == 2
    if not (np.any(carb) and np.any(coat)):
        return labels

    pore = labels == 0
    struct3 = np.ones((3,) * labels.ndim, dtype=bool)
    iters = int(halo_px)

    core_carbon = binary_erosion(carb, structure=struct3, iterations=1)
    if np.any(core_carbon):
        protected_carbon = binary_dilation(core_carbon, structure=struct3, iterations=iters + 1) & carb
    else:
        protected_carbon = np.zeros_like(carb)

    near_coat = binary_dilation(coat, structure=struct3, iterations=iters + 1)
    near_pore = binary_dilation(pore, structure=struct3, iterations=iters + 1)
    suspect_halo = carb & near_coat & near_pore & (~protected_carbon)
    if not np.any(suspect_halo):
        return labels

    cleaned = labels.copy()
    mid_02 = 0.5 * (float(delta_carbon) + float(delta_coating))
    cleaned[suspect_halo & (delta >= mid_02)] = 2
    cleaned[suspect_halo & (delta < mid_02)] = 0
    return cleaned


def encode_slice_multiphase_for_3d_halo(
    image: np.ndarray,
    delta_carbon: float,
    delta_coating: float,
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
) -> np.ndarray:
    """Encode a 2D slice into compact `uint8` `{0: pore, 1: low-carbon, 3: high-carbon, 2: coating}`.

    Splits `delta_carbon < delta <= delta_coating` at `0.5 * (delta_carbon + delta_coating)` inside
    a single `uint8` byte so streaming 3D slabs can apply exact 3D `strip_partial_volume_carbon_halo`
    with `3 x 3 x 3` structuring elements without buffering `float32` `delta` stacks in RAM.
    """
    delta, _, _ = compute_pore_referenced_delta(image, roi_mask=roi_mask, sigma=sigma)
    mid_02 = 0.5 * (float(delta_carbon) + float(delta_coating))
    encoded = np.zeros(image.shape, dtype=np.uint8)
    encoded[delta > delta_carbon] = 1
    encoded[(delta >= mid_02) & (delta <= delta_coating)] = 3
    encoded[delta > delta_coating] = 2
    if roi_mask is not None:
        encoded = np.where(roi_mask, encoded, 0).astype(np.uint8)
    return encoded


def strip_partial_volume_carbon_halo_from_encoded(
    encoded_volume: np.ndarray,
    halo_px: int = 1,
) -> np.ndarray:
    """Apply exact 3D (`3 x 3 x 3`) halo cleanup to an encoded `{0, 1, 2, 3}` volume, returning `{0, 1, 2}`."""
    if encoded_volume.ndim != 3:
        raise ValueError(f"Expected 3D encoded volume, got shape {encoded_volume.shape}")
    if halo_px < 1:
        out = encoded_volume.copy()
        out[out == 3] = 1
        return out

    carb = (encoded_volume == 1) | (encoded_volume == 3)
    coat = encoded_volume == 2
    if not (np.any(carb) and np.any(coat)):
        out = encoded_volume.copy()
        out[out == 3] = 1
        return out

    pore = encoded_volume == 0
    struct3 = np.ones((3, 3, 3), dtype=bool)
    iters = int(halo_px)

    core_carbon = binary_erosion(carb, structure=struct3, iterations=1)
    if np.any(core_carbon):
        protected_carbon = binary_dilation(core_carbon, structure=struct3, iterations=iters + 1) & carb
    else:
        protected_carbon = np.zeros_like(carb)

    near_coat = binary_dilation(coat, structure=struct3, iterations=iters + 1)
    near_pore = binary_dilation(pore, structure=struct3, iterations=iters + 1)
    suspect_halo = carb & near_coat & near_pore & (~protected_carbon)

    cleaned = encoded_volume.copy()
    if np.any(suspect_halo):
        cleaned[suspect_halo & (encoded_volume == 3)] = 2
        cleaned[suspect_halo & (encoded_volume == 1)] = 0
    cleaned[cleaned == 3] = 1
    return cleaned


def segment_volume_multiphase(
    volume: np.ndarray,
    delta_carbon: float = 5500.0,
    delta_coating: float | None = None,
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
    strip_halo_px: int = 1,
) -> np.ndarray:
    """Segment a 3D XCT stack `(Z, Y, X)` into `{0, 1, 2}` using isotropic 3D `3 x 3 x 3` halo stripping."""
    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {vol.shape}")
    if delta_coating is None:
        return np.stack(
            [
                segment_slice_calibrated(
                    vol[z], delta_threshold=delta_carbon, roi_mask=roi_mask, sigma=sigma
                )[0]
                for z in range(vol.shape[0])
            ],
            axis=0,
        )
    if strip_halo_px <= 0:
        return np.stack(
            [
                segment_slice_multiphase(
                    vol[z],
                    delta_carbon=delta_carbon,
                    delta_coating=delta_coating,
                    roi_mask=roi_mask,
                    sigma=sigma,
                    strip_halo_px=0,
                )[0]
                for z in range(vol.shape[0])
            ],
            axis=0,
        )
    encoded_stack = np.stack(
        [
            encode_slice_multiphase_for_3d_halo(
                vol[z],
                delta_carbon=delta_carbon,
                delta_coating=delta_coating,
                roi_mask=roi_mask,
                sigma=sigma,
            )
            for z in range(vol.shape[0])
        ],
        axis=0,
    )
    return strip_partial_volume_carbon_halo_from_encoded(encoded_stack, halo_px=strip_halo_px)


def audit_halo_anisotropy_preservation(
    raw_labels: np.ndarray,
    cleaned_labels: np.ndarray,
) -> dict[str, float]:
    """Quantify solid & pore `XY/Z` chord anisotropy drift before vs. after 3D halo cleanup."""
    from porousdiff.metrics import directional_chord_metrics

    raw_b = np.asarray(raw_labels) >= 1
    cln_b = np.asarray(cleaned_labels) >= 1
    m_raw_s = directional_chord_metrics(raw_b, phase=1)
    m_cln_s = directional_chord_metrics(cln_b, phase=1)
    m_raw_p = directional_chord_metrics(raw_b, phase=0)
    m_cln_p = directional_chord_metrics(cln_b, phase=0)
    s_raw = float(m_raw_s["solid_anisotropy_xy_over_z"])
    s_cln = float(m_cln_s["solid_anisotropy_xy_over_z"])
    p_raw = float(m_raw_p["pore_anisotropy_xy_over_z"])
    p_cln = float(m_cln_p["pore_anisotropy_xy_over_z"])
    return {
        "solid_anisotropy_raw": s_raw,
        "solid_anisotropy_cleaned": s_cln,
        "solid_anisotropy_rel_drift": abs(s_cln - s_raw) / max(s_raw, 1e-6),
        "pore_anisotropy_raw": p_raw,
        "pore_anisotropy_cleaned": p_cln,
        "pore_anisotropy_rel_drift": abs(p_cln - p_raw) / max(p_raw, 1e-6),
    }


def segment_slice_multiphase(
    image: np.ndarray,
    delta_carbon: float = 5500.0,
    delta_coating: float | None = None,
    roi_mask: np.ndarray | None = None,
    sigma: float = 32.0,
    strip_halo_px: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Segment a 2D XCT slice into `{0: pore, 1: carbon_fiber, 2: active_coating}`.

    When `delta_coating is None`, behaves identically to 2-phase `segment_slice_calibrated`.
    Note: for 3D patch extraction, prefer `segment_volume_multiphase` / `encode_slice_multiphase_for_3d_halo`
    so halo cleanup uses an isotropic `3 x 3 x 3` structuring element across Z as well as XY.
    """
    if delta_carbon <= 0:
        raise ValueError("delta_carbon must be positive")
    if delta_coating is not None and delta_coating <= delta_carbon:
        raise ValueError("delta_coating must be strictly greater than delta_carbon")

    delta, pore_mode, pore_std = compute_pore_referenced_delta(
        image, roi_mask=roi_mask, sigma=sigma
    )
    labels = np.zeros(image.shape, dtype=np.uint8)
    labels[delta > delta_carbon] = 1
    if delta_coating is not None:
        labels[delta > delta_coating] = 2
        if strip_halo_px > 0:
            labels = strip_partial_volume_carbon_halo(
                labels,
                delta,
                delta_carbon=delta_carbon,
                delta_coating=delta_coating,
                halo_px=strip_halo_px,
            )

    if roi_mask is not None:
        labels = np.where(roi_mask, labels, 0).astype(np.uint8)
        region = labels[roi_mask]
    else:
        region = labels.ravel()

    solid_frac = float((region >= 1).mean())
    carbon_frac = float((region == 1).mean())
    coating_frac = float((region == 2).mean())
    stats = {
        "pore_mode": pore_mode,
        "pore_std": pore_std,
        "solid_fraction": solid_frac,
        "carbon_fraction": carbon_frac,
        "coating_fraction": coating_frac,
    }
    return labels, stats


def downsample_volume_rev(volume: np.ndarray, factor: int = 2) -> np.ndarray:
    """Volume-fraction-conserving, neighborhood-ranked 3D block binning for REV patches.

    Pools `(factor x factor x factor)` voxel blocks using block occupancy ranked with
    Gaussian neighborhood tie-breaking so global solid and active-coating volume
    fractions are conserved (`< 0.5%` drift) while favoring continuous fibre backbones.
    Use `audit_binning_topology_preservation` to verify percolation and connectivity
    retention on specific scans.
    """
    if factor < 1:
        raise ValueError("factor must be >= 1")
    vol = np.asarray(volume, dtype=np.uint8)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")
    if factor == 1:
        return vol.copy()

    d, h, w = vol.shape
    od, oh, ow = d // factor, h // factor, w // factor
    if min(od, oh, ow) < 1:
        raise ValueError(f"Volume shape {vol.shape} smaller than bin factor {factor}")

    cropped = vol[: od * factor, : oh * factor, : ow * factor]
    blocks = cropped.reshape(od, factor, oh, factor, ow, factor)

    solid_mask = cropped >= 1
    target_solid_frac = float(solid_mask.mean())
    n_out = od * oh * ow
    target_solid_count = int(round(target_solid_frac * n_out))

    out = np.zeros((od, oh, ow), dtype=np.uint8)
    if target_solid_count == 0:
        return out

    occ_solid = (blocks >= 1).mean(axis=(1, 3, 5)).astype(np.float32)
    # Break ties along continuous 3D fiber backbones while never activating empty blocks
    score_solid = np.where(
        occ_solid > 0.0,
        occ_solid + 1e-2 * gaussian_filter(occ_solid, sigma=0.8),
        0.0,
    )
    nonzero_solid = int(np.count_nonzero(score_solid > 0.0))
    k_solid = min(target_solid_count, nonzero_solid)
    if k_solid > 0:
        flat_scores = score_solid.ravel()
        top_idx = np.argpartition(flat_scores, -k_solid)[-k_solid:]
        out.ravel()[top_idx] = 1

    if np.any(cropped == 2):
        target_coat_frac = float((cropped == 2).mean())
        target_coat_count = int(round(target_coat_frac * n_out))
        if target_coat_count > 0:
            occ_coat = (blocks == 2).mean(axis=(1, 3, 5)).astype(np.float32)
            score_coat = np.where(
                (out == 1) & (occ_coat > 0.0),
                occ_coat + 1e-2 * gaussian_filter(occ_coat, sigma=0.8),
                0.0,
            )
            nonzero_coat = int(np.count_nonzero(score_coat > 0.0))
            k_coat = min(target_coat_count, nonzero_coat)
            if k_coat > 0:
                flat_coat = score_coat.ravel()
                coat_idx = np.argpartition(flat_coat, -k_coat)[-k_coat:]
                out.ravel()[coat_idx] = 2

    return out


def audit_binning_topology_preservation(
    raw_volume: np.ndarray,
    binned_volume: np.ndarray,
) -> dict[str, float]:
    """Audit volume-fraction drift and percolation/backbone retention after 3D block binning."""
    from porousdiff.metrics import connectivity_and_percolation

    raw = np.asarray(raw_volume, dtype=np.uint8)
    binned = np.asarray(binned_volume, dtype=np.uint8)
    c_raw = connectivity_and_percolation(raw >= 1)
    c_bin = connectivity_and_percolation(binned >= 1)
    perc_agree = float(
        int(c_raw["pore_percolates_z"] == c_bin["pore_percolates_z"])
        + int(c_raw["pore_percolates_y"] == c_bin["pore_percolates_y"])
        + int(c_raw["pore_percolates_x"] == c_bin["pore_percolates_x"])
    ) / 3.0
    return {
        "solid_fraction_abs_err": abs(float((binned >= 1).mean()) - float((raw >= 1).mean())),
        "coating_fraction_abs_err": abs(float((binned == 2).mean()) - float((raw == 2).mean())),
        "solid_connected_fraction_raw": float(c_raw["solid_connected_fraction"]),
        "solid_connected_fraction_binned": float(c_bin["solid_connected_fraction"]),
        "solid_connected_abs_drift": abs(
            float(c_bin["solid_connected_fraction"]) - float(c_raw["solid_connected_fraction"])
        ),
        "pore_percolation_agreement": perc_agree,
    }


def compute_radial_ring_score(
    image: np.ndarray,
    max_radius_fraction: float = 0.40,
    center: tuple[float, float] | None = None,
) -> float:
    """Scale-invariant concentric ring score via split-half detrended radial covariance.

    Splits the slice into disjoint upper and lower semicircles around `center`,
    removes linear radial cupping, and measures their normalized radial covariance.
    Uncorrelated fibers in opposite halves have zero expected covariance across both
    small crops (`96x96`) and full `2560x2560` XCT slices (`0.00 - 0.08`), whereas
    concentric bullseye ring seams and plunger interference bands spike (`> 0.15`).
    """
    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape
    yc, xc = center if center is not None else (h / 2.0, w / 2.0)
    r_max = int(0.5 * min(h, w) * max_radius_fraction)
    if r_max < 12:
        return 0.0

    # Subsample large slices by 2x for speed without losing ring structure
    step = 2 if min(h, w) >= 512 else 1
    sub = img[::step, ::step]
    sh, sw = sub.shape
    syc, sxc = yc / step, xc / step
    sr_max = max(12, r_max // step)

    yy, xx = np.indices((sh, sw))
    rr = np.sqrt((yy - syc) ** 2 + (xx - sxc) ** 2).astype(np.int32)
    mask = (rr >= 4) & (rr < sr_max)
    total_var = float(np.var(sub[mask]))
    if total_var < 1e-6:
        return 0.0

    top = mask & (yy < syc - 1.5)
    bot = mask & (yy > syc + 1.5)
    s_top = np.bincount(rr[top], weights=sub[top], minlength=sr_max)
    c_top = np.bincount(rr[top], minlength=sr_max)
    s_bot = np.bincount(rr[bot], weights=sub[bot], minlength=sr_max)
    c_bot = np.bincount(rr[bot], minlength=sr_max)

    valid = (c_top >= 6) & (c_bot >= 6)
    if valid.sum() < 6:
        return 0.0

    r_val = np.nonzero(valid)[0].astype(np.float32)
    r_val -= r_val.mean()
    denom = max(float(np.dot(r_val, r_val)), 1e-6)

    m_top = s_top[valid] / c_top[valid]
    m_bot = s_bot[valid] / c_bot[valid]
    m_top = m_top - m_top.mean() - (float(np.dot(r_val, m_top)) / denom) * r_val
    m_bot = m_bot - m_bot.mean() - (float(np.dot(r_val, m_bot)) / denom) * r_val

    cov = float(np.mean(m_top * m_bot))
    return float(np.clip(cov / total_var, 0.0, 1.0))


def detect_valid_z_intervals(
    ring_scores: Sequence[float],
    pore_modes: Sequence[float],
    slice_jumps: Sequence[float],
    min_interval_length: int = 96,
    max_ring_score: float = 0.15,
    jump_factor: float = 3.5,
    max_pore_mode_drift: float = 6500.0,
    seam_margin: int = 12,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Identify artifact-free Z intervals excluding bullseye seams and rig plungers.

    Returns:
        valid_mask: boolean array of shape `(num_slices,)`
        intervals: list of `(z_start, z_end)` half-open clean intervals with length >= `min_interval_length`
    """
    rings = np.asarray(ring_scores, dtype=np.float32)
    modes = np.asarray(pore_modes, dtype=np.float32)
    jumps = np.asarray(slice_jumps, dtype=np.float32)
    n = rings.size
    if not (modes.size == n and jumps.size == n):
        raise ValueError("Slice quality arrays must have equal length")

    clean_seed = rings <= max_ring_score
    ref_modes = modes[clean_seed] if clean_seed.any() else modes
    ref_jumps = jumps[clean_seed] if clean_seed.any() else jumps

    med_mode = float(np.median(ref_modes))
    med_jump = max(float(np.median(ref_jumps)), 1e-6)

    # Solid plungers/seams brighten the mode (> +max_pore_mode_drift), whereas Paganin
    # dark halos around dense compressed fibers can dip locally without being artifacts.
    bad = (
        (rings > max_ring_score)
        | (jumps > jump_factor * med_jump)
        | (modes > med_mode + max_pore_mode_drift)
        | (modes < med_mode - 2.5 * max_pore_mode_drift)
    )

    # Close narrow gaps inside multi-slice seam/plunger zones, then pad by `seam_margin`
    if bad.any():
        close_width = max(3, seam_margin)
        bad = binary_closing(bad, structure=np.ones(close_width, dtype=bool))
        if seam_margin > 0:
            pad_struct = np.ones(2 * seam_margin + 1, dtype=bool)
            bad = binary_dilation(bad, structure=pad_struct)

    valid_mask = ~bad
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for z, ok in enumerate(valid_mask):
        if ok and start is None:
            start = z
        elif not ok and start is not None:
            if z - start >= min_interval_length:
                intervals.append((start, z))
            start = None
    if start is not None and n - start >= min_interval_length:
        intervals.append((start, n))

    # Zero out valid_mask in fragments shorter than min_interval_length
    filtered_mask = np.zeros(n, dtype=bool)
    for s, e in intervals:
        filtered_mask[s:e] = True

    return filtered_mask, intervals


def split_z_intervals_with_buffer(
    intervals: Sequence[tuple[int, int]],
    patch_size: int,
    val_fraction: float = 0.2,
    buffer_slices: int | None = None,
) -> dict[str, list[tuple[int, int]]]:
    """Split clean Z intervals into spatially disjoint `train` and `val` slabs.

    Inserts an unused buffer of at least `patch_size` slices wherever a contiguous
    clean interval is partitioned between `train` and `val`, ensuring zero shared or
    immediately adjacent voxels across splits.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    buf = patch_size if buffer_slices is None else max(0, buffer_slices)

    usable = [(s, e) for s, e in intervals if (e - s) >= patch_size]
    if not usable:
        raise RuntimeError(
            f"No clean Z intervals of length >= {patch_size} available"
        )

    total_clean = sum(e - s for s, e in usable)
    target_val = max(patch_size, int(round(total_clean * val_fraction)))

    # Carve validation from the longest clean interval (or trailing clean interval if large enough)
    train_intervals: list[tuple[int, int]] = []
    val_intervals: list[tuple[int, int]] = []

    # Check if the last interval alone can serve as validation without splitting
    if len(usable) >= 2 and usable[-1][1] - usable[-1][0] >= patch_size:
        last_s, last_e = usable[-1]
        last_len = last_e - last_s
        if last_len <= max(target_val * 2, patch_size * 2):
            train_intervals.extend(usable[:-1])
            val_intervals.append((last_s, last_e))
            return {"train": train_intervals, "val": val_intervals}

    # Otherwise split the longest interval with an explicit buffer gap
    longest_idx = int(np.argmax([e - s for s, e in usable]))
    for idx, (s, e) in enumerate(usable):
        if idx != longest_idx:
            train_intervals.append((s, e))
            continue

        span = e - s
        val_len = max(patch_size, min(target_val, span - patch_size - buf))
        train_end = e - val_len - buf
        val_start = e - val_len
        if train_end - s < patch_size or e - val_start < patch_size:
            # Fallback if interval is tight: shrink buffer only if unavoidable, else error
            if span >= 2 * patch_size:
                train_end = max(s + patch_size, e - patch_size - min(buf, span - 2 * patch_size))
                val_start = e - patch_size
            else:
                raise RuntimeError(
                    f"Clean Z span ({span} slices) cannot fit disjoint train and val patches "
                    f"of size {patch_size} (need >= {2 * patch_size + buf} slices)."
                )
        train_intervals.append((s, train_end))
        val_intervals.append((val_start, e))

    return {"train": train_intervals, "val": val_intervals}


def enumerate_cylinder_xy_positions(
    shape_hw: tuple[int, int],
    patch_size: int,
    stride_xy: int,
    radius_fraction: float = 0.70,
    center: tuple[float, float] | None = None,
) -> list[tuple[int, int]]:
    """Return `(y, x)` top-left patch coordinates whose entire square lies inside the circular ROI."""
    h, w = shape_hw
    if h < patch_size or w < patch_size:
        raise ValueError(f"Slice shape {shape_hw} smaller than patch_size={patch_size}")

    yc, xc = center if center is not None else (h / 2.0, w / 2.0)
    radius_sq = (0.5 * min(h, w) * radius_fraction) ** 2

    positions: list[tuple[int, int]] = []
    for y in range(0, h - patch_size + 1, stride_xy):
        for x in range(0, w - patch_size + 1, stride_xy):
            corners = (
                (y, x),
                (y, x + patch_size - 1),
                (y + patch_size - 1, x),
                (y + patch_size - 1, x + patch_size - 1),
            )
            if all((cy - yc) ** 2 + (cx - xc) ** 2 <= radius_sq for cy, cx in corners):
                positions.append((y, x))

    return positions


def split_xy_positions_with_buffer(
    xy_positions: Sequence[tuple[int, int]],
    patch_size: int,
    val_fraction: float = 0.2,
    buffer_px: int = 0,
) -> dict[str, list[tuple[int, int]]]:
    """Partition `(y, x)` cylinder patch coordinates into strictly non-overlapping `train` and `val` sectors.

    Used automatically when a heavily compressed electrode scan is thinner than `3 * raw_window`
    in Z (where Z-slab splitting would either fail or bias `val` toward platen compaction),
    guaranteeing zero shared voxels across splits while sampling the full clean Z thickness.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    pts = list(xy_positions)
    if len(pts) < 2:
        raise RuntimeError(
            f"Need >= 2 XY patch positions to partition train/val in XY, got {len(pts)}"
        )

    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    axis = 1 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 0

    def _partition_with_gap(gap: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
        unique_coords = sorted({p[axis] for p in pts})
        best_pair: tuple[list[tuple[int, int]], list[tuple[int, int]]] | None = None
        best_err = float("inf")
        for cut in unique_coords[1:]:
            val_pts = [p for p in pts if p[axis] >= cut]
            train_pts = [p for p in pts if (p[axis] + patch_size + gap) <= cut]
            if not train_pts or not val_pts:
                continue
            frac = len(val_pts) / float(len(train_pts) + len(val_pts))
            err = abs(frac - val_fraction)
            if err < best_err:
                best_err = err
                best_pair = (train_pts, val_pts)
        return best_pair

    res = _partition_with_gap(max(0, int(buffer_px)))
    if res is None and buffer_px > 0:
        res = _partition_with_gap(0)
    if res is None:
        raise RuntimeError(
            f"XY cylinder ROI cannot accommodate two non-overlapping patches of size {patch_size} "
            f"(positions={pts}); decrease --patch-size or increase --roi-radius-fraction."
        )
    return {"train": res[0], "val": res[1]}


def build_stratified_patch_plan(
    z_intervals: Sequence[tuple[int, int]],
    xy_positions: Sequence[tuple[int, int]],
    patch_size: int,
    stride_z: int,
    max_patches: int,
    rng: np.random.Generator,
) -> list[tuple[int, list[tuple[int, int]]]]:
    """Distribute patch budget uniformly across all valid Z-windows (round-robin).

    Prevents exhausting `max_patches` inside the first 2-3 Z-windows and guarantees
    the full clean thickness of the electrode is represented.
    """
    if not xy_positions:
        raise ValueError("No valid XY positions inside circular ROI")

    z_windows: list[int] = []
    for s, e in z_intervals:
        win = list(range(s, e - patch_size + 1, stride_z))
        # Ensure the trailing edge of the interval can also be sampled if missed by stride_z
        last_valid = e - patch_size
        if last_valid >= s and (not win or win[-1] != last_valid):
            if not win or (last_valid - win[-1]) >= max(1, stride_z // 2):
                win.append(last_valid)
        z_windows.extend(win)

    if not z_windows:
        raise ValueError("No valid Z windows available")

    z_order = list(z_windows)
    rng.shuffle(z_order)

    per_z_queues: dict[int, list[tuple[int, int]]] = {}
    for z in z_order:
        xy_copy = list(xy_positions)
        rng.shuffle(xy_copy)
        per_z_queues[z] = xy_copy

    # Allocate extra candidate headroom (1.5x max_patches) in round-robin order
    # so min/max solid-fraction filters still maintain uniform Z coverage.
    target_candidates = min(
        len(z_order) * len(xy_positions),
        max(max_patches, int(max_patches * 1.5) + len(z_order)),
    )

    selected_per_z: dict[int, list[tuple[int, int]]] = {z: [] for z in z_order}
    total_planned = 0
    cursor = 0
    while total_planned < target_candidates:
        progressed = False
        for z in z_order:
            if cursor < len(per_z_queues[z]):
                selected_per_z[z].append(per_z_queues[z][cursor])
                total_planned += 1
                progressed = True
                if total_planned >= target_candidates:
                    break
        if not progressed:
            break
        cursor += 1

    # Sort Z ascending for sequential disk reads during extraction
    return [(z, selected_per_z[z]) for z in sorted(selected_per_z) if selected_per_z[z]]


def _is_repeat_or_secondary(folder_or_path: str) -> bool:
    low = folder_or_path.lower()
    return ("rep" in low) or ("virgin_2" in low) or ("sample2" in low) or ("diad" in low and "rep" in low)


def _clean_ref_indices(num_files: int) -> list[int]:
    """Select clean upper-middle Z slice indices (`20%`, `32%`, `45%`)."""
    if num_files <= 3:
        return list(range(num_files))
    raw = [int(0.20 * num_files), int(0.32 * num_files), int(0.45 * num_files)]
    return sorted({min(max(0, i), num_files - 1) for i in raw})


def _save_multiphase_preview(
    out_path: Path,
    state_name: str,
    material: str,
    raw_slice: np.ndarray,
    seg_slice: np.ndarray,
    delta_slice: np.ndarray,
    roi_mask: np.ndarray,
    delta_carbon: float,
    delta_coating: float | None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    phase_cmap = ListedColormap(["#0b0e14", "#38bdf8", "#facc15"])
    h, w = raw_slice.shape
    ch = min(h, max(96, h // 4))
    cw = min(w, max(96, w // 4))
    y0, x0 = (h - ch) // 2, (w - cw) // 2

    raw_crop = raw_slice[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
    seg_crop = seg_slice[y0 : y0 + ch, x0 : x0 + cw]
    vmin, vmax = np.percentile(raw_crop, [1.0, 99.5])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    axes[0].imshow(raw_crop, cmap="gray", vmin=vmin, vmax=max(vmax, vmin + 1.0))
    axes[0].set_title(f"{state_name} ({material})\nRaw Center Crop ({ch}x{cw})")
    axes[0].axis("off")

    axes[1].imshow(seg_crop, cmap=phase_cmap, vmin=0, vmax=2, interpolation="nearest")
    c_frac = float((seg_slice[roi_mask] == 1).mean())
    a_frac = float((seg_slice[roi_mask] == 2).mean())
    axes[1].set_title(f"Segmented (Black=Pore, Cyan=Carbon {c_frac:.3f}, Gold=Coating {a_frac:.3f})")
    axes[1].axis("off")

    roi_delta = delta_slice[roi_mask]
    lo, hi = np.percentile(roi_delta, [0.5, 99.9])
    clipped = roi_delta[(roi_delta >= lo) & (roi_delta <= hi)]
    axes[2].hist(clipped, bins=120, color="slategray", log=True, alpha=0.85)
    axes[2].axvline(delta_carbon, color="#0284c7", lw=1.8, label=f"delta_carbon={delta_carbon:.0f}")
    if delta_coating is not None:
        axes[2].axvline(delta_coating, color="#eab308", lw=1.8, label=f"delta_coating={delta_coating:.0f}")
    axes[2].set_xlabel("Pore-referenced intensity delta")
    axes[2].set_ylabel("Voxel count (log)")
    axes[2].set_title("Phase Threshold Calibration")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_z_plot(
    out_path: Path,
    state_name: str,
    solid_fractions: list[float],
    coating_fractions: list[float],
    ring_scores: list[float],
    slice_jumps: list[float],
    valid_mask: np.ndarray,
    intervals: list[tuple[int, int]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.arange(len(solid_fractions))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(z, solid_fractions, color="tab:blue", lw=1.3, label="Total solid fraction")
    if any(c > 0.0 for c in coating_fractions):
        axes[0].plot(z, coating_fractions, color="goldenrod", lw=1.2, label="Active coating fraction")
    for idx, (s, e) in enumerate(intervals):
        axes[0].axvspan(s, e - 1, color="tab:green", alpha=0.15, label="Accepted clean Z" if idx == 0 else None)
    axes[0].set_ylabel("Volume fraction")
    axes[0].set_title(f"{state_name} — Segmented Z Profile & Accepted Clean Intervals")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(z, ring_scores, color="tab:red", lw=1.2, label="Radial ring score")
    ax2_r = ax2.twinx()
    ax2_r.plot(z, slice_jumps, color="tab:orange", lw=1.0, alpha=0.75, label="|dI/dz| slice jump")
    bad_idx = np.where(~valid_mask)[0]
    if bad_idx.size:
        ax2.scatter(
            bad_idx,
            np.asarray(ring_scores)[bad_idx],
            color="black",
            s=6,
            zorder=4,
            label="Excluded artifact/plunger slices",
        )
    ax2.set_xlabel("Slice index Z")
    ax2.set_ylabel("Radial ring score")
    ax2_r.set_ylabel("Mean |dI/dz|")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def discover_scan_folders(
    drive_root: Path,
    max_depth: int = 3,
    overrides: dict[str, tuple[float, str]] | None = None,
) -> list[Path]:
    """Recursively discover XCT scan folders up to `max_depth` levels under `drive_root`."""
    candidates: list[Path] = []

    def _walk(curr: Path, depth: int) -> None:
        if depth > max_depth or not curr.is_dir():
            return
        for entry in sorted(curr.iterdir()):
            if not entry.is_dir() or entry.name.startswith(".") or entry.name in ("qa", "rec_16bit_Paganin"):
                continue
            rel_key = str(entry.relative_to(drive_root)).replace("\\", "/")
            has_tiffs = False
            try:
                resolve_tiff_directory(entry)
                has_tiffs = True
            except FileNotFoundError:
                has_tiffs = False

            if has_tiffs:
                try:
                    parse_load_with_unit(rel_key, overrides=overrides)
                    candidates.append(entry)
                    continue
                except ValueError:
                    pass
            _walk(entry, depth + 1)

    _walk(drive_root, 1)
    return candidates


def scan_tiff_stack_quality(
    files: Sequence[Path],
    resolved_state: str,
    eff_delta_carbon: float,
    delta_coating: float | None,
    roi_mask: np.ndarray,
    sigma: float,
    strip_halo_px: int,
) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    """Run Pass 1 over TIFF slices to measure phase fractions, pore modes, ring scores, and slice jumps."""
    import tifffile

    solid_fractions: list[float] = []
    coating_fractions: list[float] = []
    pore_modes: list[float] = []
    ring_scores: list[float] = []
    slice_jumps: list[float] = []
    prev_sub: np.ndarray | None = None

    for idx, path in enumerate(files, start=1):
        img = tifffile.imread(path)
        _, stats = segment_slice_multiphase(
            img,
            delta_carbon=eff_delta_carbon,
            delta_coating=delta_coating,
            roi_mask=roi_mask,
            sigma=sigma,
            strip_halo_px=strip_halo_px,
        )
        solid_fractions.append(stats["solid_fraction"])
        coating_fractions.append(stats["coating_fraction"])
        pore_modes.append(stats["pore_mode"])
        ring_scores.append(compute_radial_ring_score(img))

        curr_sub = img[::4, ::4].astype(np.float32)
        slice_jumps.append(0.0 if prev_sub is None else float(np.abs(curr_sub - prev_sub).mean()))
        prev_sub = curr_sub

        if idx % 250 == 0 or idx == len(files):
            print(f"  [{resolved_state}] Scanned {idx}/{len(files)} slices", flush=True)

    if len(slice_jumps) > 1:
        slice_jumps[0] = slice_jumps[1]
    return solid_fractions, coating_fractions, pore_modes, ring_scores, slice_jumps


def _encode_tiff_slice_for_patch(
    raw_slc: np.ndarray,
    eff_delta_carbon: float,
    delta_coating: float | None,
    roi_mask: np.ndarray,
    sigma: float,
    strip_halo_px: int,
) -> np.ndarray:
    if delta_coating is not None and strip_halo_px > 0:
        return encode_slice_multiphase_for_3d_halo(
            raw_slc,
            delta_carbon=eff_delta_carbon,
            delta_coating=delta_coating,
            roi_mask=roi_mask,
            sigma=sigma,
        )
    seg_slc, _ = segment_slice_multiphase(
        raw_slc,
        delta_carbon=eff_delta_carbon,
        delta_coating=delta_coating,
        roi_mask=roi_mask,
        sigma=sigma,
        strip_halo_px=0,
    )
    return seg_slc


def extract_split_patches_streaming(
    *,
    files: Sequence[Path],
    resolved_state: str,
    split_name: str,
    z_intervals: Sequence[tuple[int, int]],
    xy_positions: Sequence[tuple[int, int]],
    raw_window: int,
    raw_stride_z: int,
    quota: int,
    eff_delta_carbon: float,
    delta_coating: float | None,
    roi_mask: np.ndarray,
    sigma: float,
    strip_halo_px: int,
    spatial_bin: int,
    min_white: float,
    max_white: float,
    patch_dir: Path,
    rng: np.random.Generator,
) -> tuple[int, float, float]:
    """Stream, 3D-clean, bin, and save `patches.npy` for one split (`train` or `val`) using shared `rng`."""
    import tifffile

    plan = build_stratified_patch_plan(
        z_intervals=z_intervals,
        xy_positions=xy_positions,
        patch_size=raw_window,
        stride_z=raw_stride_z,
        max_patches=quota,
        rng=rng,
    )

    slice_cache: dict[int, np.ndarray] = {}
    accepted: list[np.ndarray] = []

    for z_start, xy_list in plan:
        if len(accepted) >= quota:
            break
        for k in [kz for kz in slice_cache if kz < z_start]:
            del slice_cache[k]
        for z_idx in range(z_start, z_start + raw_window):
            if z_idx not in slice_cache:
                slice_cache[z_idx] = _encode_tiff_slice_for_patch(
                    tifffile.imread(files[z_idx]),
                    eff_delta_carbon=eff_delta_carbon,
                    delta_coating=delta_coating,
                    roi_mask=roi_mask,
                    sigma=sigma,
                    strip_halo_px=strip_halo_px,
                )

        slab = np.stack([slice_cache[z_idx] for z_idx in range(z_start, z_start + raw_window)], axis=0)
        for y, x in xy_list:
            if len(accepted) >= quota:
                break
            raw_patch = np.ascontiguousarray(slab[:, y : y + raw_window, x : x + raw_window], dtype=np.uint8)
            if delta_coating is not None and strip_halo_px > 0:
                raw_patch = strip_partial_volume_carbon_halo_from_encoded(raw_patch, halo_px=strip_halo_px)
            patch = downsample_volume_rev(raw_patch, factor=spatial_bin)
            wf = float((patch >= 1).mean())
            if min_white <= wf <= max_white:
                accepted.append(patch)

    if not accepted:
        raise RuntimeError(f"[{resolved_state}] 0 {split_name} patches passed filter [{min_white}, {max_white}]")

    stacked = np.stack(accepted, axis=0)
    split_out = patch_dir / split_name
    split_out.mkdir(parents=True, exist_ok=True)
    np.save(split_out / "patches.npy", stacked)
    sf_mean = float((stacked >= 1).mean())
    coat_mean = float((stacked == 2).mean())
    print(
        f"  [{resolved_state}] {split_name}: {stacked.shape[0]} patches "
        f"(solid={sf_mean:.4f}, coating={coat_mean:.4f})",
        flush=True,
    )
    return int(stacked.shape[0]), sf_mean, coat_mean


def extract_tall_val_columns(
    *,
    files: Sequence[Path],
    resolved_state: str,
    val_intervals: Sequence[tuple[int, int]],
    val_xy: Sequence[tuple[int, int]],
    patch_size: int,
    raw_window: int,
    spatial_bin: int,
    val_quota: int,
    eff_delta_carbon: float,
    delta_coating: float | None,
    roi_mask: np.ndarray,
    sigma: float,
    strip_halo_px: int,
    min_white: float,
    max_white: float,
    patch_dir: Path,
    rng: np.random.Generator,
) -> int:
    """Extract full-clean-height validation columns (`val/tall_patches.npy`) using shared `rng`."""
    import tifffile

    if not val_intervals or not val_xy:
        return patch_size

    longest_val_iv = max(val_intervals, key=lambda iv: iv[1] - iv[0])
    val_span_raw = int(longest_val_iv[1] - longest_val_iv[0])
    cand_tall_d = min(val_span_raw // spatial_bin, 3 * patch_size)
    if cand_tall_d <= patch_size:
        return patch_size

    tall_raw_d = cand_tall_d * spatial_bin
    z0_tall = int(longest_val_iv[0]) + (val_span_raw - tall_raw_d) // 2
    val_xy_pool = list(val_xy)
    rng.shuffle(val_xy_pool)
    cand_xy = val_xy_pool[: min(len(val_xy_pool), max(val_quota, 4), 12)]
    tall_raw_cols = np.empty((len(cand_xy), tall_raw_d, raw_window, raw_window), dtype=np.uint8)

    for z_rel, z_idx in enumerate(range(z0_tall, z0_tall + tall_raw_d)):
        enc_slc = _encode_tiff_slice_for_patch(
            tifffile.imread(files[z_idx]),
            eff_delta_carbon=eff_delta_carbon,
            delta_coating=delta_coating,
            roi_mask=roi_mask,
            sigma=sigma,
            strip_halo_px=strip_halo_px,
        )
        for c_idx, (y, x) in enumerate(cand_xy):
            tall_raw_cols[c_idx, z_rel] = enc_slc[y : y + raw_window, x : x + raw_window]

    tall_accepted: list[np.ndarray] = []
    for c_idx in range(len(cand_xy)):
        if len(tall_accepted) >= min(val_quota, 8):
            break
        raw_col = tall_raw_cols[c_idx]
        if delta_coating is not None and strip_halo_px > 0:
            raw_col = strip_partial_volume_carbon_halo_from_encoded(raw_col, halo_px=strip_halo_px)
        tall_col = downsample_volume_rev(raw_col, factor=spatial_bin)
        wf_t = float((tall_col >= 1).mean())
        if min_white <= wf_t <= max_white:
            tall_accepted.append(tall_col)

    if not tall_accepted:
        return patch_size

    tall_stacked = np.stack(tall_accepted, axis=0)
    np.save(patch_dir / "val" / "tall_patches.npy", tall_stacked)
    print(
        f"  [{resolved_state}] val tall_patches: {tall_stacked.shape[0]} columns "
        f"of shape {tuple(tall_stacked.shape[1:])} (mirror-free baseline source)",
        flush=True,
    )
    return int(tall_stacked.shape[1])


def _resolve_spatial_train_val_splits(
    *,
    resolved_state: str,
    split_mode: str,
    usable_z: list[tuple[int, int]],
    xy_positions: list[tuple[int, int]],
    raw_window: int,
    val_fraction: float,
) -> tuple[dict[str, list[tuple[int, int]]], dict[str, list[tuple[int, int]]], str]:
    max_single_z_span = max(e - s for s, e in usable_z)
    if split_mode == "xy":
        split_xy = split_xy_positions_with_buffer(xy_positions, patch_size=raw_window, val_fraction=val_fraction)
        return {"train": list(usable_z), "val": list(usable_z)}, split_xy, "xy"
    if split_mode == "z":
        split_iv = split_z_intervals_with_buffer(
            usable_z, patch_size=raw_window, val_fraction=val_fraction, buffer_slices=raw_window
        )
        return split_iv, {"train": list(xy_positions), "val": list(xy_positions)}, "z"
    if max_single_z_span < 3 * raw_window and len(usable_z) < 2:
        try:
            split_xy = split_xy_positions_with_buffer(xy_positions, patch_size=raw_window, val_fraction=val_fraction)
            print(
                f"  [{resolved_state}] Clean Z span ({max_single_z_span} slices < {3 * raw_window}) is thin; "
                "switching to buffered XY-sector train/val split across full Z thickness.",
                flush=True,
            )
            return {"train": list(usable_z), "val": list(usable_z)}, split_xy, "xy"
        except RuntimeError:
            pass
    split_iv = split_z_intervals_with_buffer(
        usable_z, patch_size=raw_window, val_fraction=val_fraction, buffer_slices=raw_window
    )
    return split_iv, {"train": list(xy_positions), "val": list(xy_positions)}, "z"


def stream_bundle_single_scan(
    scan_dir: Path,
    output_dir: Path,
    state_name: str | None = None,
    version: str = "carbon_calibrated_v1",
    material: str = "auto",
    num_phases: int = 2,
    auto_multiphase: bool = False,
    auto_calibrate_carbon: bool = False,
    delta_threshold: float = 5500.0,
    delta_coating_threshold: float = 0.0,
    precalibrated_thresholds: tuple[float, float | None] | None = None,
    load_overrides: dict[str, tuple[float, str]] | None = None,
    sigma: float = 32.0,
    roi_radius_fraction: float = 0.70,
    patch_size: int = 96,
    spatial_bin: int = 1,
    stride_xy: int = 96,
    stride_z: int = 32,
    max_patches: int = 1200,
    min_white: float = 0.005,
    max_white: float = 0.90,
    val_fraction: float = 0.2,
    min_interval_length: int = 96,
    max_ring_score: float = 0.15,
    seam_margin: int = 12,
    calibration: CalibrationMetadata | None = None,
    strip_halo_px: int = 1,
    split_mode: str = "auto",
    preview_only: bool = False,
    resume: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Segment one raw XCT TIFF folder in streaming fashion into train/val 3D patch arrays."""
    import tifffile

    if split_mode not in ("auto", "z", "xy"):
        raise ValueError(f"split_mode must be 'auto', 'z', or 'xy', got {split_mode!r}")
    calib = calibration or CalibrationMetadata(spatial_bin=spatial_bin)
    resolved_material = infer_material_name(scan_dir) if material == "auto" else material
    resolved_state = state_name or make_collision_safe_state_name(
        scan_dir, material=resolved_material, beamline=calib.beamline
    )
    load_val, load_unit = parse_load_with_unit(str(scan_dir), overrides=load_overrides)
    stress_kpa = calib.resolve_stress_kpa(load_val, unit=load_unit)
    load_mv = (
        load_val
        if load_unit == "mv_per_v"
        else ((stress_kpa / calib.kpa_per_mvv) if (stress_kpa is not None and calib.kpa_per_mvv) else load_val)
    )

    use_three_phase = (num_phases == 3) or (auto_multiphase and resolved_material != "virgin_carbon")
    eff_num_phases = 3 if (use_three_phase and resolved_material != "virgin_carbon") else 2

    patch_dir = output_dir / f"{resolved_state}_binary_patches{patch_size}_{version}"
    qa_dir = patch_dir / "qa"
    report_path = qa_dir / "segmentation_report.json"

    if (
        resume
        and not preview_only
        and (patch_dir / "train" / "patches.npy").is_file()
        and (patch_dir / "val" / "patches.npy").is_file()
        and report_path.is_file()
    ):
        print(f"[{resolved_state}] Resuming: reusing existing patches in {patch_dir.name}", flush=True)
        return dict(json.loads(report_path.read_text()))

    tiff_dir = resolve_tiff_directory(scan_dir)
    files = sorted(list(tiff_dir.glob("*.tif")) + list(tiff_dir.glob("*.tiff")))
    raw_window = patch_size * max(1, spatial_bin)
    min_required_slices = raw_window if split_mode in ("auto", "xy") else 2 * raw_window
    if not preview_only and len(files) < min_required_slices:
        raise RuntimeError(f"[{resolved_state}] Need >= {min_required_slices} slices in {tiff_dir}, found {len(files)}")

    with tifffile.TiffFile(files[0]) as first_tif:
        shape_hw = tuple(first_tif.pages[0].shape)
        dtype = first_tif.pages[0].dtype

    roi_mask = make_circular_mask(shape_hw, radius_fraction=roi_radius_fraction)
    if precalibrated_thresholds is not None:
        eff_delta_carbon, delta_coating = precalibrated_thresholds
    else:
        ref_slices = [tifffile.imread(files[i]) for i in _clean_ref_indices(len(files))]
        if eff_num_phases == 3:
            eff_delta_carbon, auto_coat = calibrate_multiphase_thresholds(
                ref_slices,
                roi_mask=roi_mask,
                sigma=sigma,
                fixed_delta_carbon=None if auto_calibrate_carbon else delta_threshold,
            )
            delta_coating = float(delta_coating_threshold) if delta_coating_threshold > eff_delta_carbon else auto_coat
        else:
            eff_delta_carbon = (
                calibrate_delta_threshold(ref_slices, roi_mask=roi_mask, sigma=sigma)
                if auto_calibrate_carbon
                else float(delta_threshold)
            )
            delta_coating = None

    qa_dir.mkdir(parents=True, exist_ok=True)
    mid_idx = int(0.35 * len(files)) if len(files) >= 16 else (len(files) // 2)
    mid_raw = tifffile.imread(files[mid_idx])
    mid_delta, _, _ = compute_pore_referenced_delta(mid_raw, roi_mask=roi_mask, sigma=sigma)
    mid_seg, mid_stats = segment_slice_multiphase(
        mid_raw,
        delta_carbon=eff_delta_carbon,
        delta_coating=delta_coating,
        roi_mask=roi_mask,
        sigma=sigma,
        strip_halo_px=strip_halo_px,
    )
    _save_multiphase_preview(
        out_path=qa_dir / "multiphase_overlay_diagnostic.png",
        state_name=resolved_state,
        material=resolved_material,
        raw_slice=mid_raw,
        seg_slice=mid_seg,
        delta_slice=mid_delta,
        roi_mask=roi_mask,
        delta_carbon=eff_delta_carbon,
        delta_coating=delta_coating,
    )

    if preview_only:
        preview_info: dict[str, object] = {
            "state": resolved_state,
            "material": resolved_material,
            "beamline": calib.beamline,
            "load_mv_per_v": load_mv,
            "load_raw_value": load_val,
            "load_unit": load_unit,
            "stress_kpa": stress_kpa,
            "effective_voxel_size_um": calib.effective_voxel_size_um,
            "num_phases": eff_num_phases,
            "delta_carbon": eff_delta_carbon,
            "delta_coating": delta_coating,
            "strip_halo_px": int(strip_halo_px),
            "mid_slice_stats": mid_stats,
            "preview_figure": str(qa_dir / "multiphase_overlay_diagnostic.png"),
        }
        (qa_dir / "preview_summary.json").write_text(json.dumps(preview_info, indent=2))
        print(f"[{resolved_state}] Saved preview -> {qa_dir / 'multiphase_overlay_diagnostic.png'}", flush=True)
        return preview_info

    raw_stride_xy = stride_xy * max(1, spatial_bin)
    raw_stride_z = stride_z * max(1, spatial_bin)
    xy_positions = enumerate_cylinder_xy_positions(
        shape_hw=shape_hw,
        patch_size=raw_window,
        stride_xy=raw_stride_xy,
        radius_fraction=roi_radius_fraction,
    )
    if not xy_positions:
        raise RuntimeError(f"[{resolved_state}] No valid {raw_window}^2 XY positions inside ROI")

    print(
        f"[{resolved_state}] Pass 1/2: scanning {len(files)} slices "
        f"(material={resolved_material}, phases={eff_num_phases}, load={load_val:.4f} {load_unit})...",
        flush=True,
    )
    solid_fractions, coating_fractions, pore_modes, ring_scores, slice_jumps = scan_tiff_stack_quality(
        files=files,
        resolved_state=resolved_state,
        eff_delta_carbon=eff_delta_carbon,
        delta_coating=delta_coating,
        roi_mask=roi_mask,
        sigma=sigma,
        strip_halo_px=strip_halo_px,
    )

    eff_min_interval = max(min_interval_length, raw_window)
    valid_mask, valid_intervals = detect_valid_z_intervals(
        ring_scores=ring_scores,
        pore_modes=pore_modes,
        slice_jumps=slice_jumps,
        min_interval_length=eff_min_interval,
        max_ring_score=max_ring_score,
        seam_margin=seam_margin,
    )
    usable_z = [(s, e) for s, e in valid_intervals if (e - s) >= raw_window]
    if not usable_z:
        raise RuntimeError(f"[{resolved_state}] No clean Z intervals of length >= {raw_window} available")

    split_intervals, split_xy, effective_split_mode = _resolve_spatial_train_val_splits(
        resolved_state=resolved_state,
        split_mode=split_mode,
        usable_z=usable_z,
        xy_positions=xy_positions,
        raw_window=raw_window,
        val_fraction=val_fraction,
    )

    _save_z_plot(
        out_path=qa_dir / "z_quality_diagnostic.png",
        state_name=resolved_state,
        solid_fractions=solid_fractions,
        coating_fractions=coating_fractions,
        ring_scores=ring_scores,
        slice_jumps=slice_jumps,
        valid_mask=valid_mask,
        intervals=valid_intervals,
    )

    # Single sequential RNG stream across train -> val -> tall_patches
    rng = np.random.default_rng(seed)
    val_quota = max(1, int(round(max_patches * val_fraction)))
    quotas = {"train": max_patches - val_quota, "val": val_quota}
    split_counts: dict[str, int] = {}
    split_sf_means: dict[str, float] = {}
    split_coat_means: dict[str, float] = {}

    print(f"[{resolved_state}] Pass 2/2: streaming clean 3D patches -> {patch_dir.name}", flush=True)
    for split_name in ("train", "val"):
        cnt, sf_mu, cf_mu = extract_split_patches_streaming(
            files=files,
            resolved_state=resolved_state,
            split_name=split_name,
            z_intervals=split_intervals[split_name],
            xy_positions=split_xy[split_name],
            raw_window=raw_window,
            raw_stride_z=raw_stride_z,
            quota=quotas[split_name],
            eff_delta_carbon=eff_delta_carbon,
            delta_coating=delta_coating,
            roi_mask=roi_mask,
            sigma=sigma,
            strip_halo_px=strip_halo_px,
            spatial_bin=spatial_bin,
            min_white=min_white,
            max_white=max_white,
            patch_dir=patch_dir,
            rng=rng,
        )
        split_counts[split_name] = cnt
        split_sf_means[split_name] = sf_mu
        split_coat_means[split_name] = cf_mu

    val_tall_depth = extract_tall_val_columns(
        files=files,
        resolved_state=resolved_state,
        val_intervals=split_intervals["val"],
        val_xy=split_xy["val"],
        patch_size=patch_size,
        raw_window=raw_window,
        spatial_bin=spatial_bin,
        val_quota=val_quota,
        eff_delta_carbon=eff_delta_carbon,
        delta_coating=delta_coating,
        roi_mask=roi_mask,
        sigma=sigma,
        strip_halo_px=strip_halo_px,
        min_white=min_white,
        max_white=max_white,
        patch_dir=patch_dir,
        rng=rng,
    )

    sf_arr = np.asarray(solid_fractions, dtype=np.float64)
    cf_arr = np.asarray(coating_fractions, dtype=np.float64)
    clean_sf = sf_arr[valid_mask] if valid_mask.any() else sf_arr
    clean_cf = cf_arr[valid_mask] if valid_mask.any() else cf_arr
    clean_slices = int(valid_mask.sum())

    summary: dict[str, object] = {
        "state": resolved_state,
        "material": resolved_material,
        "beamline": calib.beamline,
        "source_folder": str(scan_dir),
        "patch_dir_name": patch_dir.name,
        "load_mv_per_v": load_mv,
        "load_raw_value": load_val,
        "load_unit": load_unit,
        "stress_kpa": stress_kpa,
        "strain_z": calib.estimate_strain_z(clean_slices),
        "voxel_size_um": calib.voxel_size_um,
        "spatial_bin": spatial_bin,
        "effective_voxel_size_um": calib.effective_voxel_size_um,
        "num_phases": eff_num_phases,
        "delta_carbon": eff_delta_carbon,
        "delta_coating": delta_coating,
        "strip_halo_px": int(strip_halo_px),
        "split_mode_used": effective_split_mode,
        "val_tall_depth": int(val_tall_depth),
        "is_repeat_or_secondary": _is_repeat_or_secondary(resolved_state),
        "version": version,
        "patch_size": patch_size,
        "input_dtype": str(dtype),
        "slice_shape_hw": list(shape_hw),
        "slices_total": len(files),
        "slices_valid_clean": clean_slices,
        "valid_z_intervals": [[int(s), int(e)] for s, e in valid_intervals],
        "split_z_intervals": {k: [[int(s), int(e)] for s, e in v] for k, v in split_intervals.items()},
        "clean_solid_fraction_mean": float(clean_sf.mean()),
        "clean_coating_fraction_mean": float(clean_cf.mean()),
        "train_patches": split_counts["train"],
        "val_patches": split_counts["val"],
        "train_solid_fraction_mean": split_sf_means["train"],
        "val_solid_fraction_mean": split_sf_means["val"],
        "train_coating_fraction_mean": split_coat_means["train"],
        "val_coating_fraction_mean": split_coat_means["val"],
    }
    report_path.write_text(json.dumps(summary, indent=2))
    (qa_dir / "valid_slices.json").write_text(
        json.dumps(
            {
                "dataset": resolved_state,
                "material": resolved_material,
                "load_mv_per_v": load_mv,
                "stress_kpa": stress_kpa,
                "total_slices": len(files),
                "valid_slice_count": clean_slices,
                "valid_z_intervals": [[int(s), int(e)] for s, e in valid_intervals],
            },
            indent=2,
        )
    )
    return summary


def _calibrate_group_thresholds(
    ref_scan_dir: Path,
    eff_num_phases: int,
    auto_calibrate_carbon: bool,
    delta_threshold: float,
    delta_coating_threshold: float,
    roi_radius_fraction: float,
    sigma: float,
) -> tuple[float, float | None]:
    """Calibrate one shared `(delta_carbon, delta_coating)` pair on a group's lowest-load scan."""
    import tifffile

    tiff_dir = resolve_tiff_directory(ref_scan_dir)
    files = sorted(list(tiff_dir.glob("*.tif")) + list(tiff_dir.glob("*.tiff")))
    with tifffile.TiffFile(files[0]) as first_tif:
        shape_hw = tuple(first_tif.pages[0].shape)
    roi_mask = make_circular_mask(shape_hw, radius_fraction=roi_radius_fraction)
    ref_slices = [tifffile.imread(files[i]) for i in _clean_ref_indices(len(files))]

    if eff_num_phases == 3:
        d_carb, auto_coat = calibrate_multiphase_thresholds(
            ref_slices,
            roi_mask=roi_mask,
            sigma=sigma,
            fixed_delta_carbon=None if auto_calibrate_carbon else delta_threshold,
        )
        d_coat = float(delta_coating_threshold) if delta_coating_threshold > d_carb else auto_coat
        return float(d_carb), float(d_coat)

    d_carb = (
        calibrate_delta_threshold(ref_slices, roi_mask=roi_mask, sigma=sigma)
        if auto_calibrate_carbon
        else float(delta_threshold)
    )
    return float(d_carb), None


def build_dataset_bundle(
    drive_root: Path,
    output_dir: Path,
    datasets: list[str] | None = None,
    version: str = "carbon_calibrated_v1",
    material: str = "auto",
    num_phases: int = 2,
    auto_multiphase: bool = False,
    auto_calibrate_carbon: bool = False,
    delta_threshold: float = 5500.0,
    delta_coating_threshold: float = 0.0,
    loads_csv: Path | None = None,
    sigma: float = 32.0,
    roi_radius_fraction: float = 0.70,
    patch_size: int = 96,
    spatial_bin: int = 1,
    stride_xy: int = 96,
    stride_z: int = 32,
    max_patches: int = 1200,
    min_interval_length: int = 96,
    seam_margin: int = 12,
    voxel_size_um: float = 1.0,
    kpa_per_mvv: float | None = None,
    punch_diameter_mm: float | None = None,
    beamline: str = "primary",
    strip_halo_px: int = 1,
    split_mode: str = "auto",
    preview_only: bool = False,
    append: bool = False,
    resume: bool = False,
    make_zip: bool = True,
) -> Path:
    """Discover, calibrate, segment, and bundle an XCT compression series into `bundle_manifest.json`."""
    import zipfile

    overrides = load_overrides_table(loads_csv) if loads_csv is not None else None
    scan_dirs = (
        [drive_root / d for d in datasets]
        if datasets
        else discover_scan_folders(drive_root, overrides=overrides)
    )
    if not scan_dirs:
        raise FileNotFoundError(f"No XCT scan folders discovered under {drive_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing_scans_by_state: dict[str, dict[str, object]] = {}
    manifest_path = output_dir / "bundle_manifest.json"
    if append and not preview_only and manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text())
        for prev_sc in prev_manifest.get("scans", []):
            existing_scans_by_state[str(prev_sc["state"])] = dict(prev_sc)

    seen_names: set[str] = set()
    planned: list[tuple[Path, str, str, float, str]] = []
    for s_dir in scan_dirs:
        try:
            rel_key = str(s_dir.relative_to(drive_root)).replace("\\", "/")
        except ValueError:
            rel_key = str(s_dir)
        res_mat = infer_material_name(rel_key) if material == "auto" else material
        st_name = make_collision_safe_state_name(
            s_dir, material=res_mat, beamline=beamline, existing_names=seen_names
        )
        seen_names.add(st_name)
        lv, lu = parse_load_with_unit(rel_key, overrides=overrides)
        planned.append((s_dir, st_name, res_mat, float(lv), lu))

    planned.sort(key=lambda item: (item[2], item[3]))

    group_thresholds: dict[tuple[str, str], tuple[float, float | None]] = {}
    for s_dir, _, res_mat, _, _ in planned:
        grp_key = (res_mat, beamline)
        if grp_key in group_thresholds:
            continue
        use_3p = (num_phases == 3) or (auto_multiphase and res_mat != "virgin_carbon")
        eff_nph = 3 if (use_3p and res_mat != "virgin_carbon") else 2
        group_thresholds[grp_key] = _calibrate_group_thresholds(
            ref_scan_dir=s_dir,
            eff_num_phases=eff_nph,
            auto_calibrate_carbon=auto_calibrate_carbon,
            delta_threshold=delta_threshold,
            delta_coating_threshold=delta_coating_threshold,
            roi_radius_fraction=roi_radius_fraction,
            sigma=sigma,
        )

    ref_thickness_by_group: dict[tuple[str, str], int] = {}
    new_summaries: list[dict[str, object]] = []

    for s_dir, st_name, res_mat, _, _ in planned:
        grp_key = (res_mat, beamline)
        calib = CalibrationMetadata(
            voxel_size_um=voxel_size_um,
            spatial_bin=spatial_bin,
            kpa_per_mvv=kpa_per_mvv,
            punch_diameter_mm=punch_diameter_mm,
            reference_thickness_slices=ref_thickness_by_group.get(grp_key),
            beamline=beamline,
        )
        summary = stream_bundle_single_scan(
            scan_dir=s_dir,
            output_dir=output_dir,
            state_name=st_name,
            version=version,
            material=res_mat,
            num_phases=num_phases,
            auto_multiphase=auto_multiphase,
            auto_calibrate_carbon=auto_calibrate_carbon,
            delta_threshold=delta_threshold,
            delta_coating_threshold=delta_coating_threshold,
            precalibrated_thresholds=group_thresholds[grp_key],
            load_overrides=overrides,
            sigma=sigma,
            roi_radius_fraction=roi_radius_fraction,
            patch_size=patch_size,
            spatial_bin=spatial_bin,
            stride_xy=stride_xy,
            stride_z=stride_z,
            max_patches=max_patches,
            min_interval_length=min_interval_length,
            seam_margin=seam_margin,
            calibration=calib,
            strip_halo_px=strip_halo_px,
            split_mode=split_mode,
            preview_only=preview_only,
            resume=resume,
        )
        if not preview_only and grp_key not in ref_thickness_by_group:
            raw_clean = summary["slices_valid_clean"]
            ref_thickness_by_group[grp_key] = int(raw_clean) if isinstance(raw_clean, (int, float, str)) else 0
            summary["strain_z"] = 0.0
            qa_rep = output_dir / str(summary["patch_dir_name"]) / "qa" / "segmentation_report.json"
            if qa_rep.is_file():
                qa_rep.write_text(json.dumps(summary, indent=2))
        new_summaries.append(summary)

    if preview_only:
        preview_manifest = output_dir / "preview_manifest.json"
        preview_manifest.write_text(json.dumps({"previews": new_summaries}, indent=2))
        return preview_manifest

    for summary in new_summaries:
        existing_scans_by_state[str(summary["state"])] = summary
    scan_summaries = list(existing_scans_by_state.values())

    primary_states: dict[str, float] = {}
    repeat_states: dict[str, float] = {}
    by_material: dict[str, dict[str, float]] = {}
    for summary in scan_summaries:
        st_k = str(summary["state"])
        mat_k = str(summary["material"])
        raw_mv = summary["load_mv_per_v"]
        mv = float(raw_mv) if isinstance(raw_mv, (int, float, str)) else 0.0
        if bool(summary["is_repeat_or_secondary"]):
            repeat_states[st_k] = mv
        else:
            primary_states[st_k] = mv
            by_material.setdefault(mat_k, {})[st_k] = mv

    (output_dir / "primary_states.json").write_text(
        json.dumps(dict(sorted(primary_states.items(), key=lambda kv: kv[1])), indent=2)
    )

    manifest = {
        "version": version,
        "patch_size": patch_size,
        "spatial_bin": spatial_bin,
        "voxel_size_um": voxel_size_um,
        "effective_voxel_size_um": float(voxel_size_um * max(1, spatial_bin)),
        "kpa_per_mvv": kpa_per_mvv,
        "punch_diameter_mm": punch_diameter_mm,
        "beamline": beamline,
        "delta_threshold": delta_threshold,
        "strip_halo_px": int(strip_halo_px),
        "split_mode": split_mode,
        "primary_states": dict(sorted(primary_states.items(), key=lambda kv: kv[1])),
        "states_by_material": {
            m: dict(sorted(d.items(), key=lambda kv: kv[1])) for m, d in sorted(by_material.items())
        },
        "repeat_and_secondary_states": dict(sorted(repeat_states.items(), key=lambda kv: kv[1])),
        "scans": scan_summaries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    if make_zip:
        zip_path = output_dir.parent / f"{output_dir.name}.zip"
        print(f"Compressing bundle -> {zip_path} ...", flush=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for file_path in sorted(output_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(output_dir))
        size_mb = zip_path.stat().st_size / (1024**2)
        print(f"Bundle ready: {zip_path} ({size_mb:.1f} MiB)", flush=True)
        return zip_path

    return manifest_path
