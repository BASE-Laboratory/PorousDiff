# PorousDiff

**Compression-conditioned 3D diffusion modelling of porous battery electrodes from synchrotron X-ray computed tomography (XCT).**

Developed by [BASE Laboratory](https://github.com/BASE-Laboratory) on Isambard-AI NVIDIA GH200 Grace Hopper systems (`brics.u6uc`).  
**Maintainer:** James Le Houx ([BASE Laboratory](https://github.com/BASE-Laboratory))

---

## Plain-English Overview

PorousDiff trains a conditional 3D denoising diffusion model to generate segmented porous electrode microstructures (`0 = pore`, `1 = carbon fibre`, `2 = active coating`) as a continuous function of mechanical compressive stress (`kPa`) or load (`mV/V`). It also supports virtual compression of a real low-load 3D scan (`eulerian_ddim` and mass-conserving `lagrangian_slab`) and couples generated volumes directly to [`OpenImpala v5.2.0`](https://github.com/BASE-Laboratory/OpenImpala) steady-state PDE transport solvers via [`basecoat v0.3.0`](https://github.com/BASE-Laboratory/basecoat) calibrated `Volume` / OME-Zarr v0.4 stores.

- **Data:** Synchrotron XCT in-situ compression series (`n = 1` physical specimen punch compressed sequentially per series) across **Virgin Carbon Felt**, **$\text{TiO}_2$-coated Carbon Felt Anodes**, and **Copper Hexacyanoferrate (CuHCF) Coated Cathodes** at Diamond Light Source I12, plus an independent cross-resolution repeat specimen with co-registered X-ray diffraction at **Diamond K11 DIAD** (used as an external test check). Because each compression series tracks a single punch (`n = 1`), bootstrap intervals quantify within-specimen spatial and realization variability rather than inter-specimen manufacturing variance.
- **Current Status (`v0.5.3`):** All preprocessing, conditioning, leakage-guard, stereology, `OpenImpala v5.2.0` PDE, and CPU single-patch overfit checks pass in CI. No conditional GPU training has been run since Experiment 13 (`96³` unconditional binary); whether the conditional model generates realistic felt at held-out interior loads on real synchrotron stacks will be decided first by the 20-minute GH200 throughput probe (`slurm/benchmark_carbon_conditional_96.slurm`) and strict **Gate 1** Virgin Carbon Felt leave-one-out check (`slurm/run_v06_staged_campaign.slurm`).

---

## Core Scientific & Engineering Design (`v0.5.3`)

### 1. Calibrated Multi-Phase XCT Segmentation & 3D Halo Cleanup
- Masks air outside the circular electrode punch (`radius_fraction = 0.70`), subtracts pore-mode-clamped background (`sigma = 32`), applies a single shared lowest-load physical threshold per `(material, beamline)`, and gates out compression plungers and mid-stack bullseye ring seams (`valid_slices.json`).
- Strips Paganin/PSF partial-volume "carbon rind" blur shells at `0–2` pore–coating interfaces using an isotropic 3D `3 × 3 × 3` structuring element (`strip_partial_volume_carbon_halo`), audited via `audit_halo_anisotropy_preservation`.
- Extracts full-clean-height validation columns (`val/tall_patches.npy`) so numerical Z-compression baselines require zero mirror-tiling reflection, and checks in-plane `X` vs `Y` chord isotropy and Z compaction gradients in Gate 0 (`audit_bundle_readiness.py`).

### 2. Smooth Continuous Conditioning, Symmetries & Step-Budgeted Training
- **Zero-Terminal-SNR `v`-prediction & hierarchical 2-channel encoding:** Represents `{0: pore, 1: carbon, 2: coating}` as `[c_solid, c_coating]` in `{-1, +1}` with factored `load_only` classifier-free guidance and `cond_mask`-gated $\hat{x}_0$ sharpness/support/loading penalties.
- **Smooth low-frequency scalar conditioning (`fourier_max_period = 1.5` or `smooth_mlp`):** Avoids high-frequency sinusoidal memorization across sparse (`3–5`) discrete compression loads (and avoids $\cos(\pm\pi) = -1$ endpoint aliasing), injecting the condition via MONAI ResBlock additive time-embedding bias plus spatial input channels (with optional normalized vertical coordinate channel `--use-z-coord-channel`).
- **Anisotropy-aware symmetries:** Defaults `allow_z_flip = False` to preserve plunger-to-base compaction gradients, and supports `--no-xy-rot90` (`D_2(XY)` 180° + X/Y flips) when Gate 0 detects machine-direction `X ≠ Y` chord anisotropy.
- **Fixed optimizer-step budget & mid-epoch preemption:** Trains to `--max-train-steps` with linear warmup + cosine LR decay so arms with different scan counts receive identical gradient updates and predictable GPU hours. Handles Slurm `SIGUSR1` / `SIGTERM` (`#SBATCH --signal=B:USR1@600`) by saving step-exact `latest.pth` and pickle-free `ema_weights.safetensors` mid-epoch, prioritizing sample-validated (`best_sample.pth`) and EMA (`latest.pth`) checkpoints over single-timestep denoising loss (`best_val.pth`).

### 3. Stereology, Connectivity Conventions & Coupled `OpenImpala v5.2.0` Transport
- **Primary Marching-Cubes SSA (`ssa_*_mc`) + Cauchy–Crofton Parity (`ssa_*_cc`):** Computes boundary-clipped 3D marching-cubes surface areas (including exact 3-phase binary inclusion–exclusion for `0–2`, `0–1`, and `1–2` interfaces) as the primary stereological estimate on anisotropic felt, while retaining `2/3` Cauchy–Crofton (`ssa_*_cc`) for direct `OpenImpala` parity and reporting `ssa_mc_over_cc_ratio`.
- **Explicit Connectivity Convention:** Uses **6-connected face-adjacent solid percolation** (`solid_connected_fraction` / `solid_connected_fraction_6`) as primary to match 7-point face-flux finite-difference PDE solvers in `OpenImpala`, while also reporting 26-connected vertex/edge connectivity (`solid_connected_fraction_26`) and Euclidean geodesic tortuosities.
- **Strict Gate 1, All-Interior LOO & Newman ASR Sensitivity:** Benchmarks blind `PorousDiff` against `noop_uncompressed`, blind zero-leakage `affine_z_squash_pchip`, and oracle `affine_z_squash` / `pillar_pore_deletion`, rendering side-by-side XY/XZ/YZ orthoslices and auditing tiled `>96³` MultiDiffusion slabs directly against real `val/tall_patches.npy` columns. Reports optimal clamping pressure $\sigma^*$ across kinetic/transport regimes (`NEWMAN_REGIMES`) and contact-resistance assumptions (`heuristic_pinch`, `constant`, `zero`).

---

## Repository Structure

```text
PorousDiff/
├── porousdiff/                  # Layer 2: Conditional 3D diffusion, stereology & basecoat I/O
│   ├── __init__.py
│   ├── io.py                    # Calibrated basecoat v0.3.0 Volume / VolumeSet OME-Zarr & TIFF I/O
│   ├── preprocessing.py         # Circular ROI, 2/3-phase segmentation, 3D halo cleanup, 2x binning, kPa calibration
│   ├── baselines.py             # Numerical compression baselines: affine Z-rescaling & pillar pore-deletion
│   ├── data.py                  # Hierarchical {0,1,2} <-> [-1,1]^2 encoding, checkpoint resolution, D2/D4 symmetries
│   ├── models.py                # Zero-SNR schedule, smooth low-freq conditioning, 3D UNet, EMA & safetensors I/O
│   ├── losses.py                # Conditional-masked x0_hat loss (Min-SNR, 3D gradients, support, mass loading)
│   ├── virtual_compression.py   # Symmetric-CFG Eulerian DDIM & Lagrangian slab compression + >96^3 MultiDiffusion
│   └── metrics.py               # Marching-cubes & Cauchy-Crofton SSA, EASA, TPB, Euler chi_V, EDT, 6/26 connectivity
├── porousdiff_workflows/        # Layer 4: Coupled OpenImpala v5.2.0 PDE, K11 DIAD XRD & Newman ASR workflows
│   ├── __init__.py
│   ├── transport_and_xrd.py     # Calibrated VolumeProtocol OpenImpala v5.2.0 bridge, REV study & DIAD XRD correlation
│   └── optimization.py          # 1D Newman-Tobias ASR sensitivity (marching-cubes EASA, contact & regime sweeps)
├── scripts/
│   ├── preprocessing/
│   │   ├── prepare_local_drive_bundle.py   # Multi-electrode stream-bundler + 3D halo cleanup + tall baseline columns
│   │   ├── segment_carbon_xct.py
│   │   └── extract_carbon_3d_patches.py
│   ├── training/
│   │   └── train_carbon_conditional_96.py  # Step-budgeted training, cosine LR, mid-epoch USR1 checkpoint & safetensors
│   └── evaluation/
│       ├── audit_bundle_readiness.py       # Gate 0 pre-flight checker (units, XY isotropy, Z gradient, MC/CC SSA)
│       ├── sample_carbon_conditional_96.py # Conditional DDIM & >96^3 MultiDiffusion sampling + OME-Zarr/TIFF export
│       ├── virtual_compress_scan.py        # Eulerian DDIM & Lagrangian slab virtual compression (--export-ome-zarr)
│       ├── evaluate_carbon_physics.py
│       ├── evaluate_beamtime_multiplier.py # Strict Gate 1, blind PCHIP baseline, orthoslices, tall REV audit & LOO plots
│       ├── parse_openimpala_suite.py
│       └── optimize_clamping_pressure.py   # Newman ASR & FoM sensitivity across OpenImpala v5.2.0 & dense sweeps
├── slurm/                       # Parameterized Isambard-AI GH200 Slurm jobs (probe, staged Gates 0-3 & LOO)
├── legacy/                      # Archived v0.1-v0.3 unconditional/binary scripts & Slurm jobs
├── tests/                       # Modular pytest suite (1-patch CPU overfit, preemption, stereology, OpenImpala v5.2.0)
├── experiments.md               # Chronological experimental log (Exps 1-18)
├── AGENTS.md                    # Layer 2 / Layer 4 ecosystem boundary rules (-> basecoat/ECOSYSTEM.md)
├── pyproject.toml
├── environment.yml
└── requirements-isambard.txt
```

---

## Quickstart & Staged GH200 Workflow

### 1. Environment Setup (Isambard-AI GH200 or Linux Workstation)

```bash
export POROUSDIFF_ROOT="/path/to/porousdiff_workspace"   # e.g. /projects/brics.u6uc/$USER on Isambard-AI
cd "$POROUSDIFF_ROOT/code/PorousDiff"
source "$POROUSDIFF_ROOT/.venv/bin/activate"
pip install --no-build-isolation --no-deps -e .
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v
```

### 2. Local Drive Bundling (Workstation / Spyder)

```bash
# 1. Quick 3-phase threshold preview on 1 scan per material:
python scripts/preprocessing/prepare_local_drive_bundle.py \
    --drive-root "D:/dry_samples" \
    --output-dir "D:/porousdiff_upload_bundle" \
    --datasets tio2_sample_folder cuhcf_sample_folder \
    --auto-multiphase --preview-only

# 2. Full calibrated multi-electrode bundle (3D halo cleanup + tall baseline columns):
python scripts/preprocessing/prepare_local_drive_bundle.py \
    --drive-root "D:/dry_samples" \
    --output-dir "D:/porousdiff_upload_bundle" \
    --auto-multiphase --spatial-bin 2 \
    --voxel-size-um 1.6 --kpa-per-mvv 8500 \
    --beamline "DLS_I12" --resume --zip
```

### 3. Pre-Flight GH200 Sequence (Throughput Probe $\rightarrow$ Gate 0 $\rightarrow$ Gate 1 $\rightarrow$ Interior LOO $\rightarrow$ Gates 2–3)

```bash
# Step 0: 20-minute GH200 step-throughput & peak-memory probe (writes throughput_summary.json):
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",MANIFEST="$POROUSDIFF_ROOT/data/multi_electrode/bundle_manifest.json" \
    slurm/benchmark_carbon_conditional_96.slurm

# Step 1: Gate 0 CPU bundle audit (checks units, zero Z-overlap, XY chord isotropy, Z compaction gradient & MC/CC SSA):
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="gate0" slurm/run_v06_staged_campaign.slurm

# Step 2: Gate 1 Virgin Felt LOO + CFG w in {1.0, 1.25, 1.5, 2.0} sweep + strict Go/No-Go assertions & orthoslices:
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="gate1",MAX_TRAIN_STEPS=15000 \
    slurm/run_v06_staged_campaign.slurm

# Step 3: Leave-One-Out across EVERY interior Virgin Felt load (writes loo_summary.json & loo_predicted_vs_real.png):
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="loo_virgin",MAX_TRAIN_STEPS=15000 \
    slurm/run_v06_staged_campaign.slurm

# Step 4: Gate 2 (3-Arm Sparse vs. Few-Shot vs. Oracle at matched step budget) & Gate 3 (OpenImpala v5.2.0 + Newman ASR):
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="gate2",MAX_TRAIN_STEPS=15000 slurm/run_v06_staged_campaign.slurm
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="gate3" slurm/run_v06_staged_campaign.slurm
```

---

## Experimental & Pipeline Progression

Full chronological notes live in [`experiments.md`](experiments.md):

| Stage | Formulation | Patch Size | Real $\phi_s$ | Generated $\phi_s$ | Status & Diagnostic Takeaway |
|---|---|---:|---:|---:|---|
| Exp 1–5 | 3D Conv Autoencoder (MSE + LPIPS) | `64³` | — | — | Completed — reconstructs global envelope; smooths fine pores |
| Exp 6–11 | Grayscale 3D DDPM (`epsilon`, std linear) | `64³` | — | — | Completed — blurry boundaries & horizontal banding |
| Exp 12 | Unconditional Binary DDPM (`epsilon`, std schedule) | `64³` | `0.1318` | `0.3948` | Completed — non-zero terminal SNR shifts sparse binary mean ~3× toward `0.50` |
| Exp 13 | Unconditional Binary DDPM (`epsilon`, std schedule) | `96³` | `0.0984` | `0.2806` | Completed — last GPU run; motivated calibrated ROI segmentation & Zero-SNR `v`-pred |
| Exp 14–16 (`v0.4`) | Multi-Electrode 3-Phase Conditional DDPM (`v`-pred + Zero-SNR) | `96³` (`2×` binned) | Virgin + $\text{TiO}_2$ + CuHCF + DIAD | CPU/synthetic verified | Fixed raw-scan ROI/Otsu/ring bugs, added leakage guards & tall baseline columns |
| Exp 17 (`v0.5.2`) | `basecoat v0.3.0` OME-Zarr + Layer 4 `OpenImpala` PDE + Lagrangian Slab | `96³` & `>96³` | Multi-electrode | CPU/synthetic verified | Calibrated `VolumeProtocol` SI coupling, Euler/EDT/$W_1$ metrics & Lagrangian slab |
| **Exp 18 (`v0.5.3`)** | **Smooth Conditioning, Marching-Cubes SSA, 3D Halo, Step Budget & Strict Gate 1** | **`96³` & `>96³`** | **Multi-electrode** | **Pending GH200 Probe + Gate 1** | **Pinned `OpenImpala v5.2.0` / `MONAI 1.6.2`, `USR1` mid-epoch checkpointing, 1-patch CPU overfit & blind PCHIP Gate 1** |

---

## Acknowledgements & License

Developed within [BASE Laboratory](https://github.com/BASE-Laboratory), with experiments performed on Isambard-AI NVIDIA GH200 computing resources (`brics.u6uc`). Licensed under BSD-3-Clause (see [`LICENSE`](LICENSE)).