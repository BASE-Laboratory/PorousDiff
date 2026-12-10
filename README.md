# PorousDiff

Conditional 3D denoising diffusion models for porous battery electrodes under mechanical compression, trained on synchrotron X-ray computed tomography (XCT).

Developed by [BASE Laboratory](https://github.com/BASE-Laboratory) on Isambard-AI NVIDIA GH200 systems (`brics.u6uc`).  
New to the current layout or coming from the MSc archive on `main`? Start with **[`docs/guide.md`](docs/guide.md)**.

---

## What This Does

PorousDiff learns how a porous electrode's 3D phase structure (`0 = pore`, `1 = carbon fibre`, `2 = active coating`) changes with compressive stress (`kPa`) or load-cell reading (`mV/V`). Given scans at a few discrete compression steps, it can:

1. Generate `96³` (or larger tiled) 3D microstructures at unseen intermediate loads (`scripts/train.py`, `scripts/sample.py`).
2. Virtually compress a real low-load 3D scan to higher loads via DDIM (`scripts/compress_scan.py`).
3. Compare generated volumes against real held-out validation patches and numerical Z-compression baselines (`scripts/evaluate.py`), export calibrated OME-Zarr v0.4 stores via [`basecoat v0.3.0`](https://github.com/BASE-Laboratory/basecoat), and pass them into [`OpenImpala v5.2.0`](https://github.com/BASE-Laboratory/OpenImpala) steady-state PDE transport solvers and a 1D Newman electrode resistance sweep (`scripts/clamping_sweep.py`).

## Data

- **Diamond Light Source I12:** In-situ compression series on **Virgin Carbon Felt**, **$\text{TiO}_2$-coated Carbon Felt Anodes**, and **CuHCF-coated Carbon Felt Cathodes**. Each series compresses a single physical specimen punch (`n = 1` per material) sequentially across 3–5 loads, so bootstrap intervals over patches and realisations measure within-specimen spatial variability only.
- **Diamond Light Source K11 DIAD:** An independent specimen compressed with co-registered X-ray diffraction, used as an external cross-resolution check (`porousdiff_workflows/xrd.py`).

## Current Status (`v0.5.3`)

All preprocessing, conditioning, split-isolation, stereology, `OpenImpala v5.2.0` PDE, and single-patch CPU overfit tests pass in CI (`60` tests). No conditional GPU training has been run since Experiment 13 (`96³` unconditional binary). Next steps on Isambard-AI GH200 are:

1. Run the 20-minute throughput and memory probe (`slurm/probe_throughput.slurm`).
2. Run **Gate 1** (`STAGE=gate1` in `slurm/run_campaign.slurm`) on 2-phase Virgin Carbon Felt, where generated volumes at a held-out interior load must beat both the uncompressed scan (`noop_uncompressed`) and interpolated affine Z-squashing (`affine_z_squash_pchip`) on $S_2(r)$ RMSE while matching relative solid fraction, XY/Z chord anisotropy, and through-plane tortuosity $\tau_Z$.
3. Only after Gate 1 passes, run leave-one-out across every interior Virgin Felt load (`STAGE=loo`) and the 3-arm coated-electrode comparison (`STAGE=arms` and `STAGE=transport`).

---

## Layout

```text
PorousDiff/
├── docs/guide.md                # Collaborator guide & mapping from the MSc scripts
├── porousdiff/                  # Layer 2 core library (depends only on basecoat + PyTorch/MONAI/SciPy)
│   ├── io.py                    # basecoat v0.3.0 Volume / OME-Zarr v0.4 & TIFF I/O
│   ├── preprocessing.py         # Circular punch mask, 2/3-phase thresholding, 3D halo cleanup, patch streaming
│   ├── data.py                  # ScanSpec, {0,1,2} <-> [-1,1] phase encoding, patch datasets & symmetries
│   ├── models.py                # Zero-SNR schedule, low-frequency load embedders, 3D UNet, EMA & safetensors
│   ├── losses.py                # Min-SNR velocity loss + optional x0_hat interface/support/loading penalties
│   ├── training.py              # Step-budgeted training loop, cosine LR, mid-epoch SIGUSR1 save & validation
│   ├── baselines.py             # Numerical Z-compression baselines (affine Z-squash & pillar pore deletion)
│   ├── virtual_compression.py   # DDIM virtual compression, mass-conserving Lagrangian slab & 3D tiling
│   └── metrics.py               # Marching-cubes & Cauchy-Crofton SSA, chords, S2(r), Euler chi_V, EDT, tortuosity
├── porousdiff_workflows/        # Layer 4 coupled workflows (OpenImpala v5.2.0, XRD & Newman ASR)
│   ├── evaluation.py            # Dataset checks, sampling, virtual-compression runner, Gate 1 & LOO reports
│   ├── transport.py             # OpenImpala v5.2.0 in-process PDE solves, batch scripts & REV checks
│   ├── xrd.py                   # K11 DIAD XRD microstrain correlation & partial correlation given phi_s
│   └── clamping.py              # 1D Newman-Tobias ASR clamping sweep across kinetic/transport/contact regimes
├── scripts/                     # Thin command-line entrypoints (60-150 lines each)
│   ├── prepare_dataset.py       # Raw XCT TIFF folders -> train/val 3D patches + bundle_manifest.json
│   ├── check_dataset.py         # CPU dataset check (units, split isolation, XY chord symmetry, MC vs CC SSA)
│   ├── train.py                 # Conditional 3D diffusion training
│   ├── sample.py                # Conditional DDIM/DDPM sampling & optional >96^3 tiling
│   ├── evaluate.py              # Held-out evaluation against real XCT & baselines (+ OpenImpala / LOO helpers)
│   ├── compress_scan.py         # Virtual compression of a real low-load 3D scan
│   └── clamping_sweep.py        # Newman ASR & Figure-of-Merit sweep across clamping pressure
├── slurm/                       # Isambard-AI GH200 Slurm batch scripts
│   ├── smoke_test.slurm         # 8-step GPU smoke check
│   ├── probe_throughput.slurm   # 20-minute GH200 step-time & peak-VRAM probe
│   ├── train.slurm              # Single training run with SIGUSR1 mid-epoch checkpointing
│   ├── sample.slurm             # Sampling + held-out evaluation job
│   └── run_campaign.slurm       # Staged runner (STAGE = check | gate1 | loo | arms | transport | all)
├── legacy/                      # Archived MSc (v0.1-v0.3) and two-step (v0.2) scripts & Slurm jobs
├── tests/                       # Pytest suite including golden SHA-256 & v0.5.3 checkpoint parity checks
├── experiments.md               # Chronological experiment notes (Experiments 1-18)
└── AGENTS.md                    # Branch governance & basecoat Layer 2 / Layer 4 rules
```

---

## Setup

```bash
export POROUSDIFF_ROOT="/path/to/workspace"   # e.g. /projects/brics.u6uc/$USER on Isambard-AI
cd "$POROUSDIFF_ROOT/code/PorousDiff"
source "$POROUSDIFF_ROOT/.venv/bin/activate"
pip install --no-build-isolation --no-deps -e .
pytest -v
```

## Running It

```bash
# 1. Segment raw XCT TIFF stacks into train/val 3D patch arrays and bundle_manifest.json:
python scripts/prepare_dataset.py \
    --drive-root "/path/to/raw_xct_scans" \
    --output-dir "$POROUSDIFF_ROOT/data/multi_electrode" \
    --auto-multiphase --spatial-bin 2 \
    --voxel-size-um 1.6 --kpa-per-mvv 8500 --beamline "DLS_I12" --resume

# 2. Run the CPU dataset check before spending GPU hours:
python scripts/check_dataset.py --manifest-json "$POROUSDIFF_ROOT/data/multi_electrode/bundle_manifest.json"

# 3. Measure GH200 throughput (20 min), then run Virgin Felt Gate 1 and interior leave-one-out:
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT" slurm/probe_throughput.slurm
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="gate1" slurm/run_campaign.slurm
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="loo"   slurm/run_campaign.slurm

# 4. After Gate 1 passes, run the 3-arm coated comparison and OpenImpala + Newman ASR evaluation:
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="arms"      slurm/run_campaign.slurm
sbatch --export=ALL,POROUSDIFF_ROOT="$POROUSDIFF_ROOT",STAGE="transport" slurm/run_campaign.slurm
```

---

## Licence

Developed within [BASE Laboratory](https://github.com/BASE-Laboratory) using Isambard-AI GH200 resources (`brics.u6uc`). Released under BSD-3-Clause ([`LICENSE`](LICENSE)).