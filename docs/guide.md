# Collaborator Guide: From the MSc Prototype to `v0.5`

This short guide explains how the current repository maps onto Asif Ali's original MSc prototype (`main`, Experiments 1–13), why five specific changes were made after Experiment 13, and what you can safely ignore while validating the model on Virgin Carbon Felt.

---

## 1. Mapping from the MSc Scripts

The core workflow is still four steps: segment and cut 3D patches, train a 3D UNet, sample 3D volumes, and compare them against real scans.

| Original MSc script (`legacy/scripts/`) | Current CLI script (`scripts/`) | Library code it calls | What changed |
|---|---|---|---|
| `make_patches64.py` / `create_binary_patches.py` | `scripts/prepare_dataset.py` | `porousdiff/preprocessing.py` | Streams raw XCT TIFF stacks directly into `train/patches.npy`, `val/patches.npy`, and `bundle_manifest.json` without writing intermediate TIFF folders |
| `train_diffusion.py` / `train_binary_diffusion_96.py` | `scripts/train.py` | `porousdiff/training.py`, `porousdiff/models.py` | Conditions the 3D UNet on mechanical load or stress (`kPa`), trains to a fixed step budget with cosine learning-rate decay, and saves `latest.pth` + `ema_weights.safetensors` |
| `sample_diffusion.py` / `sample_binary_diffusion_96.py` | `scripts/sample.py` | `porousdiff_workflows/evaluation.py` | Samples `96³` volumes at any requested load (including held-out interior loads) using DDIM |
| *(manual notebook checks)* | `scripts/evaluate.py` | `porousdiff_workflows/evaluation.py`, `porousdiff/metrics.py` | Compares generated volumes against real held-out validation patches and simple Z-compression baselines (`solid_fraction`, surface area, chord lengths, $S_2(r)$, tortuosity, and XY/XZ/YZ slice panels) |

Three extra scripts sit alongside the core four and are only needed later:

- `scripts/check_dataset.py` — quick CPU check on `bundle_manifest.json` (units, patch shapes, X/Y chord symmetry, Z compaction trend).
- `scripts/compress_scan.py` — takes a real low-load 3D scan and virtually compresses it to higher loads via DDIM.
- `scripts/clamping_sweep.py` — runs a 1D Newman porous-electrode resistance sweep across clamping pressure once `OpenImpala` transport numbers are available.

---

## 2. The Five Core Fixes After Experiment 13

In Experiment 13 (`96³` unconditional binary DDPM), training ran cleanly on the GH200 GPU, but generated samples had ~28% solid fraction instead of the real ~9.8% and fibres broke into disconnected fragments. Inspecting the raw `2160 × 2560 × 2560` synchrotron TIFF stacks showed five concrete causes:

1. **Masking air outside the circular punch (`make_circular_mask`):**  
   The cylindrical felt punch sits inside a square `2560 × 2560` reconstruction surrounded by grey air (~30,000 counts). Unmasked square grids extracted empty air corners as training patches. Patch centres are now restricted inside the circular punch (`radius_fraction = 0.70`).
2. **One shared threshold anchored to the pore peak (`segment_slice`, `calibrate_multiphase_thresholds`):**  
   Running Otsu slice-by-slice after percentile clipping inverted sparse low-load slices (`0.008 mV/V`, ~5% solid) into ~80% false solid noise and hid the real compression trend. Subtracting a smooth background clamped to the pore histogram peak (`sigma = 32`) and applying one shared threshold across the load series restores monotonic solid fraction with load (`~5.4% → ~23.5% → ~33.8%`).
3. **Dropping plunger slices and stitch rings, with buffered `train`/`val` splits (`detect_valid_z_intervals`):**  
   At high compression the metal plunger enters the bottom of the scan, and mid-stack detector stitch rings appear as bright bullseyes. Those Z ranges are detected and excluded automatically, and `train` and `val` Z intervals are separated by at least one full patch height (`96` slices) so overlapping cubes never leak into validation.
4. **Zero-Terminal-SNR `v`-prediction (`_enforce_zero_terminal_snr`):**  
   Standard linear beta schedules leave a small amount of signal at the final noise step `t = T - 1`. During training the network sees that non-zero mean, but at sampling time we start from zero-mean Gaussian noise, shifting sparse porous media (~10% solid) upward toward 50% solid. Rescaling the schedule to exact zero SNR at `t = T - 1` with `v`-prediction removes that bias.
5. **Smooth load conditioning in every ResBlock (`ContinuousScalarLoadEmbedder`):**  
   Passing a single conditioning token `[B, 1, 32]` into cross-attention forces `softmax([s]) = 1` identically, giving zero gradient to the attention queries and keys. High-frequency Fourier features (`16π`) on only 3–5 discrete loads also let the network memorise each training load separately instead of interpolating smoothly between them. Conditioning now uses low-frequency features (`max_period = 1.5`) added to the ResBlock time embedding at every UNet level, plus spatial input channels carrying the normalised load.

---

## 3. What to Ignore Until Virgin Felt Gate 1 Passes

No conditional GPU run has been executed since Experiment 13. Until the model generates realistic 2-phase Virgin Carbon Felt at a held-out interior load (**Gate 1** in `slurm/run_campaign.slurm`), you can ignore everything built for the later multi-electrode stages:

- **Focus first on:** 2-phase Virgin Carbon Felt (`num_phases = 2`), `scripts/prepare_dataset.py`, `scripts/check_dataset.py`, `scripts/train.py`, `scripts/sample.py`, `scripts/evaluate.py`, `slurm/probe_throughput.slurm`, and `STAGE=gate1` / `STAGE=loo` in `slurm/run_campaign.slurm`.
- **Leave for later:**
  - 3-phase coated electrodes (`TiO2` anode and `CuHCF` cathode, Channel 1 coating encoding, and 3D partial-volume halo stripping).
  - Virtual compression of an existing scan (`porousdiff/virtual_compression.py`, `scripts/compress_scan.py`).
  - `>96³` MultiDiffusion volume stitching (`--tiled-shape`).
  - Coupled `OpenImpala` continuum PDE solves (`porousdiff_workflows/transport.py`, `--run-openimpala`).
  - 1D Newman area-specific resistance sweeps (`porousdiff_workflows/clamping.py`, `scripts/clamping_sweep.py`) and K11 DIAD X-ray diffraction correlation (`porousdiff_workflows/xrd.py`).

---

## 4. Where to Start Reading the Code

If you want to understand how the model works end-to-end in half an hour, read these five files in order:

1. [`porousdiff/models.py`](../porousdiff/models.py) — zero-SNR noise schedule, low-frequency load embedders, `ContinuousLoadConditionedUNet`, EMA weights, and `.safetensors` export.
2. [`porousdiff/data.py`](../porousdiff/data.py) — `ScanSpec`, `{0, 1, 2} ↔ [-1, 1]` phase encoding, `LoadConditionedPatchDataset`, and flip/rotation augmentations.
3. [`porousdiff/training.py`](../porousdiff/training.py) — step-budgeted training loop, cosine warmup/decay, mid-epoch Slurm `SIGUSR1` checkpointing, and sample-based validation.
4. [`scripts/train.py`](../scripts/train.py) & [`scripts/evaluate.py`](../scripts/evaluate.py) — command-line flags (~140 lines each).
5. [`porousdiff/metrics.py`](../porousdiff/metrics.py) — solid fraction, marching-cubes and Cauchy–Crofton surface area, chord lengths, $S_2(r)$, connectivity, and geodesic tortuosity.
