## Experiment 1:
- 3D autoencoder baseline
- GH200 GPU
- 100 patches
- 5 epochs
- MSE loss
- Upsample + Conv3D decoder
- Loss decreased successfully
- Reconstruction captures global morphology but remains blurry
- Reconstruction captures large-scale morphology and intensity distribution
- Fine-grained microstructural details remain blurred
- Low MSE loss does not necessarily correspond to high perceptual fidelity
- Possible causes: shallow architecture, limited epochs, MSE smoothing effects
- Final training loss: 0.000804

## Experiment 2:
- Increased training duration from 5 epochs to 25 epochs
- Same 3D autoencoder baseline architecture
- GH200 GPU
- 100 patches
- MSE reconstruction loss
- Upsample + Conv3D decoder
- Training loss decreased significantly over epochs
- Final MSE loss reached very low values (~0.0008)
- Reconstruction remained blurry despite lower numerical loss
- Global morphology captured successfully
- Fine-grained microstructural details remain blurred
- Low MSE loss does not necessarily correspond to high perceptual fidelity
- Possible causes: shallow architecture, limited dataset size, MSE smoothing effects
- Demonstrated limitation of pixel-wise reconstruction objective

## Experiment 3:
- Increased raw dataset from 100 TIFF slices to 500 TIFF slices
- Generated 700 3D patches of size 64×64×64
- GH200 GPU
- 25 epochs
- MSE reconstruction loss
- Upsample + Conv3D decoder

Results:
- Training completed on larger patch dataset
- Loss curve and reconstruction figure saved
- Checkpoint saved

Observation:
- Compare reconstruction sharpness and loss behaviour against Experiment 2


## Experiment 4:
- Added LPIPS perceptual loss to baseline 3D autoencoder
- Combined loss function:
  Total Loss = MSE + 0.1 × LPIPS
- LPIPS applied slice-wise on middle 2D slices extracted from 3D volumes
- Grayscale slices converted to 3-channel format for LPIPS compatibility
- Dataset size: 700 patches generated from 500 TIFF slices
- Training epochs: 25
- GPU: NVIDIA GH200 120GB
- Decoder: Upsample + Conv3D architecture
- MSE loss continued decreasing steadily
- LPIPS loss decreased from ~0.21 to ~0.04
- Reconstruction quality improved noticeably compared to pure MSE training
- Fine structural textures and local morphology became more visible
- Reconstruction still slightly smooth but preserves significantly more microstructural detail
- Demonstrates perceptual-loss-based improvement over standard reconstruction objective
- Final losses:
    - Total Loss ≈ 0.00449
    - MSE Loss ≈ 0.00053
    - LPIPS Loss ≈ 0.03968

## Experiment 5:
- Increased dataset from 700 patches to 1200 patches
- Generated from 800 TIFF slices
- 3D autoencoder with deeper encoder-decoder architecture
- Combined MSE + LPIPS perceptual loss
- GH200 GPU training
- 25 epochs
- Reconstruction quality improved noticeably compared to earlier experiments
- Fine-grained textures and structural patterns are better preserved
- LPIPS loss decreased from ~0.20 to ~0.03 during training
- Reconstruction remains slightly blurry but captures morphology more accurately
- Larger dataset improved generalization and perceptual fidelity
- Final losses:
    - Total Loss ≈ 0.006
    - MSE ≈ 0.0007
    - LPIPS ≈ 0.056

## Experiment 5: MONAI 3D Diffusion Baseline

Status: setup test successful

- Loaded 1200 patches from data/processed/patches64
- Patch shape: 64×64×64
- CUDA available on GH200
- MONAI DiffusionModelUNet forward pass successful on real patch

Next:
- Add DataLoader
- Add DDPM noise scheduler
- Train model to predict noise

## Experiment 6: 3D DDPM baseline — 1 epoch test

Status: successful

- Dataset: 1200 real 64³ patches
- Model: MONAI DiffusionModelUNet
- GPU: NVIDIA GH200 120GB
- Batch size: 1
- Epochs: 1
- Average loss: 0.051106
- Checkpoint saved: results/diffusion_checkpoints/ddpm_3d_epoch1.pth

Next:
- Generate sample volumes from the checkpoint
- Save middle slices as PNG
- Then train for more epochs

## Experiment 7: 3D DDPM baseline — 25 epoch 

Status: successful

Configuration:
- Model: MONAI DiffusionModelUNet
- Dataset: 1200 real 64³ patches
- Batch size: 1
- Epochs: 25
- GPU: NVIDIA GH200 120GB

Results:
- Generated slices evolved beyond random noise
- Strong horizontal and anisotropic texture patterns emerged
- Model learned coarse spatial continuity across the volume
- Dark porous regions began appearing consistently

Observations:
- Generated outputs remained highly blurry
- Structures were dominated by low-frequency smooth textures
- Pore boundaries were not sharply defined
- Outputs resembled coarse learned texture fields rather than realistic porous microstructures

Interpretation:
The experiment demonstrated that the DDPM successfully learned early structural statistics of the porous dataset after 25 epochs, though realistic microstructure morphology had not yet emerged.

Outputs:
- Generated samples saved in:
  results/diffusion_samples/

- Checkpoint saved in:
  results/diffusion_checkpoints/

Next:
- Extend training to 50+ epochs
- Generate multiple samples for diversity analysis
- Improve normalization and model capacity
- Compare generated slices with real microstructure patches

## Experiment 8: 3D DDPM baseline — 50 epoch 

Status: successful

Configuration:
- Model: MONAI DiffusionModelUNet
- Dataset: 1200 real 64³ patches
- Batch size: 1
- Epochs: 50
- GPU: NVIDIA GH200 120GB

Results:
- Average loss decreased significantly during training
- Generated samples no longer resemble pure noise
- Spatial continuity and porous texture patterns emerged
- Samples show diversity without obvious mode collapse
- Early anisotropic/horizontal structures observed

Current limitations:
- Generated slices remain blurry
- Weak pore boundary definition
- Low-frequency smooth textures dominate
- Realistic porous connectivity not yet fully learned

Outputs:
- Checkpoint saved in:
  results/diffusion_checkpoints/

- Generated samples saved in:
  results/diffusion_samples/

Next steps:
- Train for 100 epochs
- Generate 20 samples
- Compare generated slices with real slices
- Evaluate porosity and structural realism
- Improve normalization and architecture if needed

## Experiment 9: 3D DDPM - 100 Epochs

Dataset:
- TiO2 patches
- ~1200 patches
- 64x64x64

Model:
- DiffusionModelUNet
- channels=(32,64,128)
- attention=(False,False,True)

Training:
- 100 epochs
- LR = 1e-4
- MSE loss

Results:
- Average final loss ≈ 0.0022
- Generated 20 samples

Observations:
- Samples exhibit realistic porous texture.
- Clear pore/solid contrast observed.
- Diversity improved compared to 25 and 50 epochs.
- Persistent horizontal streaking/banding visible in multiple generated samples.
- Possible causes:
  - dataset anisotropy
  - patch extraction orientation
  - limited training dataset size
  - model capacity limitations

Next Steps:
- Compare generated slices with original slices.
- Scale training to multiple materials.
- Investigate streaking artifacts reported in diffusion literature.


## Experiment 10: Improved 3D DDPM Architecture

Objective:

- Investigate whether modifying the 3D DDPM architecture reduces the horizontal streaking artifacts observed in the baseline TiO₂ DDPM outputs.

Initial Architecture Attempt:

- A larger DDPM architecture was first tested using increased channel width and additional attention:

```python
num_channels = (64, 128, 256)
attention_levels = (False, True, True)
num_res_blocks = 2
````

- This configuration failed due to CUDA out-of-memory on the NVIDIA GH200 GPU.
- The failure indicates that 3D diffusion models with high channel widths and attention layers are memory-intensive, even on high-memory accelerators.

Final Tested Architecture:

- To reduce memory cost, the original channel widths were retained.
- Network depth was increased by changing `num_res_blocks` from 1 to 2.
- Patch size remained 64×64×64.
- Dataset size remained approximately 1200 TiO₂ patches.
- Diffusion schedule, optimizer, learning rate, and training duration were kept the same as the baseline model.

Model Configuration:

```python
num_channels = (32, 64, 128)
attention_levels = (False, False, True)
num_res_blocks = 2
```

Training Results:

- Training completed successfully for 100 epochs.
- Final average loss: 0.001562.
- Checkpoints were saved every 10 epochs.
- Generated 20 synthetic samples for qualitative evaluation.

Observations:

- Horizontal streaking artifacts remained visible in the generated samples.
- Generated structures appeared smoother and blurrier than the baseline DDPM outputs.
- Increasing residual depth alone did not improve the reproduction of elongated TiO₂ particle morphology.
- The generated samples appeared to capture low-frequency intensity bands rather than fine microstructural geometry.
- The result suggests that model depth alone is not the primary factor causing the artifact.

Conclusion:

- Increasing `num_res_blocks` from 1 to 2 was insufficient to reduce horizontal streaking.
- A larger channel-width model with additional attention was not feasible due to GPU memory limitations.
- These results suggest that the main bottleneck may be related to patch size, dataset diversity, preprocessing strategy, or the training data itself rather than only network depth.
- Future experiments will focus on training separate and combined TiO₂ datasets, followed by multi-material training to investigate whether increased data diversity reduces the artifact.


## Experiment 11: Baseline DDPM on Op026mVV

Objective:

- Evaluate whether a different TiO₂ tomography dataset exhibits the same generation artifacts observed in Op001mVV.

Dataset:

- Op026mVV TiO₂
- 800 TIFF slices
- ~1200 patches
- Patch size: 64×64×64

Model:

- Baseline DDPM
- num_channels=(32,64,128)
- num_res_blocks=1
- 100 epochs

Training Results:

- Final average loss ≈ 0.0028
- Stable convergence throughout training
- Checkpoints saved every 10 epochs

Observations:

- Horizontal streaking artifacts were reduced compared with Op001.
- Generated samples appeared more isotropic and blob-like.
- Fine microstructural details remained absent.
- Samples remained blurry and lacked clear particle boundaries.

Conclusion:

- Dataset characteristics appear to influence generated morphology.
- Artifact reduction was achieved without architectural changes.
- Results suggest data diversity may have greater impact than increasing network depth.

## Experiment 12: Binary 3D DDPM on Op001mVV — 64³

**Status:** Completed — preliminary physical evaluation

### Objective
Investigate whether binary segmentation improves 3D diffusion generation compared with the earlier grayscale experiments.

### Dataset and preprocessing
- Material: TiO₂ (Op001mVV)
- Input: 800 XCT TIFF slices
- Background correction: Gaussian filtering (sigma = 30)
- Intensity normalization: percentile clipping (1st–99th)
- Segmentation: Otsu thresholding
- Binary convention: 1 = solid, 0 = pore
- Patch size: 64 × 64 × 64
- Training patches: 960
- Validation patches: 240

### Model and training
- Architecture: MONAI DiffusionModelUNet
- Channels: (32, 64, 128)
- Attention levels: (False, False, True)
- Residual blocks: 1
- Diffusion timesteps: 1000
- Optimizer: AdamW
- Learning rate: 0.0001
- Batch size: 1
- Training epochs: 100

### Results
- Final training loss: 0.004893
- Final validation loss: 0.003762
- Generated samples evaluated: 10
- Mean real training-patch solid fraction: 0.1318
- Mean generated solid fraction: 0.3948

### Observations
- The model completed 100 epochs and generated binary 3D volumes.
- Generated samples substantially overestimated the solid fraction.
- Preliminary morphological comparisons indicated differences in spatial structure and connectivity.
- Low noise-prediction loss did not guarantee physically representative microstructures.

### Conclusion
Binary segmentation enabled a more direct comparison of pore and solid phases, but the generated volumes did not reproduce the training solid-fraction distribution.

Physical fidelity remains insufficient for claiming realistic digital twins.


## Experiment 13: Binary 3D DDPM on Op001mVV — 96³

**Status:** Completed — preliminary physical evaluation

### Objective
Investigate whether increasing patch size from 64³ to 96³ improves the fidelity of binary 3D microstructure generation.

### Dataset
- Material: TiO₂ (Op001mVV)
- Input: 800 segmented XCT TIFF slices
- Patch size: 96 × 96 × 96
- Training patches: 960
- Validation patches: 240
- Binary convention: 1 = solid, 0 = pore

### Model and training
- Architecture: MONAI DiffusionModelUNet
- Channels: (32, 64, 128)
- Attention levels: (False, False, True)
- Residual blocks: 1
- Diffusion timesteps: 1000
- Optimizer: AdamW
- Learning rate: 0.0001
- Batch size: 1
- Training epochs: 100
- GPU: NVIDIA GH200

### Results
- Final training loss: 0.003370
- Final validation loss: 0.003983
- Training duration: approximately 9 hours 46 minutes
- Generated samples evaluated: 10
- Mean real training-patch solid fraction: 0.0984
- Mean generated solid fraction: 0.2806
- Generated solid-fraction range: 0.0438–0.8830

### Observations
- Training and inference completed successfully.
- Generated solid fractions varied substantially across samples.
- Some generated samples had solid fractions close to the training mean.
- Real-versus-generated orthogonal views nevertheless showed notable morphological differences, including fragmented solid structures.
- Larger patch size alone did not resolve physical-fidelity limitations.

### Limitations
- Only 10 generated volumes were evaluated.
- The 64³ and 96³ training datasets had different solid-fraction distributions, limiting direct comparison.
- Full 3D connectivity, spatial-correlation and tortuosity validation remain incomplete.
- Segmentation quality requires further validation against the original XCT data.

### Conclusion
Increasing patch size to 96³ was computationally feasible on the GH200 but did not consistently reproduce the physical characteristics of the training microstructures.

Future work will investigate compression-conditioned generation using CuCHF datasets with three experimentally measured load-cell conditions.


## Experiment 14: Raw XCT Inspection & Load-Conditioned 3D DDPM (`v0.2`)

**Status:** Implemented and tested on CPU (`feature/paper-ready-conditional`). No GPU training run yet.

### Findings on the Raw Carbon-Felt Scans (`2160 × 2560 × 2560` `uint16` Paganin)
Inspecting the raw synchrotron compression stacks (`crbon_virgin_1_0p008mVV` through `0p053mVV`) explained why Experiments 12–13 overestimated solid fraction (~28–39% vs ~10% real) and fragmented fibres:
1. **Compression axis:** `Z` (slice index `0..2159`) is the vertical plunger axis; `XY` is the felt sheet plane.
2. **Exterior air around the circular punch:** The cylindrical felt punch (`R ≈ 950 px` around `(1280, 1280)`) sits inside a square `2560 × 2560` image surrounded by grey air (~30,000 counts). Unmasked square grids extracted empty air corners.
3. **Plunger slices and mid-stack stitch rings:** At higher loads the bottom metal plunger enters the stack (`Z ≈ 1850+` at `0.028 mV/V`; `Z ≈ 1280+` at `0.053 mV/V`), and bright bullseye stitch bands appear mid-stack (`Z ≈ 520–620` at `0.053 mV/V`).
4. **Per-slice Otsu failure on sparse slices:** Per-slice percentile clipping + `sigma = 50` subtraction + per-slice Otsu inverted low-load pore noise (`0.008 mV/V`) into ~80% false solid and hid the compression trend.
5. **Single-token cross-attention & non-zero terminal SNR:** Passing a 1-token context `[B, 1, 32]` into cross-attention makes `softmax([s]) = 1` identically (zero gradient to `W_Q, W_K`), and standard beta schedules leave residual signal at `t = T - 1` that shifts sparse binary volumes toward 50% solid when sampled from zero-mean Gaussian noise.

### Changes Made (`porousdiff/`)
- **Segmentation (`porousdiff/preprocessing.py`):** Circular punch mask (`radius_fraction = 0.70`), pore-mode-clamped background subtraction (`sigma = 32`), one shared threshold across loads (`delta_threshold = 5500`, recovering `~5.4% → ~23.5% → ~33.8%` solid fraction), and automatic Z-interval filtering for plungers and ring seams.
- **Patch splitting:** Z-stratified `train`/`val` intervals separated by at least `patch_size` slices so overlapping cubes cannot cross splits.
- **Conditioning & schedule (`porousdiff/models.py`):** Zero-terminal-SNR schedule (`zero_snr_scaled_linear`) with `v_prediction`, scalar load embedding added to the ResBlock time embedding at every UNet level plus spatial conditioning channels, and EMA weights (`0.9995`).


## Experiment 15: 3-Phase Coated Electrodes & Multi-Material Conditioning (`v0.3`)

**Status:** Implemented and tested on synthetic fixtures (`feature/paper-ready-conditional`).

### Changes Made
1. **3-phase thresholding & streaming patch extraction (`scripts/prepare_dataset.py`):**
   - Two-stage thresholding (`calibrate_multiphase_thresholds`) separates `0 = pore`, `1 = carbon fibre`, and `2 = active coating` ($\text{TiO}_2$ or CuHCF) using thresholds calibrated on the lowest-load scan per `(material, beamline)`.
   - Optional `2×` or `3×` 3D block binning (`downsample_volume_rev`) widens the physical field of view of a `96³` patch, and `bundle_manifest.json` records `voxel_size_um`, `stress_kpa`, `beamline`, and repeat flags.
2. **Numerical Z-compression baselines (`porousdiff/baselines.py`):**
   - Added `affine_z_compress_to_target` (vertical rescaling with volume-fraction matching) and `pillar_pore_deletion_compress` (column-wise pore removal) as non-learned baselines.
3. **2-channel phase encoding & multi-modal conditioning (`porousdiff/data.py`, `porousdiff/models.py`):**
   - Encodes `{0, 1, 2}` as `[c_solid, c_coating]` in `{-1, +1}` so Channel 0 represents total solid across both 2-phase Virgin Felt and 3-phase coated electrodes.
   - `MultiModalConditionEmbedder` combines normalised load/stress, material ID, and `log(dx / dx_ref)`.
4. **3-phase interfacial metrics (`porousdiff/metrics.py`, `scripts/evaluate.py`):**
   - Added pore–coating surface area (`ssa_pore_coating_*`), triple-phase boundary density (`tpb_density`), Z-boundary wired coating fraction (`wired_coating_fraction`), and 26-connected Euclidean geodesic tortuosity.


## Experiment 16: DDIM Virtual Compression, Tiling, $\hat{x}_0$ Penalties & Newman ASR (`v0.4`)

**Status:** Implemented and verified in CI (`feature/paper-ready-conditional`).

### Changes Made
1. **DDIM virtual compression (`porousdiff/virtual_compression.py`, `scripts/compress_scan.py`):**
   - Partially inverts a real low-load 3D scan along the DDIM trajectory and denoises at higher target loads, logging round-trip `same_load_solid_dice` and paired XY-column correlation.
2. **Tiled `>96³` sampling (`generate_tiled_3d`, `--tiled-shape`):**
   - Overlapped 3D Hann-windowed MultiDiffusion for generating larger volumes than the training patch size.
3. **Optional $\hat{x}_0$ penalties (`porousdiff/losses.py`, `--physics-loss`):**
   - Min-SNR-weighted single-step $\hat{x}_0$ penalties for interface sharpness, coating-on-solid support, and coating-to-solid ratio.
4. **1D Newman ASR sweep & K11 DIAD XRD correlation (`porousdiff_workflows/clamping.py`, `porousdiff_workflows/xrd.py`):**
   - Computes 1D Newman–Tobias porous-electrode area-specific resistance $R_{\text{ASR}}(\sigma)$ across clamping pressure (`scripts/clamping_sweep.py`) and correlates 3D pinch-contact metrics against K11 DIAD XRD microstrain (including partial correlation given $\phi_s$).
5. **Split-isolation and unit guards:**
   - Checkpoints record `use_stress_kpa` and `heldout_states`; `--resume` refuses changed holdout sets or mixed units, and `prepare_dataset.py` writes full-height validation columns (`val/tall_patches.npy`) so Z-compression baselines do not rely on mirror padding.


## Experiment 17: `basecoat` OME-Zarr, `OpenImpala` PDE Transport & Lagrangian Slab (`v0.5.0`–`v0.5.2`)

**Status:** Implemented and verified in CI with `basecoat v0.3.0` and `OpenImpala v5.2.0`.

### Changes Made
1. **Layer 2 / Layer 4 package split (`porousdiff/` vs `porousdiff_workflows/`):**
   - Delegated calibrated `Volume` / OME-Zarr v0.4 and TIFF I/O to `basecoat v0.3.0` (`porousdiff/io.py`), keeping `porousdiff/` free of downstream solver imports (checked by `python -m basecoat.layers`).
   - Added in-process `OpenImpala v5.2.0` steady-state diffusion/conduction solves and REV checks in `porousdiff_workflows/transport.py` (`scripts/evaluate.py --run-openimpala`).
2. **Additional 3D morphology metrics (`porousdiff/metrics.py`):**
   - Added Cauchy–Crofton `2/3` surface areas (`ssa_*_cc`), 3D cubical Euler characteristic density (`euler_density`), EDT pore-radius quantiles (`pore_radius_median_um`, `pore_radius_p90_um`), and Wasserstein-1 / KS ensemble distances.
3. **Mass-conserving Lagrangian slab compression (`virtual_compress_lagrangian_slab`):**
   - Pre-warps a tall low-load scan `(Z_0, Y, X)` to compressed height $Z(\sigma)$ before running moderate-noise (`refine_strength = 0.35`) tiled DDIM refinement with solid and coating mass conservation.


## Experiment 18: Pre-GPU Fixes & Codebase Simplification (`v0.5.3`)

**Status:** Verified on CPU (`60` tests passing on Python 3.11 and 3.12) — ready for the 20-minute GH200 throughput probe and Gate 1.

### Changes Made
1. **Pinned dependencies, step-budgeted training & mid-epoch preemption (`porousdiff/training.py`, `slurm/`):**
   - Pinned `OpenImpala@v5.2.0` and `monai==1.6.2` across CI and Isambard requirements.
   - Added `--max-train-steps` with linear warmup and cosine LR decay (`scripts/train.py`), `#SBATCH --signal=B:USR1@600` forwarding, mid-epoch `latest.pth` + `ema_weights.safetensors` saves, a 20-minute GH200 throughput probe (`slurm/probe_throughput.slurm`), and checkpoint priority preferring sample-validated and EMA weights over single-timestep validation loss.
2. **Low-frequency load conditioning, symmetries & symmetric CFG (`porousdiff/models.py`, `porousdiff/data.py`):**
   - Lowered default `fourier_max_period` from `16.0` to `1.5` (with `smooth_mlp` and `--use-z-coord-channel` options) so 3–5 training loads interpolate smoothly rather than acting as separate hash labels.
   - Disabled Z flips by default (`allow_z_flip = False`), added `--no-xy-rot90` alongside X/Y chord symmetry checks in `scripts/check_dataset.py`, and matched DDIM inversion guidance to denoising guidance.
3. **Marching-cubes surface area, 3D halo cleanup & stricter Gate 1 (`porousdiff/metrics.py`, `scripts/evaluate.py`):**
   - Added boundary-clipped 3D marching-cubes surface area (`ssa_*_mc`) as the primary estimate on anisotropic felt and default kinetic area in `clamping.py`, switched partial-volume halo stripping to a 3D `3 × 3 × 3` kernel, and required Gate 1 (`--assert-gate1`) to beat both `noop_uncompressed` and `affine_z_squash_pchip` on $S_2$ RMSE while checking relative $\phi_s$, XY/Z chord anisotropy, and $\tau_Z$.
4. **Readable layout (`scripts/`, `porousdiff_workflows/`, `docs/guide.md`):**
   - Extracted training, evaluation, transport, XRD, and clamping logic into small library functions, flattened `scripts/` to seven short CLI entrypoints (`60–150` lines each), removed inline Python from `slurm/*.slurm`, locked numerical/checkpoint parity with `tests/test_regression_parity.py`, and added `docs/guide.md`.
