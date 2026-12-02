# Legacy Archived Scripts & Slurm Jobs (`v0.1` – `v0.3`)

This directory archives superseded prototype scripts and Slurm batch files so active development in `scripts/` and `slurm/` stays focused on the conditional multi-electrode pipeline (`v0.5+`):

- `legacy/scripts/` (`v0.1` – `v0.2`, Exps 1–8): Original single-state unconditional $64^3$ autoencoder and grayscale diffusion scripts (`make_patches64*.py`, `train_diffusion*.py`, `sample_diffusion*.py`, `train_autoencoder.py`, `check_tiffs.py`, `create_volume.py`).
- `legacy/scripts/v03_binary/` (`v0.3`, Exps 12–13): Unconditional binary segmentation, patch extraction, training, and sampling scripts (`segment_binary_xct.py`, `extract_binary_3d_patches.py`, `create_binary_patches.py`, `train_binary_diffusion*.py`, `sample_binary_diffusion*.py`).
- `legacy/slurm/`: Superseded unconditional binary Slurm job files (`*binary*.slurm`).

Active conditional 2-phase and 3-phase workflows live under:
- `scripts/preprocessing/prepare_local_drive_bundle.py`
- `scripts/training/train_carbon_conditional_96.py`
- `scripts/evaluation/sample_carbon_conditional_96.py`
- `scripts/evaluation/evaluate_beamtime_multiplier.py`
- `scripts/evaluation/optimize_clamping_pressure.py`
- `scripts/evaluation/virtual_compress_scan.py`
- `slurm/run_v06_staged_campaign.slurm`
