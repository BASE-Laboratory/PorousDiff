# Archived Scripts & Slurm Jobs (`v0.1` – `v0.3`)

Superseded prototype scripts and Slurm jobs live here so `scripts/` and `slurm/` contain only the active `v0.5+` pipeline:

- `legacy/scripts/` (`v0.1`, Experiments 1–11): Original single-scan $64^3$ autoencoder and greyscale DDPM scripts (`make_patches64*.py`, `train_diffusion*.py`, `sample_diffusion*.py`, `train_autoencoder.py`, `check_tiffs.py`, `create_volume.py`).
- `legacy/scripts/v03_binary/` (`v0.3`, Experiments 12–13): Unconditional binary segmentation, patch extraction, training, and sampling scripts (`segment_binary_xct.py`, `extract_binary_3d_patches.py`, `create_binary_patches.py`, `train_binary_diffusion*.py`, `sample_binary_diffusion*.py`).
- `legacy/scripts/v02_two_step_carbon/` (`v0.2`, Experiment 14): Intermediate-TIFF two-step carbon segmentation/extraction scripts (`segment_carbon_xct.py`, `extract_carbon_3d_patches.py`, `evaluate_carbon_physics.py`), replaced by streaming patch extraction in `scripts/prepare_dataset.py` and held-out evaluation in `scripts/evaluate.py`.
- `legacy/slurm/`: Superseded Slurm batch scripts.

Active commands live under `scripts/` (`prepare_dataset.py`, `check_dataset.py`, `train.py`, `sample.py`, `evaluate.py`, `compress_scan.py`, `clamping_sweep.py`) and `slurm/` (`smoke_test.slurm`, `probe_throughput.slurm`, `train.slurm`, `sample.slurm`, `run_campaign.slurm`). See [`docs/guide.md`](../docs/guide.md) for a 1-to-1 map from the original MSc scripts.
