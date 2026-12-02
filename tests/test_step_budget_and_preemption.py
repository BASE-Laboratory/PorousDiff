"""Tests for optimizer step-budget training, warmup+cosine LR decay, mid-epoch SIGUSR1 preemption,
sample-based validation checkpointing, and checkpoint resolution order.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from porousdiff.data import resolve_checkpoint_path
from scripts.training.train_carbon_conditional_96 import compute_lr_multiplier

REPO_ROOT = Path(__file__).resolve().parents[1]


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
        }
    )
    return env


def _write_synthetic_manifest(data_root: Path, patch_size: int = 12, n_train: int = 8) -> Path:
    rng = np.random.default_rng(19)
    version = "step_v1"
    scans = []
    for st, kpa, sf in [("v_low", 50.0, 0.10), ("v_high", 300.0, 0.28)]:
        pdir = f"patches_{st}_{patch_size}_{version}"
        for split, n_p in (("train", n_train), ("val", 2)):
            sd = data_root / pdir / split
            sd.mkdir(parents=True, exist_ok=True)
            arr = (rng.random((n_p, patch_size, patch_size, patch_size)) < sf).astype(np.uint8)
            arr[:, :, 4, 4] = 1
            np.save(sd / "patches.npy", arr)
        scans.append(
            {
                "state": st,
                "material": "virgin_carbon",
                "beamline": "DLS_I12",
                "is_repeat_or_secondary": False,
                "load_mv_per_v": round(kpa / 8500.0, 5),
                "stress_kpa": kpa,
                "effective_voxel_size_um": 3.2,
                "num_phases": 2,
                "patch_size": patch_size,
                "patch_dir_name": pdir,
            }
        )
    manifest = data_root / "bundle_manifest.json"
    manifest.write_text(json.dumps({"version": version, "patch_size": patch_size, "scans": scans}, indent=2))
    return manifest


def test_warmup_and_cosine_lr_multiplier() -> None:
    # Constant schedule stays at 1.0
    assert compute_lr_multiplier(0, total_steps=100, schedule_kind="constant", warmup_steps=10, min_lr_ratio=0.05) == 1.0
    assert compute_lr_multiplier(99, total_steps=100, schedule_kind="constant", warmup_steps=10, min_lr_ratio=0.05) == 1.0

    # Linear warmup rises strictly monotonically up to 1.0 at step == warmup_steps
    m0 = compute_lr_multiplier(0, total_steps=100, schedule_kind="cosine", warmup_steps=10, min_lr_ratio=0.05)
    m5 = compute_lr_multiplier(5, total_steps=100, schedule_kind="cosine", warmup_steps=10, min_lr_ratio=0.05)
    m10 = compute_lr_multiplier(10, total_steps=100, schedule_kind="cosine", warmup_steps=10, min_lr_ratio=0.05)
    assert 0.0 < m0 < m5 < m10
    assert m10 == pytest.approx(1.0)

    # Cosine decay smoothly decays from 1.0 down to min_lr_ratio
    m55 = compute_lr_multiplier(55, total_steps=100, schedule_kind="cosine", warmup_steps=10, min_lr_ratio=0.05)
    m100 = compute_lr_multiplier(100, total_steps=100, schedule_kind="cosine", warmup_steps=10, min_lr_ratio=0.05)
    assert 0.05 < m55 < 1.0
    assert m100 == pytest.approx(0.05, abs=1e-6)


def test_checkpoint_resolution_prioritizes_sample_and_ema_over_best_val(tmp_path: Path) -> None:
    exp = "ckpt_prio"
    cdir = tmp_path / "checkpoints" / exp
    cdir.mkdir(parents=True)

    best_val = cdir / "best_val.pth"
    best_val.write_bytes(b"val")
    assert resolve_checkpoint_path(tmp_path, exp) == best_val

    sf_ema = cdir / "ema_weights.safetensors"
    sf_ema.write_bytes(b"sf")
    assert resolve_checkpoint_path(tmp_path, exp) == sf_ema

    latest = cdir / "latest.pth"
    latest.write_bytes(b"lat")
    assert resolve_checkpoint_path(tmp_path, exp) == latest

    best_sample = cdir / "best_sample.pth"
    best_sample.write_bytes(b"samp")
    assert resolve_checkpoint_path(tmp_path, exp) == best_sample


def test_step_budget_sample_val_safetensors_and_throughput_summary(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_root = tmp_path / "out"
    manifest = _write_synthetic_manifest(data_root, patch_size=12, n_train=4)
    exp = "step_budget_run"

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "training" / "train_carbon_conditional_96.py"),
            "--experiment",
            exp,
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--manifest-json",
            str(manifest),
            "--version",
            "step_v1",
            "--patch-size",
            "12",
            "--channels",
            "8,16",
            "--attention-levels",
            "0,1",
            "--num-res-blocks",
            "1",
            "--norm-groups",
            "4",
            "--timesteps",
            "30",
            "--max-train-steps",
            "5",
            "--warmup-steps",
            "2",
            "--lr-schedule",
            "cosine",
            "--sample-val-every-steps",
            "3",
            "--sample-val-ddim-steps",
            "4",
            "--sample-val-count",
            "2",
            "--epochs",
            "50",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--log-every",
            "2",
            "--use-stress-kpa",
            "--allow-cpu",
        ],
        check=True,
        env=_subprocess_env(),
    )

    ckpt_dir = out_root / "checkpoints" / exp
    assert (ckpt_dir / "latest.pth").is_file()
    assert (ckpt_dir / "ema_weights.safetensors").is_file()
    assert (ckpt_dir / "best_sample.pth").is_file()
    assert (ckpt_dir / "best_sample.safetensors").is_file()
    assert (ckpt_dir / "throughput_summary.json").is_file()

    saved = torch.load(ckpt_dir / "latest.pth", map_location="cpu", weights_only=False)
    assert int(saved["global_step"]) == 5
    assert saved["preempted_mid_epoch"] is False

    tp = json.loads((ckpt_dir / "throughput_summary.json").read_text())
    assert int(tp["global_step"]) == 5
    assert int(tp["steps_this_session"]) == 5
    assert float(tp["optimizer_steps_per_sec"]) > 0.0
    assert float(tp["sec_per_optimizer_step"]) > 0.0
    assert (out_root / "results" / exp / "throughput_summary.json").is_file()


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="SIGUSR1 requires POSIX")
def test_mid_epoch_sigusr1_preemption_and_step_exact_resume(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_root = tmp_path / "out"
    # Create 40 train patches per state (80 total -> 80 batches at batch_size=1) so epoch 1 takes several seconds
    manifest = _write_synthetic_manifest(data_root, patch_size=12, n_train=40)
    exp = "preempt_mid_epoch"

    base_cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "scripts" / "training" / "train_carbon_conditional_96.py"),
        "--experiment",
        exp,
        "--data-root",
        str(data_root),
        "--output-root",
        str(out_root),
        "--manifest-json",
        str(manifest),
        "--version",
        "step_v1",
        "--patch-size",
        "12",
        "--channels",
        "8,16",
        "--attention-levels",
        "0,1",
        "--num-res-blocks",
        "1",
        "--norm-groups",
        "4",
        "--timesteps",
        "30",
        "--max-train-steps",
        "60",
        "--warmup-steps",
        "5",
        "--epochs",
        "10",
        "--batch-size",
        "1",
        "--grad-accum",
        "1",
        "--log-every",
        "2",
        "--use-stress-kpa",
        "--allow-cpu",
    ]

    proc = subprocess.Popen(
        base_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=_subprocess_env(),
    )
    assert proc.stdout is not None
    saw_first_log = False
    deadline = time.monotonic() + 30.0
    collected_lines: list[str] = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.02)
            continue
        collected_lines.append(line)
        if line.startswith("Step "):
            saw_first_log = True
            proc.send_signal(signal.SIGUSR1)
            break

    rem_out, _ = proc.communicate(timeout=20.0)
    full_out = "".join(collected_lines) + (rem_out or "")
    assert saw_first_log, f"Process exited before logging a step:\n{full_out}"
    assert proc.returncode == 0, f"Preempted process returned {proc.returncode}:\n{full_out}"
    assert "Mid-epoch preemption checkpoint saved cleanly" in full_out

    ckpt_path = out_root / "checkpoints" / exp / "latest.pth"
    assert ckpt_path.is_file()
    mid_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mid_step = int(mid_ckpt["global_step"])
    assert mid_ckpt["preempted_mid_epoch"] is True
    assert 2 <= mid_step < 60

    # Resume with tighter step budget (mid_step + 3) and verify step-exact completion
    target_total = mid_step + 3
    resume_cmd = [
        *(arg if arg != "60" else str(target_total) for arg in base_cmd),
        "--resume",
    ]
    subprocess.run(resume_cmd, check=True, env=_subprocess_env())

    final_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(final_ckpt["global_step"]) == target_total
    assert final_ckpt["preempted_mid_epoch"] is False
