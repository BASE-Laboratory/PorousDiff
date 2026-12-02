"""Tests for conditional DDIM ODE virtual compression fidelity and seamless >patch_size^3 Hann MultiDiffusion tiling."""

from __future__ import annotations

import numpy as np
import torch

from porousdiff.data import encode_phases_to_channels
from porousdiff.models import ContinuousLoadConditionedUNet, build_noise_scheduler
from porousdiff.virtual_compression import (
    compute_virtual_compression_fidelity,
    generate_tiled_3d,
    virtual_compress_volumes,
)


def test_ddim_virtual_compression_trained_fidelity_and_target_shift() -> None:
    torch.manual_seed(17)
    np.random.seed(17)

    # Construct two distinct specimens (A: top-left fibre columns; B: bottom-right fibre columns)
    # at low load (50 kPa, ~11% solid) and compacted high load (300 kPa, ~36% solid)
    vol_a_low = np.zeros((12, 12, 12), dtype=np.uint8)
    vol_a_low[:, 1:5, 1:5] = 1
    vol_b_low = np.zeros((12, 12, 12), dtype=np.uint8)
    vol_b_low[:, 7:11, 7:11] = 1

    vol_a_high = vol_a_low.copy()
    vol_a_high[2:10, 0:7, 0:7] = 1
    vol_b_high = vol_b_low.copy()
    vol_b_high[2:10, 5:12, 5:12] = 1

    train_vols = np.stack([vol_a_low, vol_b_low, vol_a_high, vol_b_high], axis=0)
    x0_batch = torch.stack([encode_phases_to_channels(v, num_phases=2) for v in train_vols], dim=0)
    loads_batch = torch.tensor([50.0, 50.0, 300.0, 300.0], dtype=torch.float32)

    model = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=50.0,
        load_max=300.0,
        num_phases=2,
        num_materials=1,
    )
    sched = build_noise_scheduler(
        sampler="ddim",
        num_train_timesteps=60,
        schedule="zero_snr_scaled_linear",
        prediction_type="v_prediction",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    model.train()
    for _ in range(240):
        opt.zero_grad(set_to_none=True)
        noise = torch.randn_like(x0_batch)
        t = torch.randint(0, 60, (4,), dtype=torch.long)
        mask = (torch.rand(4) >= 0.20).to(torch.float32)
        noisy = sched.add_noise(original_samples=x0_batch, noise=noise, timesteps=t)
        v_target = sched.get_velocity(x0_batch, noise, t)
        pred = model(noisy, t, loads_batch, cond_mask=mask)
        loss = torch.nn.functional.mse_loss(pred, v_target)
        loss.backward()
        opt.step()

    model.eval()
    sources = np.stack([vol_a_low, vol_b_low], axis=0)
    out_060 = virtual_compress_volumes(
        model=model,
        alphas_cumprod=sched.alphas_cumprod,
        source_volumes=sources,
        source_load=50.0,
        target_loads=[50.0, 300.0],
        prediction_type="v_prediction",
        num_steps=20,
        invert_strength=0.60,
        guidance_scale=2.0,
        interface_smooth_sigma=0.0,
    )
    out_075 = virtual_compress_volumes(
        model=model,
        alphas_cumprod=sched.alphas_cumprod,
        source_volumes=sources,
        source_load=50.0,
        target_loads=[50.0, 300.0],
        prediction_type="v_prediction",
        num_steps=20,
        invert_strength=0.75,
        guidance_scale=2.0,
        interface_smooth_sigma=0.0,
    )

    fid_060 = compute_virtual_compression_fidelity(
        source_volumes=sources,
        compressed_volumes=out_060[300.0],
        same_load_reconstructions=out_060[50.0],
    )
    fid_075 = compute_virtual_compression_fidelity(
        source_volumes=sources,
        compressed_volumes=out_075[300.0],
        same_load_reconstructions=out_075[50.0],
    )
    sf_low = float((out_060[50.0] >= 1).mean())
    sf_high_060 = float((out_060[300.0] >= 1).mean())
    sf_high_075 = float((out_075[300.0] >= 1).mean())

    # 1. Same-load roundtrip preserves solid fibres (measured via solid Dice, not sparse background accuracy)
    assert fid_060["same_load_solid_dice"] > 0.85, f"Low roundtrip solid Dice: {fid_060}"
    assert fid_075["same_load_solid_dice"] > 0.85, f"Low roundtrip solid Dice: {fid_075}"
    # 2. Target-load 300 kPa genuinely increases solid fraction vs 50 kPa
    assert sf_high_060 > sf_low + 0.015, f"Expected compaction at 0.60: {sf_low:.3f} -> {sf_high_060:.3f}"
    assert sf_high_075 > sf_low + 0.030, f"Expected stronger compaction at 0.75: {sf_low:.3f} -> {sf_high_075:.3f}"
    # 3. Compressed outputs retain specimen-specific XY structure (A vs B) rather than random resampling
    assert fid_060["xy_correlation_lift"] > 0.50, f"Expected specimen-specific XY lift: {fid_060}"
    assert fid_075["xy_correlation_lift"] > 0.50, f"Expected specimen-specific XY lift: {fid_075}"


def test_seamless_tiled_3d_multidiffusion() -> None:
    torch.manual_seed(11)
    model = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=0.0,
        load_max=500.0,
        num_phases=3,
        num_materials=3,
    ).eval()
    sched = build_noise_scheduler(
        sampler="ddim",
        num_train_timesteps=50,
        schedule="zero_snr_scaled_linear",
        prediction_type="v_prediction",
    )
    sched.set_timesteps(4, device=torch.device("cpu"))
    gen = torch.Generator(device="cpu").manual_seed(99)

    phases, probs = generate_tiled_3d(
        model=model,
        scheduler=sched,
        target_shape=(16, 16, 32),
        patch_size=16,
        load_value=150.0,
        guidance_scale=1.2,
        overlap=0.5,
        batch_size=1,
        tile_batch_size=2,
        material_id=2,
        voxel_size_um=1.6,
        generator=gen,
    )
    assert phases.shape == (1, 16, 16, 32)
    assert probs.shape == (1, 16, 16, 32)
    assert np.isfinite(probs).all()
    assert set(np.unique(phases)).issubset({0, 1, 2})
    enc = encode_phases_to_channels(phases[0], num_phases=3)
    assert enc.shape == (2, 16, 16, 32)
