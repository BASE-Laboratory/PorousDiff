"""Fast CPU single-patch overfit test for conditional 3D Zero-SNR v-prediction DDPM/DDIM.

Cheapest end-to-end check that the model, conditioning, scheduler, EMA, and safetensors
checkpointing genuinely learn and reproduce target microstructures on CPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from porousdiff.data import decode_channels_to_phases, encode_phases_to_channels
from porousdiff.models import (
    ContinuousLoadConditionedUNet,
    EMAModel,
    build_noise_scheduler,
    build_trained_unet_from_payload,
    load_checkpoint_payload,
    save_ema_safetensors,
)


def test_single_patch_overfit_reproduces_target_solid_fraction_and_safetensors(tmp_path: Path) -> None:
    """Overfit one sparse low-load patch (~0.09 solid) and one dense high-load patch (~0.44 solid)
    on CPU in ~140 steps and verify 20-step DDIM reproduces each target solid fraction within ±0.05.
    """
    torch.manual_seed(42)
    np.random.seed(42)

    patch_sz = 12
    # Patch A (50 kPa): sparse 3x3 through-plane fibre + thin cross-fibre (~0.094 solid fraction)
    vol_low = np.zeros((patch_sz, patch_sz, patch_sz), dtype=np.uint8)
    vol_low[:, 4:7, 4:7] = 1
    vol_low[5:7, 2:10, 5:7] = 1
    true_sf_low = float(vol_low.mean())

    # Patch B (350 kPa): compacted felt slab (~0.438 solid fraction)
    vol_high = vol_low.copy()
    vol_high[2:10, 1:11, 2:10] = 1
    true_sf_high = float(vol_high.mean())

    x0_pair = torch.stack(
        [
            encode_phases_to_channels(vol_low, num_phases=2),
            encode_phases_to_channels(vol_high, num_phases=2),
        ],
        dim=0,
    )
    loads_pair = torch.tensor([50.0, 350.0], dtype=torch.float32)

    # Repeat 2x to give batch_size=4 per step across multiple random timesteps
    x0_batch = x0_pair.repeat(2, 1, 1, 1, 1)
    loads_batch = loads_pair.repeat(2)

    config: dict[str, object] = {
        "patch_size": patch_sz,
        "channels": [8, 16],
        "attention_levels": [False, True],
        "num_res_blocks": 1,
        "norm_groups": 4,
        "load_min": 50.0,
        "load_max": 350.0,
        "conditioning_mode": "multiscale_fourier",
        "fourier_max_period": 1.5,
        "cfg_mode": "load_only",
        "num_phases": 2,
        "num_materials": 1,
        "ref_voxel_size_um": 3.2,
        "use_ordinal_material_channel": False,
        "use_z_coord_channel": False,
        "use_stress_kpa": True,
        "timesteps": 100,
        "schedule": "zero_snr_scaled_linear",
        "prediction_type": "v_prediction",
    }

    model = ContinuousLoadConditionedUNet(
        channels=(8, 16),
        attention_levels=(False, True),
        num_res_blocks=1,
        norm_num_groups=4,
        load_min=50.0,
        load_max=350.0,
        conditioning_mode="multiscale_fourier",
        fourier_max_period=1.5,
        use_flash_attention=False,
        num_phases=2,
        num_materials=1,
    )
    ema = EMAModel(model, decay=0.95)
    train_sched = build_noise_scheduler(
        sampler="ddpm",
        num_train_timesteps=100,
        schedule="zero_snr_scaled_linear",
        prediction_type="v_prediction",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)

    model.train()
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        noise = torch.randn_like(x0_batch)
        t = torch.randint(0, 100, (x0_batch.shape[0],), dtype=torch.long)
        noisy = train_sched.add_noise(original_samples=x0_batch, noise=noise, timesteps=t)
        target = train_sched.get_velocity(x0_batch, noise, t)
        pred = model(noisy, t, loads_batch, cond_mask=torch.ones_like(loads_batch))
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        opt.step()
        ema.update(model)

    # Export pickle-free safetensors EMA weights and reload via public loader
    sf_path = tmp_path / "ema_weights.safetensors"
    saved_sf = save_ema_safetensors(ema, config=config, target_path=sf_path)
    assert saved_sf.is_file()

    reloaded_payload = load_checkpoint_payload(sf_path, map_location="cpu")
    loaded_cfg = reloaded_payload["config"]  # type: ignore[assignment]
    eval_model, weight_source = build_trained_unet_from_payload(
        reloaded_payload, device=torch.device("cpu"), prefer_ema=True
    )
    assert weight_source == "EMA"
    assert float(loaded_cfg["fourier_max_period"]) == 1.5  # type: ignore[index,arg-type]

    ddim = build_noise_scheduler(
        sampler="ddim",
        num_train_timesteps=100,
        schedule="zero_snr_scaled_linear",
        prediction_type="v_prediction",
    )
    ddim.set_timesteps(20, device=torch.device("cpu"))

    gen = torch.Generator(device="cpu").manual_seed(123)
    with torch.no_grad():
        for target_load, expected_sf in ((50.0, true_sf_low), (350.0, true_sf_high)):
            cur = torch.randn((2, 1, patch_sz, patch_sz, patch_sz), generator=gen)
            lv = torch.full((2,), target_load, dtype=torch.float32)
            for ts in ddim.timesteps:
                t_b = torch.full((2,), int(ts), dtype=torch.long)
                v_pred = eval_model.forward_cfg(cur, t_b, lv, guidance_scale=1.0)
                cur, _ = ddim.step(model_output=v_pred, timestep=int(ts), sample=cur)
            phases = decode_channels_to_phases(cur)
            gen_sf = float((phases >= 1).mean())
            assert abs(gen_sf - expected_sf) <= 0.05, (
                f"Overfit solid fraction mismatch at load={target_load}: "
                f"generated={gen_sf:.4f} vs target={expected_sf:.4f}"
            )
