"""Multi-electrode, multi-phase, continuous stress & resolution conditioned 3D Diffusion UNet.

Conditioning combines spatial input-channel concatenation with MONAI ResBlock additive
time+condition bias embeddings (`class_embedding`), avoiding single-token cross-attention
degeneracy and high-frequency scalar memorization across sparse synchrotron load series.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn

try:
    from monai.networks.nets import DiffusionModelUNet
    from monai.networks.schedulers import DDIMScheduler, DDPMScheduler
    from monai.networks.schedulers.scheduler import NoiseSchedules
except ImportError:  # pragma: no cover - legacy fallback for monai-generative<=0.2.3
    from generative.networks.nets import DiffusionModelUNet
    from generative.networks.schedulers import DDIMScheduler, DDPMScheduler
    from generative.networks.schedulers.scheduler import NoiseSchedules


def _enforce_zero_terminal_snr(betas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rescale beta schedule to have exact zero terminal SNR (Lin et al., WACV 2024).

    Eliminates residual signal leakage at `t = T - 1` so sampling from zero-mean
    Gaussian noise does not bias strongly porous microstructures (`~5-35%` solid)
    upward toward `50%` solid fraction.
    """
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = alphas_cumprod.sqrt()

    alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
    alphas_bar_sqrt_T = alphas_bar_sqrt[-1].clone()

    alphas_bar_sqrt = alphas_bar_sqrt - alphas_bar_sqrt_T
    alphas_bar_sqrt = alphas_bar_sqrt * (
        alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)
    )

    alphas_bar = alphas_bar_sqrt**2
    alphas_new = torch.empty_like(alphas_bar)
    alphas_new[0] = alphas_bar[0]
    alphas_new[1:] = alphas_bar[1:] / alphas_bar[:-1].clamp(min=1e-12)
    betas_new = (1.0 - alphas_new).clamp(0.0, 1.0)
    return betas_new, alphas_new, alphas_bar


if "zero_snr_scaled_linear" not in NoiseSchedules:

    @NoiseSchedules.add_def(
        "zero_snr_scaled_linear",
        "Zero-terminal-SNR scaled linear schedule for unbiased porous media generation",
    )
    def _zero_snr_scaled_linear(
        num_train_timesteps: int,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_betas = (
            torch.linspace(
                beta_start**0.5,
                beta_end**0.5,
                num_train_timesteps,
                dtype=torch.float32,
            )
            ** 2
        )
        return _enforce_zero_terminal_snr(base_betas)


def build_noise_scheduler(
    sampler: str = "ddpm",
    num_train_timesteps: int = 1000,
    schedule: str = "zero_snr_scaled_linear",
    prediction_type: str = "v_prediction",
) -> DDPMScheduler | DDIMScheduler:
    """Construct a MONAI diffusion scheduler configured for unbiased porous volumes."""
    kind = sampler.lower()
    if kind == "ddpm":
        return DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            schedule=schedule,
            prediction_type=prediction_type,
            clip_sample=True,
            clip_sample_min=-1.0,
            clip_sample_max=1.0,
        )
    if kind == "ddim":
        return DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            schedule=schedule,
            prediction_type=prediction_type,
            clip_sample=True,
            clip_sample_min=-1.0,
            clip_sample_max=1.0,
            set_alpha_to_one=False,
        )
    raise ValueError(f"Unknown sampler {sampler!r}; choose 'ddpm' or 'ddim'")


def _build_fourier_frequencies(freq_dim: int, max_period: float) -> torch.Tensor:
    """Construct log-spaced angular frequencies in `[min(0.25, max_period)*pi, max_period*pi]`."""
    if freq_dim == 0:
        return torch.empty(0, dtype=torch.float32)
    if freq_dim < 0 or freq_dim % 2 != 0:
        raise ValueError("freq_dim must be a non-negative even integer")
    if max_period <= 0.0:
        raise ValueError("max_period must be positive")
    half = freq_dim // 2
    min_period = min(0.25, float(max_period))
    return torch.exp(
        torch.linspace(math.log(min_period * math.pi), math.log(float(max_period) * math.pi), half)
    )


class ContinuousScalarLoadEmbedder(nn.Module):
    """Smooth low-frequency Fourier or raw-scalar conditioner with a learned null token for CFG.

    Defaults to `max_period=1.5` (`[0.25*pi, 1.5*pi]`, avoiding both high-frequency `16*pi` hash
    memorization on 3-5 loads and `cos(pi * (-1)) == cos(pi * (+1))` endpoint aliasing at `pi`).
    Setting `freq_dim=0` (`conditioning_mode='smooth_mlp'`) disables sinusoidal features completely.
    """

    def __init__(self, freq_dim: int, embed_dim: int, max_period: float = 1.5) -> None:
        super().__init__()
        if freq_dim < 0 or freq_dim % 2 != 0:
            raise ValueError("freq_dim must be a non-negative even integer")
        self.freq_dim = freq_dim
        self.embed_dim = embed_dim
        self.max_period = float(max_period)

        freqs = _build_fourier_frequencies(freq_dim, max_period=self.max_period)
        self.register_buffer("freqs", freqs, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(freq_dim + 1, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.null_embedding = nn.Parameter(torch.zeros(1, embed_dim))

    def _encode_scalar(self, cond_norm: torch.Tensor) -> torch.Tensor:
        if self.freq_dim == 0:
            return cond_norm
        angles = cond_norm * self.freqs.unsqueeze(0)
        return torch.cat([cond_norm, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        """Accepts `packed` of shape `(B, 2)` containing `[cond_norm, cond_mask]`."""
        cond_norm = packed[:, 0:1].float()
        cond_mask = packed[:, 1:2].float()

        fourier = self._encode_scalar(cond_norm)
        cond_emb = self.mlp(fourier.to(self.null_embedding.dtype))
        null_emb = self.null_embedding.expand(cond_emb.shape[0], -1)
        mask = cond_mask.to(cond_emb.dtype)
        return mask * cond_emb + (1.0 - mask) * null_emb


class MultiModalConditionEmbedder(nn.Module):
    """Joint embedder for continuous compressive stress/load, electrode chemistry ID,
    and physical voxel size (`log(dx / dx_ref)`), with learned CFG null embedding."""

    def __init__(
        self,
        num_materials: int,
        freq_dim: int,
        embed_dim: int,
        max_period: float = 1.5,
        cfg_mode: str = "all",
    ) -> None:
        super().__init__()
        if freq_dim < 0 or freq_dim % 2 != 0:
            raise ValueError("freq_dim must be a non-negative even integer")
        if num_materials < 1:
            raise ValueError("num_materials must be >= 1")
        if cfg_mode not in ("all", "load_only"):
            raise ValueError(f"cfg_mode must be 'all' or 'load_only', got {cfg_mode!r}")

        self.num_materials = num_materials
        self.freq_dim = freq_dim
        self.embed_dim = embed_dim
        self.max_period = float(max_period)
        self.cfg_mode = cfg_mode

        freqs = _build_fourier_frequencies(freq_dim, max_period=self.max_period)
        self.register_buffer("freqs", freqs, persistent=False)

        self.material_embedding = nn.Embedding(num_materials, embed_dim)
        nn.init.normal_(self.material_embedding.weight, std=0.02)

        if cfg_mode == "load_only":
            self.scalar_mlp: nn.Module | None = None
            self.load_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(freq_dim + 1, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim),
            )
            self.vox_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(freq_dim + 1, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim),
            )
        else:
            self.scalar_mlp = nn.Sequential(
                nn.Linear(2 * (freq_dim + 1), embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim),
            )
            self.load_mlp = None
            self.vox_mlp = None

        self.fusion_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.null_embedding = nn.Parameter(torch.zeros(1, embed_dim))

    def _fourier_encode(self, val: torch.Tensor) -> torch.Tensor:
        if self.freq_dim == 0:
            return val
        angles = val * self.freqs.unsqueeze(0)
        return torch.cat([val, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        """Accepts `packed` of shape `(B, 4)`: `[load_norm, mat_id, log_vox, cond_mask]`."""
        load_norm = packed[:, 0:1].float()
        mat_ids = packed[:, 1].round().long().clamp(0, self.num_materials - 1)
        log_vox = packed[:, 2:3].float()
        cond_mask = packed[:, 3:4].float()

        dtype = self.null_embedding.dtype
        mask = cond_mask.to(dtype)
        if self.cfg_mode == "load_only":
            assert self.load_mlp is not None and self.vox_mlp is not None
            load_feat = self.load_mlp(self._fourier_encode(load_norm).to(dtype))
            null_load = self.null_embedding.expand(load_feat.shape[0], -1)
            eff_load = mask * load_feat + (1.0 - mask) * null_load
            ctx_feat = self.vox_mlp(self._fourier_encode(log_vox).to(dtype)) + self.material_embedding(mat_ids)
            return self.fusion_mlp(eff_load + ctx_feat)

        assert self.scalar_mlp is not None
        scalar_feat = torch.cat(
            [self._fourier_encode(load_norm), self._fourier_encode(log_vox)], dim=-1
        ).to(dtype)
        fused = self.fusion_mlp(self.scalar_mlp(scalar_feat) + self.material_embedding(mat_ids))
        null_emb = self.null_embedding.expand(fused.shape[0], -1)
        return mask * fused + (1.0 - mask) * null_emb


def _validate_conditioned_unet_args(
    *,
    load_min: float,
    load_max: float,
    conditioning_mode: str,
    fourier_max_period: float,
    num_phases: int,
    num_materials: int,
    ref_voxel_size_um: float,
    cfg_mode: str,
) -> None:
    if load_max <= load_min:
        raise ValueError("load_max must be strictly greater than load_min")
    if conditioning_mode not in ("multiscale_fourier", "smooth_mlp", "legacy_crossattn"):
        raise ValueError(
            f"Unknown conditioning_mode {conditioning_mode!r}; "
            "choose 'multiscale_fourier', 'smooth_mlp', or 'legacy_crossattn'"
        )
    if fourier_max_period <= 0.0:
        raise ValueError("fourier_max_period must be positive")
    if num_phases not in (2, 3):
        raise ValueError(f"num_phases must be 2 or 3, got {num_phases}")
    if num_materials < 1:
        raise ValueError(f"num_materials must be >= 1, got {num_materials}")
    if ref_voxel_size_um <= 0:
        raise ValueError("ref_voxel_size_um must be positive")
    if cfg_mode not in ("all", "load_only"):
        raise ValueError(f"cfg_mode must be 'all' or 'load_only', got {cfg_mode!r}")


def _build_unet_kwargs(
    *,
    channels: Sequence[int],
    attention_levels: Sequence[bool],
    num_res_blocks: int,
    norm_num_groups: int,
    data_channels: int,
    conditioning_mode: str,
    is_multimodal: bool,
    use_ordinal_material_channel: bool,
    use_z_coord_channel: bool,
    use_flash_attention: bool,
) -> dict[str, object]:
    unet_params = inspect.signature(DiffusionModelUNet.__init__).parameters
    z_extra = 1 if use_z_coord_channel else 0
    if conditioning_mode in ("multiscale_fourier", "smooth_mlp"):
        base_aux = (4 if use_ordinal_material_channel else 3) if is_multimodal else 2
        unet_kwargs: dict[str, object] = {
            "spatial_dims": 3,
            "in_channels": data_channels + base_aux + z_extra,
            "out_channels": data_channels,
            "attention_levels": tuple(attention_levels),
            "num_res_blocks": num_res_blocks,
            "norm_num_groups": norm_num_groups,
            "with_conditioning": False,
            "num_class_embeds": 1,
        }
    else:
        unet_kwargs = {
            "spatial_dims": 3,
            "in_channels": data_channels + z_extra,
            "out_channels": data_channels,
            "attention_levels": tuple(attention_levels),
            "num_res_blocks": num_res_blocks,
            "norm_num_groups": norm_num_groups,
            "with_conditioning": True,
            "cross_attention_dim": 32,
        }

    if "channels" in unet_params:
        unet_kwargs["channels"] = tuple(channels)
    else:
        unet_kwargs["num_channels"] = tuple(channels)

    if use_flash_attention and "use_flash_attention" in unet_params:
        unet_kwargs["use_flash_attention"] = True
    return unet_kwargs


def _expand_scalar_channel(values: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    b, _, d, h, w = ref.shape
    return values.to(dtype=ref.dtype).view(b, 1, 1, 1, 1).expand(b, 1, d, h, w)


def _build_spatial_cond_input(
    *,
    x: torch.Tensor,
    cond_norm: torch.Tensor,
    mask: torch.Tensor,
    z_extra_list: list[torch.Tensor],
    is_multimodal: bool,
    log_vox: torch.Tensor | None = None,
    mat_norm: torch.Tensor | None = None,
    ctx_mask: torch.Tensor | None = None,
    use_ordinal_material_channel: bool = False,
) -> torch.Tensor:
    if not is_multimodal:
        cond_vol = _expand_scalar_channel(cond_norm * mask, x)
        mask_vol = _expand_scalar_channel(mask, x)
        return torch.cat([x, cond_vol, mask_vol, *z_extra_list], dim=1)

    assert log_vox is not None and mat_norm is not None and ctx_mask is not None
    c_load = _expand_scalar_channel(cond_norm * mask, x)
    c_vox = _expand_scalar_channel(log_vox * ctx_mask, x)
    c_msk = _expand_scalar_channel(mask, x)
    if use_ordinal_material_channel:
        c_mat = _expand_scalar_channel(mat_norm * ctx_mask, x)
        return torch.cat([x, c_load, c_mat, c_vox, c_msk, *z_extra_list], dim=1)
    return torch.cat([x, c_load, c_vox, c_msk, *z_extra_list], dim=1)


class ContinuousLoadConditionedUNet(nn.Module):
    """3D Diffusion UNet conditioned on continuous compression load, electrode material,
    and physical voxel resolution across 2-phase (`1 ch`) or 3-phase (`2 ch`) microstructures.

    Defaults (`num_phases=2, num_materials=1, fourier_max_period=1.5`) enforce smooth
    low-frequency load interpolation across sparse compression series while preserving
    checkpoint compatibility via `fourier_max_period` and `conditioning_mode` (`'multiscale_fourier'`,
    `'smooth_mlp'`, or `'legacy_crossattn'`). Optional `use_z_coord_channel=True` supplies a
    continuous plunger-to-base normalized Z-coordinate ramp `[-1, 1]` with zero held-out leakage.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128),
        attention_levels: Sequence[bool] = (False, False, True),
        num_res_blocks: int = 2,
        norm_num_groups: int = 16,
        load_min: float = 0.008,
        load_max: float = 0.053,
        use_flash_attention: bool = False,
        conditioning_mode: str = "multiscale_fourier",
        fourier_max_period: float = 1.5,
        num_phases: int = 2,
        num_materials: int = 1,
        ref_voxel_size_um: float = 1.0,
        use_ordinal_material_channel: bool = False,
        use_z_coord_channel: bool = False,
        cfg_mode: str = "all",
    ) -> None:
        super().__init__()
        _validate_conditioned_unet_args(
            load_min=load_min,
            load_max=load_max,
            conditioning_mode=conditioning_mode,
            fourier_max_period=fourier_max_period,
            num_phases=num_phases,
            num_materials=num_materials,
            ref_voxel_size_um=ref_voxel_size_um,
            cfg_mode=cfg_mode,
        )

        self.conditioning_mode = conditioning_mode
        self.fourier_max_period = float(fourier_max_period)
        self.num_phases = num_phases
        self.num_materials = num_materials
        self.data_channels = 1 if num_phases == 2 else 2
        self.is_multimodal = (num_phases == 3) or (num_materials > 1)
        self.use_ordinal_material_channel = bool(use_ordinal_material_channel)
        self.use_z_coord_channel = bool(use_z_coord_channel)
        self.cfg_mode = cfg_mode

        unet_kwargs = _build_unet_kwargs(
            channels=channels,
            attention_levels=attention_levels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            data_channels=self.data_channels,
            conditioning_mode=conditioning_mode,
            is_multimodal=self.is_multimodal,
            use_ordinal_material_channel=self.use_ordinal_material_channel,
            use_z_coord_channel=self.use_z_coord_channel,
            use_flash_attention=use_flash_attention,
        )
        self.unet = DiffusionModelUNet(**unet_kwargs)
        base_ch = int(channels[0])
        time_embed_dim = base_ch * 4
        eff_freq_dim = 0 if conditioning_mode == "smooth_mlp" else max(32, base_ch)
        if conditioning_mode in ("multiscale_fourier", "smooth_mlp"):
            if self.is_multimodal:
                self.unet.class_embedding = MultiModalConditionEmbedder(
                    num_materials=num_materials,
                    freq_dim=eff_freq_dim,
                    embed_dim=time_embed_dim,
                    max_period=self.fourier_max_period,
                    cfg_mode=cfg_mode,
                )
            else:
                self.unet.class_embedding = ContinuousScalarLoadEmbedder(
                    freq_dim=eff_freq_dim,
                    embed_dim=time_embed_dim,
                    max_period=self.fourier_max_period,
                )
            self.legacy_embedder: nn.Module | None = None
        else:
            legacy_in_dim = 3 if self.is_multimodal else 1
            self.legacy_embedder = nn.Sequential(
                nn.Linear(legacy_in_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
            )

        self.register_buffer("load_min", torch.tensor(float(load_min), dtype=torch.float32))
        self.register_buffer("load_max", torch.tensor(float(load_max), dtype=torch.float32))
        self.register_buffer(
            "ref_voxel_size_um", torch.tensor(float(ref_voxel_size_um), dtype=torch.float32)
        )

    def normalize_load(self, load_values: torch.Tensor) -> torch.Tensor:
        """Linearly map physical load/stress values into `[-1, 1]`."""
        span = (self.load_max - self.load_min).clamp(min=1e-8)
        return 2.0 * (load_values.float() - self.load_min) / span - 1.0

    def normalize_voxel_size(self, voxel_sizes: torch.Tensor) -> torch.Tensor:
        """Map physical voxel size into log-ratio `log(dx / dx_ref)`."""
        safe = voxel_sizes.float().clamp(min=1e-4)
        return torch.log(safe / self.ref_voxel_size_um.clamp(min=1e-4))

    def _build_z_coord_volume(self, batch_size: int, d: int, h: int, w: int, ref: torch.Tensor) -> torch.Tensor:
        z_ramp = (
            torch.linspace(-1.0, 1.0, d, device=ref.device, dtype=ref.dtype)
            if d > 1
            else torch.zeros(1, device=ref.device, dtype=ref.dtype)
        )
        return z_ramp.view(1, 1, d, 1, 1).expand(batch_size, 1, d, h, w)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        load_values: torch.Tensor,
        cond_mask: torch.Tensor | None = None,
        material_ids: torch.Tensor | None = None,
        voxel_sizes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity `v` (or `epsilon`) for noisy 3D volume `x` `[B, C, D, H, W]`."""
        b, _, d, h, w = x.shape
        loads = load_values.view(b).to(device=x.device, dtype=torch.float32)
        cond_norm = self.normalize_load(loads)

        if cond_mask is None:
            mask = torch.ones(b, device=x.device, dtype=torch.float32)
        else:
            mask = cond_mask.view(b).to(device=x.device, dtype=torch.float32)

        z_extra_list = [self._build_z_coord_volume(b, d, h, w, x)] if self.use_z_coord_channel else []

        if not self.is_multimodal:
            if self.conditioning_mode == "legacy_crossattn":
                assert self.legacy_embedder is not None
                masked_scalar = (cond_norm * mask).unsqueeze(-1)
                ctx = self.legacy_embedder(masked_scalar).unsqueeze(1).to(dtype=x.dtype)
                unet_x = torch.cat([x, *z_extra_list], dim=1) if z_extra_list else x
                return self.unet(x=unet_x, timesteps=timesteps, context=ctx)

            unet_in = _build_spatial_cond_input(
                x=x,
                cond_norm=cond_norm,
                mask=mask,
                z_extra_list=z_extra_list,
                is_multimodal=False,
            )
            packed_labels = torch.stack([cond_norm, mask], dim=-1)
            return self.unet(x=unet_in, timesteps=timesteps, class_labels=packed_labels)

        mats = (
            torch.zeros(b, device=x.device, dtype=torch.long)
            if material_ids is None
            else material_ids.view(b).to(device=x.device, dtype=torch.long)
        )
        vox = (
            self.ref_voxel_size_um.expand(b).to(device=x.device, dtype=torch.float32)
            if voxel_sizes is None
            else voxel_sizes.view(b).to(device=x.device, dtype=torch.float32)
        )
        log_vox = self.normalize_voxel_size(vox)

        mat_span = max(1, self.num_materials - 1)
        mat_norm = (
            2.0 * (mats.float() / float(mat_span)) - 1.0
            if self.num_materials > 1
            else torch.zeros_like(cond_norm)
        )

        ctx_mask = torch.ones_like(mask) if self.cfg_mode == "load_only" else mask
        if self.conditioning_mode == "legacy_crossattn":
            assert self.legacy_embedder is not None
            vec = torch.stack([cond_norm * mask, mat_norm * ctx_mask, log_vox * ctx_mask], dim=-1)
            ctx = self.legacy_embedder(vec).unsqueeze(1).to(dtype=x.dtype)
            unet_x = torch.cat([x, *z_extra_list], dim=1) if z_extra_list else x
            return self.unet(x=unet_x, timesteps=timesteps, context=ctx)

        unet_in = _build_spatial_cond_input(
            x=x,
            cond_norm=cond_norm,
            mask=mask,
            z_extra_list=z_extra_list,
            is_multimodal=True,
            log_vox=log_vox,
            mat_norm=mat_norm,
            ctx_mask=ctx_mask,
            use_ordinal_material_channel=self.use_ordinal_material_channel,
        )
        packed_mm = torch.stack([cond_norm, mats.float(), log_vox, mask], dim=-1)
        return self.unet(x=unet_in, timesteps=timesteps, class_labels=packed_mm)

    def forward_cfg(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        load_values: torch.Tensor,
        guidance_scale: float = 1.0,
        material_ids: torch.Tensor | None = None,
        voxel_sizes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Classifier-free guided prediction combining conditional and unconditional passes."""
        b = x.shape[0]
        if abs(guidance_scale - 1.0) < 1e-6:
            ones = torch.ones(b, device=x.device, dtype=torch.float32)
            return self.forward(
                x,
                timesteps,
                load_values,
                cond_mask=ones,
                material_ids=material_ids,
                voxel_sizes=voxel_sizes,
            )

        x_cat = torch.cat([x, x], dim=0)
        t_cat = torch.cat([timesteps, timesteps], dim=0)
        loads_cat = torch.cat([load_values.view(b), load_values.view(b)], dim=0)
        mats_cat = (
            torch.cat([material_ids.view(b), material_ids.view(b)], dim=0)
            if material_ids is not None
            else None
        )
        vox_cat = (
            torch.cat([voxel_sizes.view(b), voxel_sizes.view(b)], dim=0)
            if voxel_sizes is not None
            else None
        )
        mask_cat = torch.cat(
            [
                torch.ones(b, device=x.device, dtype=torch.float32),
                torch.zeros(b, device=x.device, dtype=torch.float32),
            ],
            dim=0,
        )
        pred_both = self.forward(
            x_cat,
            t_cat,
            loads_cat,
            cond_mask=mask_cat,
            material_ids=mats_cat,
            voxel_sizes=vox_cat,
        )
        pred_cond, pred_uncond = pred_both.chunk(2, dim=0)
        return pred_uncond + guidance_scale * (pred_cond - pred_uncond)


class EMAModel:
    """Exponential Moving Average of model parameters with early-step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.9995) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.num_updates = 0
        self.shadow_model = copy.deepcopy(model).eval()
        for p in self.shadow_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for s_param, param in zip(self.shadow_model.parameters(), model.parameters()):
            s_param.lerp_(param.detach().to(s_param.dtype), 1.0 - eff_decay)
        for s_buf, buf in zip(self.shadow_model.buffers(), model.buffers()):
            s_buf.copy_(buf.detach())

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_state_dict": self.shadow_model.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.decay = _as_float(state["decay"])
        self.num_updates = _as_int(state["num_updates"])
        sd = state["shadow_state_dict"]
        assert isinstance(sd, Mapping)
        self.shadow_model.load_state_dict(dict(sd))


def _as_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return float(val)
    return default


def _as_int(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        return int(val)
    return default


def infer_use_ordinal_material_channel(saved_payload: Mapping[str, object]) -> bool:
    """Resolve `use_ordinal_material_channel` from checkpoint config or state_dict input channels."""
    cfg = saved_payload.get("config", {})
    if isinstance(cfg, Mapping) and "use_ordinal_material_channel" in cfg:
        return bool(cfg["use_ordinal_material_channel"])

    num_phases = _as_int(cfg.get("num_phases", 2), 2) if isinstance(cfg, Mapping) else 2
    z_extra = 1 if (isinstance(cfg, Mapping) and bool(cfg.get("use_z_coord_channel", False))) else 0
    data_ch = 1 if num_phases == 2 else 2
    model_sd = saved_payload.get("model", {})
    if isinstance(model_sd, Mapping):
        for k, v in model_sd.items():
            if str(k).endswith("conv_in.conv.weight") and isinstance(v, torch.Tensor) and v.ndim == 5:
                return int(v.shape[1]) == data_ch + 4 + z_extra
    return False


def save_ema_safetensors(
    ema_or_model: EMAModel | nn.Module,
    config: Mapping[str, object],
    target_path: Path,
    extra_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Export self-contained, pickle-free `.safetensors` inference weights with embedded JSON config."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    raw_sd = (
        ema_or_model.shadow_model.state_dict()
        if isinstance(ema_or_model, EMAModel)
        else ema_or_model.state_dict()
    )
    tensors = {k: v.detach().cpu().contiguous() for k, v in raw_sd.items()}
    meta: dict[str, str] = {
        "format": "porousdiff_safetensors_v1",
        "weight_source": "EMA" if isinstance(ema_or_model, EMAModel) else "model",
        "config_json": json.dumps(dict(config)),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    safetensors_save_file(tensors, str(tmp_path), metadata=meta)
    tmp_path.replace(target_path)
    return target_path


def load_checkpoint_payload(
    checkpoint_path: Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    """Load either a pickle-free `.safetensors` export or a training `.pth` checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.suffix.lower() == ".safetensors":
        tensors: dict[str, torch.Tensor] = {}
        dev_str = str(map_location) if not isinstance(map_location, str) else map_location
        dev_target = dev_str if dev_str.startswith("cuda") else "cpu"
        with safe_open(str(ckpt_path), framework="pt", device=dev_target) as handle:
            meta = handle.metadata() or {}
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
        cfg_raw = meta.get("config_json", "")
        if cfg_raw:
            cfg = json.loads(cfg_raw)
        else:
            sidecar = ckpt_path.with_name("config.json")
            cfg = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        return {
            "config": cfg,
            "safetensors_state_dict": tensors,
            "weight_source": meta.get("weight_source", "EMA"),
        }
    return dict(torch.load(ckpt_path, map_location=map_location, weights_only=False))


def build_trained_unet_from_payload(
    saved_payload: Mapping[str, object],
    device: torch.device,
    prefer_ema: bool = True,
    use_flash_attention: bool | None = None,
) -> tuple[ContinuousLoadConditionedUNet, str]:
    """Instantiate `ContinuousLoadConditionedUNet` from checkpoint config and load EMA or raw weights."""
    cfg = saved_payload["config"]
    assert isinstance(cfg, Mapping)
    raw_channels = cfg["channels"]
    raw_attn = cfg["attention_levels"]
    assert isinstance(raw_channels, Sequence) and isinstance(raw_attn, Sequence)
    channels = [int(c) for c in raw_channels]
    attn_levels = [bool(a) for a in raw_attn]
    flash = (device.type == "cuda") if use_flash_attention is None else bool(use_flash_attention)
    model = ContinuousLoadConditionedUNet(
        channels=channels,
        attention_levels=attn_levels,
        num_res_blocks=_as_int(cfg["num_res_blocks"], 2),
        norm_num_groups=_as_int(cfg["norm_groups"], 16),
        load_min=_as_float(cfg["load_min"]),
        load_max=_as_float(cfg["load_max"]),
        use_flash_attention=flash,
        conditioning_mode=str(cfg.get("conditioning_mode", "multiscale_fourier")),
        fourier_max_period=_as_float(cfg.get("fourier_max_period", 16.0), 16.0),
        num_phases=_as_int(cfg.get("num_phases", 2), 2),
        num_materials=_as_int(cfg.get("num_materials", 1), 1),
        ref_voxel_size_um=_as_float(cfg.get("ref_voxel_size_um", 1.0), 1.0),
        use_ordinal_material_channel=infer_use_ordinal_material_channel(saved_payload),
        use_z_coord_channel=bool(cfg.get("use_z_coord_channel", False)),
        cfg_mode=str(cfg.get("cfg_mode", "all")),
    ).to(device)

    if "safetensors_state_dict" in saved_payload:
        st_sd = saved_payload["safetensors_state_dict"]
        assert isinstance(st_sd, Mapping)
        model.load_state_dict(dict(st_sd))
        ws = str(saved_payload.get("weight_source", "EMA"))
        return model.eval(), ws

    if prefer_ema and "ema" in saved_payload:
        ema_sd = saved_payload["ema"]
        assert isinstance(ema_sd, Mapping)
        ema = EMAModel(model)
        ema.load_state_dict(ema_sd)
        return ema.shadow_model.to(device).eval(), "EMA"

    raw_sd = saved_payload["model"]
    assert isinstance(raw_sd, Mapping)
    model.load_state_dict(dict(raw_sd))
    return model.eval(), "raw"


