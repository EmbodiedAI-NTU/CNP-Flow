"""Variational UNet noise encoder for x0 prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int, target: int = 32) -> int:
    for g in range(min(target, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResBlockNoTime(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        normed = self.norm(x)
        qkv = self.qkv(normed).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = (c // self.num_heads) ** -0.5
        attn = torch.einsum("bhdn,bhdm->bhnm", q, k) * scale
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class NoiseEncoder(nn.Module):
    """Predict Gaussian parameters for noise x0 conditioned on (t-2, t-1)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_ch: int = 64,
        ch_mult: tuple[int, ...] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (2,),
        dropout: float = 0.1,
        resolution: int = 8,
        bottleneck_noise_scale: float = 0.01,
    ):
        super().__init__()
        self.bottleneck_noise_scale = float(bottleneck_noise_scale)
        num_levels = len(ch_mult)

        self.conv_in = nn.Conv2d(in_channels, base_ch, 3, padding=1)

        # Delta-t projection: same log→MLP as VFR's time_projection
        self.dist_projection = nn.Sequential(
            nn.Linear(1, 256),
            nn.ReLU(),
            nn.Linear(256, base_ch),
        )

        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        self.down_samples = nn.ModuleList()

        channels_list = []
        ch = base_ch
        cur_res = resolution

        for level in range(num_levels):
            out_ch = base_ch * ch_mult[level]
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            for _ in range(num_res_blocks):
                level_blocks.append(ResBlockNoTime(ch, out_ch, dropout))
                ch = out_ch
                level_attns.append(AttentionBlock(ch) if cur_res in attn_resolutions else nn.Identity())
                channels_list.append(ch)

            self.down_blocks.append(level_blocks)
            self.down_attns.append(level_attns)

            if level < num_levels - 1:
                self.down_samples.append(Downsample(ch))
                channels_list.append(ch)
                cur_res //= 2

        self.mid_block1 = ResBlockNoTime(ch, ch, dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_block2 = ResBlockNoTime(ch, ch, dropout)

        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for level in reversed(range(num_levels)):
            out_ch = base_ch * ch_mult[level]
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            for _ in range(num_res_blocks):
                skip_ch = channels_list.pop()
                level_blocks.append(ResBlockNoTime(ch + skip_ch, out_ch, dropout))
                ch = out_ch
                level_attns.append(AttentionBlock(ch) if cur_res in attn_resolutions else nn.Identity())

            self.up_blocks.append(level_blocks)
            self.up_attns.append(level_attns)

            if level > 0:
                _ = channels_list.pop()
                self.up_samples.append(Upsample(ch))
                cur_res *= 2
            else:
                self.up_samples.append(nn.Identity())

        self.norm_out = nn.GroupNorm(_num_groups(ch), ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, condition: torch.Tensor, index_distances: torch.Tensor | None = None) -> torch.Tensor:
        b = condition.shape[0]
        h = self.conv_in(condition)

        if getattr(self, "use_dist_projection", True):
            if index_distances is None:
                index_distances = torch.ones(b, device=condition.device, dtype=condition.dtype)
            dist_emb = self.dist_projection(
                torch.log(index_distances.to(dtype=h.dtype)).unsqueeze(1)
            )  # [B, base_ch]
            h = h + dist_emb.unsqueeze(-1).unsqueeze(-1)

        skips = []

        for level, (blocks, attns) in enumerate(zip(self.down_blocks, self.down_attns)):
            for block, attn in zip(blocks, attns):
                h = attn(block(h))
                skips.append(h)
            if level < len(self.down_blocks) - 1:
                h = self.down_samples[level](h)
                skips.append(h)

        h = self.mid_block1(h)
        h = self.mid_attn(h)
        if self.training and self.bottleneck_noise_scale > 0:
            h = h + self.bottleneck_noise_scale * torch.randn_like(h)
        h = self.mid_block2(h)

        for blocks, attns, upsample in zip(self.up_blocks, self.up_attns, self.up_samples):
            for block, attn in zip(blocks, attns):
                s = skips.pop()
                h = torch.cat([h, s], dim=1)
                h = attn(block(h))
            if not isinstance(upsample, nn.Identity):
                _ = skips.pop()
                h = upsample(h)

        return self.conv_out(F.silu(self.norm_out(h)))

    def get_distribution_params(self, condition: torch.Tensor,
                                index_distances: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mu_logvar = self.forward(condition, index_distances=index_distances)
        mu, log_var = mu_logvar.chunk(2, dim=1)
        return mu, log_var

    def sample(self, condition: torch.Tensor, deterministic: bool = False,
               index_distances: torch.Tensor | None = None) -> torch.Tensor:
        mu, log_var = self.get_distribution_params(condition, index_distances=index_distances)
        if deterministic:
            return mu
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(mu)
        return mu + std * eps
