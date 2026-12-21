"""Utilities for reverse ODE, noise encoder training, and FM fine-tuning."""

from __future__ import annotations

import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import imageio
import numpy as np
import torch
import yaml
from einops import rearrange
from torchdiffeq import odeint

from dataset.triplet_dataset import KTH64ShardIndex, build_video_split
from lutils.configuration import Configuration
from model import Model


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def _extract_model_state(ckpt_obj) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        return ckpt_obj["model"]
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
        return ckpt_obj["state_dict"]
    if isinstance(ckpt_obj, dict):
        return ckpt_obj
    raise RuntimeError(f"Unsupported checkpoint type: {type(ckpt_obj)}")


def load_river_model(config_path: str, model_ckpt: str, device: torch.device) -> tuple[Model, Configuration]:
    config = Configuration(config_path)
    model = Model(config=config["model"])

    ckpt = torch.load(model_ckpt, map_location="cpu", weights_only=False)
    state = strip_module_prefix(_extract_model_state(ckpt))
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def encode_frames_to_latents(model: Model, frames: torch.Tensor) -> torch.Tensor:
    """Encode BCHW or BNCHW frames to latents using model autoencoder."""
    if frames.dim() == 4:
        frames = frames.unsqueeze(1)
    b, n, c, h, w = frames.shape

    if model.config["autoencoder"]["type"] == "ours":
        latents = model.ae(frames).latents
    else:
        flat = rearrange(frames, "b n c h w -> (b n) c h w")
        flat_lat = model.ae.encode(flat)
        latents = rearrange(flat_lat, "(b n) c h w -> b n c h w", b=b, n=n)
    return latents


@torch.no_grad()
def decode_latents_to_frames(model: Model, latents: torch.Tensor) -> torch.Tensor:
    """Decode BC'H'W' or BN C'H'W' latents to image frames in [-1, 1]."""
    if latents.dim() == 4:
        latents = latents.unsqueeze(1)
    b, n, c, h, w = latents.shape

    flat = rearrange(latents, "b n c h w -> (b n) c h w")
    if model.config["autoencoder"]["type"] == "ours":
        frames = model.ae.backbone.decode_from_latents(flat)
    else:
        frames = model.ae.decode(flat)
    return rearrange(frames, "(b n) c h w -> b n c h w", b=b, n=n)


def _flow_velocity(
    model: Model,
    x_t: torch.Tensor,
    t: torch.Tensor,
    reference_latents: torch.Tensor,
    conditioning_latents: torch.Tensor,
    index_distances: torch.Tensor | None = None,
) -> torch.Tensor:
    if t.dim() == 0:
        timestamps = t.expand(x_t.shape[0])
    elif t.dim() == 1 and t.shape[0] == 1:
        timestamps = t.expand(x_t.shape[0])
    elif t.dim() == 1 and t.shape[0] == x_t.shape[0]:
        timestamps = t
    else:
        raise ValueError(f"Unsupported timestamp shape {tuple(t.shape)} for batch={x_t.shape[0]}")

    if index_distances is None:
        index_distances = torch.ones(x_t.shape[0], device=x_t.device, dtype=x_t.dtype)
    else:
        if index_distances.dim() == 0:
            index_distances = index_distances.expand(x_t.shape[0])
        if index_distances.dim() != 1 or index_distances.shape[0] != x_t.shape[0]:
            raise ValueError(
                f"index_distances must be shape [B={x_t.shape[0]}], got {tuple(index_distances.shape)}"
            )
        index_distances = index_distances.to(device=x_t.device, dtype=x_t.dtype)

    return model.vector_field_regressor(
        input_latents=x_t,
        reference_latents=reference_latents,
        conditioning_latents=conditioning_latents,
        index_distances=index_distances,
        timestamps=timestamps.to(device=x_t.device, dtype=x_t.dtype),
    )


@torch.no_grad()
def forward_ode_resample_cond(
    model: Model,
    x0: torch.Tensor,
    history_latents: torch.Tensor,
    num_steps: int,
    integration_method: str = "rk4",
    t_start: float = 0.0,
) -> torch.Tensor:
    """RIVER paper-spec generate_frames forward ODE: resample conditioning *inside* f(t,y).

    history_latents: [B, T, C, H, W]. reference=history[:,-1]; conditioning randomly
    drawn from [0, T-1) on every ODE evaluation (so RK4×n_steps yields ~4n resamples).
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    if integration_method not in {"rk4", "euler"}:
        raise ValueError(f"integration_method must be rk4/euler, got {integration_method}")
    if history_latents.dim() != 5:
        raise ValueError(f"history_latents must be [B,T,C,H,W]; got {tuple(history_latents.shape)}")

    b, T = history_latents.shape[0], history_latents.shape[1]
    higher_bound = T - 1  # exclusive upper (paper uses low=0, high=higher_bound)
    reference_latents = history_latents[:, -1]

    def f(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond_idx = torch.randint(low=0, high=max(1, higher_bound), size=(b,),
                                 device=y.device)
        gather_idx = cond_idx.view(b, 1, 1, 1, 1).expand(
            -1, 1, y.shape[1], y.shape[2], y.shape[3]
        )
        cond_lat = history_latents.gather(dim=1, index=gather_idx).squeeze(1)
        idx_dist = (higher_bound - cond_idx).to(device=y.device, dtype=y.dtype)
        idx_dist = idx_dist.clamp(min=1)
        return _flow_velocity(
            model=model,
            x_t=y,
            t=t,
            reference_latents=reference_latents,
            conditioning_latents=cond_lat,
            index_distances=idx_dist,
        )

    t_grid = torch.linspace(float(t_start), 1.0, max(1, int(num_steps)),
                            device=x0.device, dtype=x0.dtype)
    return odeint(f, x0, t=t_grid, method=integration_method)[-1]


@torch.no_grad()
def forward_ode_from_noise(
    model: Model,
    x0: torch.Tensor,
    reference_latents: torch.Tensor,
    conditioning_latents: torch.Tensor,
    num_steps: int,
    index_distances: torch.Tensor | None = None,
    integration_method: str = "rk4",
    t_start: float = 0.0,
) -> torch.Tensor:
    """Forward ODE from x0 at time t_start (default 0) to x1 at t=1.

    For warm-start: caller should pre-blend x0 = (1-t_start)*noise + t_start*target_side
    (linear FM path) and pass t_start > 0 so the integrator respects the path.
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    if integration_method not in {"rk4", "euler"}:
        raise ValueError(f"integration_method must be rk4/euler, got {integration_method}")
    if not 0.0 <= t_start < 1.0:
        raise ValueError(f"t_start must be in [0, 1), got {t_start}")

    integration_points = max(1, int(num_steps))
    t_grid = torch.linspace(float(t_start), 1.0, integration_points, device=x0.device, dtype=x0.dtype)

    def f(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _flow_velocity(
            model=model,
            x_t=y,
            t=t,
            reference_latents=reference_latents,
            conditioning_latents=conditioning_latents,
            index_distances=index_distances,
        )

    return odeint(f, x0, t=t_grid, method=integration_method)[-1]


@torch.no_grad()
def reverse_ode_to_noise(
    model: Model,
    x1: torch.Tensor,
    reference_latents: torch.Tensor,
    conditioning_latents: torch.Tensor,
    num_steps: int,
    integration_method: str = "euler",
    index_distances: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reverse ODE from x1 (t=1) to x0 (t=0). Supports euler/rk4."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    if integration_method not in {"rk4", "euler"}:
        raise ValueError(f"integration_method must be rk4/euler, got {integration_method}")

    if integration_method == "euler":
        x = x1.clone()
        dt = 1.0 / float(num_steps)
        for i in range(num_steps):
            t = torch.full((x.shape[0],), 1.0 - i * dt, device=x.device, dtype=x.dtype)
            v = _flow_velocity(model, x, t, reference_latents, conditioning_latents,
                               index_distances=index_distances)
            x = x - v * dt
        return x

    integration_points = max(1, int(num_steps))
    t_grid = torch.linspace(1.0, 0.0, integration_points, device=x1.device, dtype=x1.dtype)

    def f(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _flow_velocity(
            model=model,
            x_t=y,
            t=t,
            reference_latents=reference_latents,
            conditioning_latents=conditioning_latents,
            index_distances=index_distances,
        )

    return odeint(f, x1, t=t_grid, method=integration_method)[-1]


@torch.no_grad()
def _to_01(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) / 2.0).clamp(0, 1)


@torch.no_grad()
def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute SRVP-style PSNR on tensors in [-1, 1] mapped to [0, 1]."""
    pred01 = ((pred + 1.0) / 2.0).clamp(0, 1)
    tgt01 = ((target + 1.0) / 2.0).clamp(0, 1)
    mse = torch.mean((pred01 - tgt01) ** 2).clamp_min(1e-10)
    return float((10.0 * torch.log10(1.0 / mse)).item())


@torch.no_grad()
def psnr_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred01 = _to_01(pred)
    tgt01 = _to_01(target)
    mse = torch.mean((pred01 - tgt01) ** 2, dim=(1, 2, 3)).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


@lru_cache(maxsize=1)
def _load_srvp_ssim_loss():
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from metrics.ssim import ssim_loss  # type: ignore

    return ssim_loss


@lru_cache(maxsize=1)
def _load_srvp_fvd_fn():
    # TF2-eager port of SRVP's FVD (see metrics/__init__.py).
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from metrics.score import fvd as srvp_fvd  # type: ignore

    return srvp_fvd


@torch.no_grad()
def ssim_per_sample_per_frame_srvp(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """SRVP-style SSIM wrapper.

    Args:
        pred: [B, T, C, H, W] in [-1, 1]
        target: [B, T, C, H, W] in [-1, 1]
    Returns:
        [B, T] frame-wise SSIM averaged over channels, matching SRVP test.py.
    """
    ssim_loss = _load_srvp_ssim_loss()
    pred01 = _to_01(pred).permute(1, 0, 2, 3, 4).contiguous()  # [T, B, C, H, W]
    tgt01 = _to_01(target).permute(1, 0, 2, 3, 4).contiguous()  # [T, B, C, H, W]

    nt, bsz = pred01.shape[0], pred01.shape[1]
    img_shape = pred01.shape[2:]  # [C, H, W]
    ssim = ssim_loss(
        pred01.view(nt * bsz, *img_shape),
        tgt01.view(nt * bsz, *img_shape),
        max_val=1.0,
        reduction="none",
    )
    # [T, B, C] then average channels -> [T, B]
    ssim_tbc = ssim.mean(dim=[2, 3]).view(nt, bsz, img_shape[0])
    ssim_tb = ssim_tbc.mean(dim=2)
    return ssim_tb.permute(1, 0).contiguous()


@torch.no_grad()
def fvd_srvp_from_btchw(real_btchw01: torch.Tensor, fake_btchw01: torch.Tensor) -> float:
    """Compute SRVP FVD on [B,T,C,H,W] tensors in [0,1]. Supports asymmetric B."""
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from metrics.score import fvd_asymmetric
    real_tbchw = real_btchw01.permute(1, 0, 2, 3, 4).contiguous().cpu()
    fake_tbchw = fake_btchw01.permute(1, 0, 2, 3, 4).contiguous().cpu()
    return float(fvd_asymmetric(real_tbchw, fake_tbchw))


def frame_to_tensor(frame: np.ndarray, crop_size: int) -> torch.Tensor:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
    else:
        raise ValueError(f"Unsupported frame shape: {arr.shape}")

    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0
    _, h, w = t.shape
    if crop_size > h or crop_size > w:
        raise ValueError(f"crop_size={crop_size} larger than frame size {(h, w)}")
    if crop_size < h or crop_size < w:
        top = (h - crop_size) // 2
        left = (w - crop_size) // 2
        t = t[:, top : top + crop_size, left : left + crop_size]
    return t


def tensor_to_uint8_video(frames_tchw: torch.Tensor) -> np.ndarray:
    # [T, C, H, W] in [-1,1] -> [T, H, W, C] uint8
    arr = (((torch.clamp(frames_tchw, -1.0, 1.0) + 1.0) / 2.0) * 255.0).to(torch.uint8).cpu().numpy()
    return np.transpose(arr, (0, 2, 3, 1))


def write_video_file(frames_thwc: np.ndarray, out_path: Path, fps: int, scale: int = 1):
    if scale > 1:
        frames_thwc = np.repeat(np.repeat(frames_thwc, scale, axis=1), scale, axis=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix.lower() == ".mp4":
        imageio.mimwrite(
            str(out_path),
            frames_thwc,
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
        )
        return str(out_path)

    if out_path.suffix.lower() == ".gif":
        imageio.mimwrite(str(out_path), frames_thwc, fps=fps)
        return str(out_path)

    if out_path.suffix.lower() not in {".mp4", ".gif"}:
        gif_path = out_path.with_suffix(".gif")
        imageio.mimwrite(str(gif_path), frames_thwc, fps=fps)
        return str(gif_path)


@torch.no_grad()
def _autoregressive_rollout(
    model: Model,
    encoder,
    history: torch.Tensor,
    gt_future: torch.Tensor,
    noise_mode: str,
    conditioning_mode: str,
    nfe: int,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Roll out frames autoregressively from a history window.

    Args:
        history: (1, H, C, H_lat, W_lat) in model latent space where H >= 2
        gt_future: (1, T, C, H, W) in model latent space
    Returns:
        psnr_steps: (T,) on decoded image space should be computed externally.
    """
    if noise_mode not in {"mean", "sample", "random"}:
        raise ValueError(f"Unsupported noise_mode: {noise_mode}")
    if conditioning_mode not in {"tminus2", "random_prev"}:
        raise ValueError(f"Unsupported conditioning_mode: {conditioning_mode}")

    pred_chunks: List[torch.Tensor] = []
    total_steps = gt_future.shape[1]

    for _ in range(total_steps):
        ref_lat = history[:, -1]
        if conditioning_mode == "tminus2":
            cond_lat = history[:, -2]
            index_distances = torch.ones(history.shape[0], device=history.device, dtype=history.dtype)
        else:
            max_idx = history.shape[1] - 2
            b = history.shape[0]
            idx = torch.randint(low=0, high=max_idx + 1, size=(b,), generator=rng, device="cpu")
            idx = idx.to(device=history.device, dtype=torch.long)
            gather_idx = idx.view(b, 1, 1, 1, 1).expand(-1, 1, history.shape[2], history.shape[3], history.shape[4])
            cond_lat = history.gather(dim=1, index=gather_idx).squeeze(1)
            ref_idx = history.shape[1] - 1
            index_distances = (ref_idx - idx).to(device=history.device, dtype=history.dtype)
        cond = torch.cat([cond_lat, ref_lat], dim=1)

        if noise_mode == "random":
            x0 = torch.randn(ref_lat.shape, generator=rng, device="cpu", dtype=torch.float32).to(
                device=ref_lat.device, dtype=ref_lat.dtype
            )
        else:
            x0 = encoder.sample(cond, deterministic=(noise_mode == "mean"))
        pred = forward_ode_from_noise(
            model=model,
            x0=x0,
            reference_latents=ref_lat,
            conditioning_latents=cond_lat,
            num_steps=nfe,
            index_distances=index_distances,
            integration_method="rk4",
        )
        pred_chunks.append(pred.unsqueeze(1))
        history = torch.cat([history, pred.unsqueeze(1)], dim=1)

    return torch.cat(pred_chunks, dim=1)


@torch.no_grad()
def run_autoregressive_eval(
    model: Model,
    encoder,
    data_root: str,
    crop_size: int,
    split: str,
    val_videos: int,
    split_seed: int,
    context_frames: int,
    predict_frames: int,
    nfe: int,
    noise_mode: str,
    max_videos: int,
    conditioning_mode: str = "tminus2",
    random_seed: int | None = None,
    batch_size: int = 1,
    output_json: str | None = None,
    save_videos: bool = False,
    video_dir: str | None = None,
    video_fps: int = 8,
    video_scale: int = 1,
    video_ext: str = "mp4",
) -> Dict[str, float]:
    if split not in {"train", "val", "srvp_test"}:
        raise ValueError(f"split must be train/val/srvp_test, got {split}")
    if context_frames < 1:
        raise ValueError("context_frames must be >= 1")
    # Note: with context_frames=1 we duplicate the single frame (paper-Section-4.3 style
    # "video generation": predict the rest from one frame), so cond=ref initially.
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if noise_mode not in {"mean", "sample", "random"}:
        raise ValueError(f"noise_mode must be one of mean/sample/random, got {noise_mode}")
    if conditioning_mode not in {"tminus2", "random_prev"}:
        raise ValueError(f"conditioning_mode must be one of tminus2/random_prev, got {conditioning_mode}")
    if random_seed is None:
        random_seed = int(split_seed)
    rng: torch.Generator | None = None
    if conditioning_mode == "random_prev" or noise_mode == "random":
        rng = torch.Generator(device="cpu")
        rng.manual_seed(int(random_seed))

    index = KTH64ShardIndex(data_root)
    needed = context_frames + predict_frames
    sample_specs: List[Tuple[int, int]] = []

    if split == "srvp_test":
        target_size = int(max_videos) if max_videos > 0 else 1000
        sample_specs = build_srvp_kth_sample_specs(
            data_root=data_root,
            seq_len=needed,
            size=target_size,
            seed=split_seed,
        )
    else:
        train_ids, val_ids = build_video_split(len(index), val_videos=val_videos, split_seed=split_seed)
        video_ids = train_ids if split == "train" else val_ids
        video_ids = [vid for vid in video_ids if index.get_video_length(vid) >= needed]
        if max_videos > 0:
            video_ids = video_ids[:max_videos]
        sample_specs = [(int(vid), 0) for vid in video_ids]

    if not sample_specs:
        raise RuntimeError(f"No eligible samples for split={split}, needed_len={needed}")

    per_video = []
    per_step_sum = torch.zeros(predict_frames, dtype=torch.float64)
    saved_video_count = 0
    if save_videos:
        if video_dir is not None:
            resolved_video_dir = Path(video_dir)
        elif output_json is not None:
            resolved_video_dir = Path(output_json).parent / "videos"
        else:
            resolved_video_dir = Path("results") / "autoregressive_videos"
        resolved_video_dir.mkdir(parents=True, exist_ok=True)
    else:
        resolved_video_dir = None

    device = next(model.parameters()).device
    for start in range(0, len(sample_specs), batch_size):
        batch_specs = sample_specs[start : start + batch_size]
        frames_list: List[torch.Tensor] = []
        for vid, start_idx in batch_specs:
            ref = index.video_refs[vid]
            f = index._get_file(ref.shard_idx)
            g = f[ref.video_key]
            frames = torch.stack(
                [frame_to_tensor(g[str(start_idx + i)][()], crop_size) for i in range(needed)],
                dim=0,
            )
            frames_list.append(frames)

        frames_batch = torch.stack(frames_list, dim=0).to(device)
        latents = encode_frames_to_latents(model, frames_batch)
        history = latents[:, :context_frames]
        gt_future = latents[:, context_frames : context_frames + predict_frames]

        pred_future = _autoregressive_rollout(
            model=model,
            encoder=encoder,
            history=history,
            gt_future=gt_future,
            noise_mode=noise_mode,
            conditioning_mode=conditioning_mode,
            nfe=nfe,
            rng=rng,
        )

        pred_img_seq = decode_latents_to_frames(model, pred_future)
        gt_img_seq = decode_latents_to_frames(model, gt_future)
        pred_img = pred_img_seq.reshape(-1, pred_img_seq.shape[2], pred_img_seq.shape[3], pred_img_seq.shape[4])
        gt_img = gt_img_seq.reshape(-1, gt_img_seq.shape[2], gt_img_seq.shape[3], gt_img_seq.shape[4])
        step_psnr = psnr_per_sample(pred_img, gt_img).reshape(pred_img_seq.shape[0], predict_frames).cpu()
        per_step_sum += step_psnr.double().sum(dim=0)
        per_video.extend(step_psnr.mean(dim=1).tolist())

        if save_videos and resolved_video_dir is not None:
            mode_tag = f"{noise_mode}_{conditioning_mode}"
            for i, (vid, _) in enumerate(batch_specs):
                pred_np = tensor_to_uint8_video(pred_img_seq[i])
                gt_np = tensor_to_uint8_video(gt_img_seq[i])
                cmp_np = np.concatenate([gt_np, pred_np], axis=2)

                write_video_file(
                    pred_np,
                    resolved_video_dir / f"v{vid:05d}_{mode_tag}_pred.{video_ext}",
                    fps=video_fps,
                    scale=video_scale,
                )
                write_video_file(
                    gt_np,
                    resolved_video_dir / f"v{vid:05d}_{mode_tag}_gt.{video_ext}",
                    fps=video_fps,
                    scale=video_scale,
                )
                write_video_file(
                    cmp_np,
                    resolved_video_dir / f"v{vid:05d}_{mode_tag}_cmp.{video_ext}",
                    fps=video_fps,
                    scale=video_scale,
                )
                saved_video_count += 1

    per_step = (per_step_sum / len(sample_specs)).tolist()
    summary = {
        "split": split,
        "noise_mode": noise_mode,
        "conditioning_mode": conditioning_mode,
        "nfe": int(nfe),
        "num_videos": int(len(sample_specs)),
        "context_frames": int(context_frames),
        "predict_frames": int(predict_frames),
        "eval_batch_size": int(batch_size),
        "psnr_mean": float(np.mean(per_video)),
        "psnr_std": float(np.std(per_video)),
        "psnr_per_timestep": [float(x) for x in per_step],
        "saved_video_count": int(saved_video_count),
        "video_dir": str(resolved_video_dir) if resolved_video_dir is not None else "",
    }

    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


@torch.no_grad()
def run_autoregressive_eval_multi_modes(
    model: Model,
    encoder,
    data_root: str,
    crop_size: int,
    split: str,
    val_videos: int,
    split_seed: int,
    context_frames: int,
    predict_frames: int,
    nfe: int,
    mode_specs: List[Dict[str, Any]],
    max_videos: int,
    batch_size: int = 1,
    modes_per_batch: int = 1,
    save_videos: bool = False,
    save_max_videos_per_mode: int = 0,
    save_max_videos_total: int = 0,
    video_fps: int = 8,
    video_scale: int = 1,
    video_ext: str = "mp4",
    progress_prefix: str = "",
    sample_offset: int = 0,
    sample_stride: int = 1,
    save_fvd_tensors_dir: str = "",
    warmstart_t: float = 0.0,
    resample_cond_per_step: bool = False,
) -> Dict[str, Dict[str, Any]]:
    if not mode_specs:
        raise ValueError("mode_specs must not be empty")
    if split not in {"train", "val", "srvp_test"}:
        raise ValueError(f"split must be train/val/srvp_test, got {split}")
    if context_frames < 1:
        raise ValueError("context_frames must be >= 1")
    # Note: with context_frames=1 we duplicate the single frame (paper-Section-4.3 style
    # "video generation": predict the rest from one frame), so cond=ref initially.
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if modes_per_batch <= 0:
        raise ValueError(f"modes_per_batch must be > 0, got {modes_per_batch}")

    index = KTH64ShardIndex(data_root)
    needed = context_frames + predict_frames
    sample_specs: List[Tuple[int, int]] = []
    if split == "srvp_test":
        target_size = int(max_videos) if max_videos > 0 else 1000
        sample_specs = build_srvp_kth_sample_specs(
            data_root=data_root,
            seq_len=needed,
            size=target_size,
            seed=split_seed,
        )
    else:
        train_ids, val_ids = build_video_split(len(index), val_videos=val_videos, split_seed=split_seed)
        video_ids = train_ids if split == "train" else val_ids
        video_ids = [vid for vid in video_ids if index.get_video_length(vid) >= needed]
        if max_videos > 0:
            video_ids = video_ids[:max_videos]
        sample_specs = [(int(vid), 0) for vid in video_ids]
    if sample_stride > 1 or sample_offset > 0:
        if sample_stride <= 0:
            raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")
        sample_specs = sample_specs[sample_offset::sample_stride]
    if not sample_specs:
        raise RuntimeError(f"No eligible samples for split={split}, needed_len={needed}")

    # FVD uses SRVP's original TensorFlow-based implementation; degrade gracefully if unavailable.
    fvd_enabled = False
    fvd_unavailable_reason = ""
    if len(sample_specs) >= 16:
        try:
            _load_srvp_fvd_fn()
            fvd_enabled = True
        except Exception as exc:  # pragma: no cover - depends on runtime deps (tf/tfhub/tf1 APIs)
            fvd_unavailable_reason = f"{type(exc).__name__}: {exc}"
    else:
        fvd_unavailable_reason = f"requires at least 16 samples, got {len(sample_specs)}"

    mode_cfgs: Dict[str, Dict[str, Any]] = {}
    mode_names: List[str] = []
    per_video: Dict[str, List[float]] = {}
    per_video_ssim: Dict[str, List[float]] = {}
    per_step_sum: Dict[str, torch.Tensor] = {}
    per_step_sum_ssim: Dict[str, torch.Tensor] = {}
    saved_video_count: Dict[str, int] = {}
    resolved_video_dir: Dict[str, Path | None] = {}
    pred_videos_for_fvd: Dict[str, List[torch.Tensor]] = {}
    for spec in mode_specs:
        name = str(spec["name"])
        noise_mode = str(spec["noise_mode"])
        conditioning_mode = str(spec["conditioning_mode"])
        if noise_mode not in {"mean", "sample", "random"}:
            raise ValueError(f"noise_mode must be one of mean/sample/random, got {noise_mode}")
        if conditioning_mode not in {"tminus2", "random_prev"}:
            raise ValueError(f"conditioning_mode must be one of tminus2/random_prev, got {conditioning_mode}")
        random_seed = int(spec.get("random_seed", split_seed))
        rng: torch.Generator | None = None
        if conditioning_mode == "random_prev" or noise_mode == "random":
            rng = torch.Generator(device="cpu")
            rng.manual_seed(random_seed)

        out_json = spec.get("output_json")
        out_json = str(out_json) if out_json is not None and str(out_json) != "" else None
        out_video_dir = spec.get("video_dir")
        out_video_dir = str(out_video_dir) if out_video_dir is not None and str(out_video_dir) != "" else None

        if save_videos:
            if out_video_dir is not None:
                video_dir_path = Path(out_video_dir)
            elif out_json is not None:
                video_dir_path = Path(out_json).parent / "videos"
            else:
                video_dir_path = Path("results") / "autoregressive_videos" / name
            video_dir_path.mkdir(parents=True, exist_ok=True)
        else:
            video_dir_path = None

        mode_names.append(name)
        mode_cfgs[name] = {
            "noise_mode": noise_mode,
            "conditioning_mode": conditioning_mode,
            "random_seed": random_seed,
            "rng": rng,
            "output_json": out_json,
        }
        per_video[name] = []
        per_video_ssim[name] = []
        per_step_sum[name] = torch.zeros(predict_frames, dtype=torch.float64)
        per_step_sum_ssim[name] = torch.zeros(predict_frames, dtype=torch.float64)
        saved_video_count[name] = 0
        resolved_video_dir[name] = video_dir_path
        pred_videos_for_fvd[name] = []

    real_videos_for_fvd: List[torch.Tensor] = []
    saved_video_count_total = 0

    device = next(model.parameters()).device
    num_sample_batches = (len(sample_specs) + batch_size - 1) // batch_size
    mode_groups = [mode_names[i : i + modes_per_batch] for i in range(0, len(mode_names), modes_per_batch)]
    num_mode_groups = len(mode_groups)

    for batch_idx, start in enumerate(range(0, len(sample_specs), batch_size)):
        batch_specs = sample_specs[start : start + batch_size]
        frames_list: List[torch.Tensor] = []
        for vid, start_idx in batch_specs:
            ref = index.video_refs[vid]
            f = index._get_file(ref.shard_idx)
            g = f[ref.video_key]
            frames = torch.stack(
                [frame_to_tensor(g[str(start_idx + i)][()], crop_size) for i in range(needed)],
                dim=0,
            )
            frames_list.append(frames)

        frames_batch = torch.stack(frames_list, dim=0).to(device)
        latents = encode_frames_to_latents(model, frames_batch)
        history_base = latents[:, :context_frames]
        gt_future = latents[:, context_frames : context_frames + predict_frames]
        gt_img_seq = decode_latents_to_frames(model, gt_future)
        gt_img = gt_img_seq.reshape(-1, gt_img_seq.shape[2], gt_img_seq.shape[3], gt_img_seq.shape[4])
        if fvd_enabled:
            real_videos_for_fvd.append(_to_01(gt_img_seq).cpu())

        gt_np_cache: List[np.ndarray] | None = None
        if save_videos:
            gt_np_cache = [tensor_to_uint8_video(gt_img_seq[i]) for i in range(gt_img_seq.shape[0])]

        for group_idx, group_modes in enumerate(mode_groups):
            if progress_prefix:
                print(
                    f"{progress_prefix} batch {batch_idx + 1}/{num_sample_batches} "
                    f"group {group_idx + 1}/{num_mode_groups} start modes={','.join(group_modes)}",
                    flush=True,
                )

            mode_histories = [history_base.clone() for _ in group_modes]
            mode_pred_chunks: List[List[torch.Tensor]] = [[] for _ in group_modes]

            for _ in range(predict_frames):
                x0_list: List[torch.Tensor] = []
                ref_list: List[torch.Tensor] = []
                cond_list: List[torch.Tensor] = []
                idxdist_list: List[torch.Tensor] = []

                for mode_i, mode_name in enumerate(group_modes):
                    cfg = mode_cfgs[mode_name]
                    noise_mode = str(cfg["noise_mode"])
                    conditioning_mode = str(cfg["conditioning_mode"])
                    rng = cfg["rng"]
                    history = mode_histories[mode_i]
                    b = history.shape[0]

                    ref_lat = history[:, -1]
                    if history.shape[1] == 1:
                        # Section-4.3 style bootstrap: only 1 frame, duplicate as cond
                        cond_lat = ref_lat
                        idx_dist = torch.ones(b, device=history.device, dtype=history.dtype)
                    elif conditioning_mode == "tminus2":
                        cond_lat = history[:, -2]
                        idx_dist = torch.ones(b, device=history.device, dtype=history.dtype)
                    else:
                        max_idx = history.shape[1] - 2
                        idx = torch.randint(low=0, high=max_idx + 1, size=(b,), generator=rng, device="cpu")
                        idx = idx.to(device=history.device, dtype=torch.long)
                        gather_idx = idx.view(b, 1, 1, 1, 1).expand(
                            -1, 1, history.shape[2], history.shape[3], history.shape[4]
                        )
                        cond_lat = history.gather(dim=1, index=gather_idx).squeeze(1)
                        ref_idx = history.shape[1] - 1
                        idx_dist = (ref_idx - idx).to(device=history.device, dtype=history.dtype)

                    cond = torch.cat([cond_lat, ref_lat], dim=1)
                    if noise_mode == "random":
                        x0 = torch.randn(ref_lat.shape, generator=rng, device="cpu", dtype=torch.float32).to(
                            device=ref_lat.device, dtype=ref_lat.dtype
                        )
                    else:
                        x0 = encoder.sample(cond, deterministic=(noise_mode == "mean"))

                    if warmstart_t > 0.0:
                        # Linear FM path: x_t = (1-t)*noise + t*ref_lat at t=warmstart_t
                        x0 = (1.0 - warmstart_t) * x0 + warmstart_t * ref_lat

                    x0_list.append(x0)
                    ref_list.append(ref_lat)
                    cond_list.append(cond_lat)
                    idxdist_list.append(idx_dist)

                # Paper-spec (river generate_frames): resample conditioning inside ODE for
                # random_prev + random noise modes. For encoder modes we keep the fixed
                # conditioning the encoder was queried with.
                use_resample = bool(resample_cond_per_step) and all(
                    mode_cfgs[mn]["conditioning_mode"] == "random_prev"
                    and mode_cfgs[mn]["noise_mode"] == "random"
                    for mn in group_modes
                )
                if use_resample:
                    # Concatenate histories across modes (same T for all modes in group)
                    history_cat = torch.cat([mode_histories[mi] for mi in range(len(group_modes))], dim=0)
                    x0_cat = torch.cat(x0_list, dim=0)
                    pred_cat = forward_ode_resample_cond(
                        model=model,
                        x0=x0_cat,
                        history_latents=history_cat,
                        num_steps=nfe,
                        integration_method="rk4",
                        t_start=float(warmstart_t),
                    )
                else:
                    x0_cat = torch.cat(x0_list, dim=0)
                    ref_cat = torch.cat(ref_list, dim=0)
                    cond_cat = torch.cat(cond_list, dim=0)
                    idxdist_cat = torch.cat(idxdist_list, dim=0)
                    pred_cat = forward_ode_from_noise(
                        model=model,
                        x0=x0_cat,
                        reference_latents=ref_cat,
                        conditioning_latents=cond_cat,
                        num_steps=nfe,
                        index_distances=idxdist_cat,
                        integration_method="rk4",
                        t_start=float(warmstart_t),
                    )

                split_sizes = [int(x.shape[0]) for x in x0_list]
                pred_parts = list(torch.split(pred_cat, split_sizes, dim=0))
                for mode_i, pred in enumerate(pred_parts):
                    mode_pred_chunks[mode_i].append(pred.unsqueeze(1))
                    mode_histories[mode_i] = torch.cat([mode_histories[mode_i], pred.unsqueeze(1)], dim=1)

            pred_future_parts = [torch.cat(chunks, dim=1) for chunks in mode_pred_chunks]
            pred_future_cat = torch.cat(pred_future_parts, dim=0)
            pred_img_cat = decode_latents_to_frames(model, pred_future_cat)
            split_sizes = [history_base.shape[0]] * len(group_modes)
            pred_img_parts = list(torch.split(pred_img_cat, split_sizes, dim=0))

            for mode_i, mode_name in enumerate(group_modes):
                pred_img_seq = pred_img_parts[mode_i]
                pred_img = pred_img_seq.reshape(
                    -1, pred_img_seq.shape[2], pred_img_seq.shape[3], pred_img_seq.shape[4]
                )
                step_psnr = psnr_per_sample(pred_img, gt_img).reshape(pred_img_seq.shape[0], predict_frames).cpu()
                per_step_sum[mode_name] += step_psnr.double().sum(dim=0)
                per_video[mode_name].extend(step_psnr.mean(dim=1).tolist())
                step_ssim = ssim_per_sample_per_frame_srvp(pred_img_seq, gt_img_seq).cpu()
                per_step_sum_ssim[mode_name] += step_ssim.double().sum(dim=0)
                per_video_ssim[mode_name].extend(step_ssim.mean(dim=1).tolist())
                if fvd_enabled:
                    pred_videos_for_fvd[mode_name].append(_to_01(pred_img_seq).cpu())

                if save_videos and resolved_video_dir[mode_name] is not None and gt_np_cache is not None:
                    mode_tag = f"{mode_cfgs[mode_name]['noise_mode']}_{mode_cfgs[mode_name]['conditioning_mode']}"
                    out_dir = resolved_video_dir[mode_name]
                    for i, (vid, _) in enumerate(batch_specs):
                        if save_max_videos_total > 0 and saved_video_count_total >= save_max_videos_total:
                            break
                        if save_max_videos_per_mode > 0 and saved_video_count[mode_name] >= save_max_videos_per_mode:
                            break
                        pred_np = tensor_to_uint8_video(pred_img_seq[i])
                        gt_np = gt_np_cache[i]
                        cmp_np = np.concatenate([gt_np, pred_np], axis=2)

                        write_video_file(
                            pred_np,
                            out_dir / f"v{vid:05d}_{mode_tag}_pred.{video_ext}",
                            fps=video_fps,
                            scale=video_scale,
                        )
                        write_video_file(
                            gt_np,
                            out_dir / f"v{vid:05d}_{mode_tag}_gt.{video_ext}",
                            fps=video_fps,
                            scale=video_scale,
                        )
                        write_video_file(
                            cmp_np,
                            out_dir / f"v{vid:05d}_{mode_tag}_cmp.{video_ext}",
                            fps=video_fps,
                            scale=video_scale,
                        )
                        saved_video_count[mode_name] += 1
                        saved_video_count_total += 1

            if progress_prefix:
                print(
                    f"{progress_prefix} batch {batch_idx + 1}/{num_sample_batches} "
                    f"group {group_idx + 1}/{num_mode_groups} done",
                    flush=True,
                )

    summaries: Dict[str, Dict[str, Any]] = {}
    real_fvd_tensor: torch.Tensor | None = None
    if fvd_enabled:
        real_fvd_tensor = torch.cat(real_videos_for_fvd, dim=0)

    if save_fvd_tensors_dir:
        shard_dir = Path(save_fvd_tensors_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_blob: Dict[str, Any] = {
            "sample_specs": sample_specs,
            "num_videos": len(sample_specs),
            "split": split,
            "nfe": int(nfe),
            "predict_frames": int(predict_frames),
            "context_frames": int(context_frames),
        }
        if real_fvd_tensor is not None:
            shard_blob["real_uint8"] = (real_fvd_tensor.clamp(0, 1) * 255.0).round().to(torch.uint8)
        for mode_name in mode_names:
            if fvd_enabled and pred_videos_for_fvd[mode_name]:
                fake_t = torch.cat(pred_videos_for_fvd[mode_name], dim=0)
                shard_blob[f"pred_uint8__{mode_name}"] = (fake_t.clamp(0, 1) * 255.0).round().to(torch.uint8)
            shard_blob[f"per_video__{mode_name}"] = list(per_video[mode_name])
            shard_blob[f"per_video_ssim__{mode_name}"] = list(per_video_ssim[mode_name])
            shard_blob[f"per_step_sum__{mode_name}"] = per_step_sum[mode_name].clone()
            shard_blob[f"per_step_sum_ssim__{mode_name}"] = per_step_sum_ssim[mode_name].clone()
        torch.save(shard_blob, shard_dir / "shard.pt")

    for mode_name in mode_names:
        mode_cfg = mode_cfgs[mode_name]
        per_step = (per_step_sum[mode_name] / len(sample_specs)).tolist()
        per_step_ssim = (per_step_sum_ssim[mode_name] / len(sample_specs)).tolist()
        fvd_value = float("nan")
        if save_fvd_tensors_dir:
            fvd_unavailable_reason = "skipped per-shard FVD (global FVD computed in merge)"
        elif fvd_enabled and real_fvd_tensor is not None:
            try:
                fake_fvd_tensor = torch.cat(pred_videos_for_fvd[mode_name], dim=0)
                fvd_value = fvd_srvp_from_btchw(real_fvd_tensor, fake_fvd_tensor)
            except Exception as exc:  # pragma: no cover - depends on runtime deps (tf/tfhub/tf1 APIs)
                fvd_unavailable_reason = f"{type(exc).__name__}: {exc}"
        summary = {
            "split": split,
            "noise_mode": str(mode_cfg["noise_mode"]),
            "conditioning_mode": str(mode_cfg["conditioning_mode"]),
            "nfe": int(nfe),
            "num_videos": int(len(sample_specs)),
            "context_frames": int(context_frames),
            "predict_frames": int(predict_frames),
            "eval_batch_size": int(batch_size),
            "modes_per_batch": int(modes_per_batch),
            "psnr_mean": float(np.mean(per_video[mode_name])),
            "psnr_std": float(np.std(per_video[mode_name])),
            "psnr_per_timestep": [float(x) for x in per_step],
            "ssim_mean": float(np.mean(per_video_ssim[mode_name])),
            "ssim_std": float(np.std(per_video_ssim[mode_name])),
            "ssim_per_timestep": [float(x) for x in per_step_ssim],
            "fvd": fvd_value,
            "fvd_enabled": bool(fvd_enabled),
            "fvd_unavailable_reason": str(fvd_unavailable_reason),
            "saved_video_count": int(saved_video_count[mode_name]),
            "video_dir": str(resolved_video_dir[mode_name]) if resolved_video_dir[mode_name] is not None else "",
        }
        summaries[mode_name] = summary

        output_json = mode_cfg.get("output_json")
        if output_json is not None:
            out = Path(str(output_json))
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    return summaries


def save_checkpoint(payload: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def maybe_load_checkpoint(path: str | None, device: torch.device):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(p, map_location=device, weights_only=False)


def format_metrics_line(prefix: str, metrics: Dict[str, float]) -> str:
    fields = [f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)]
    return f"{prefix}: " + ", ".join(fields)


def iter_batches(loader: Iterable):
    for batch in loader:
        if isinstance(batch, dict):
            yield batch
        else:
            raise TypeError(f"Expected dict batch, got {type(batch)}")


def load_kth64_person_action_metadata(data_root: str) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    root = Path(data_root)
    persons_path = root / "persons.pkl"
    targets_path = root / "targets.pkl"
    if not persons_path.exists() or not targets_path.exists():
        raise FileNotFoundError(
            f"SRVP split requires {persons_path.name} and {targets_path.name} under {root}"
        )

    with persons_path.open("rb") as f:
        persons = pickle.load(f)
    with targets_path.open("rb") as f:
        targets = pickle.load(f)

    if not isinstance(persons, dict) or not isinstance(targets, dict):
        raise ValueError("Expected persons.pkl and targets.pkl to be dictionaries")

    persons = {int(k): [int(v) for v in values] for k, values in persons.items()}
    targets = {int(k): [int(v) for v in values] for k, values in targets.items()}
    return persons, targets


def build_srvp_kth_sample_specs(
    data_root: str,
    seq_len: int,
    size: int = 1000,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    persons, targets = load_kth64_person_action_metadata(data_root)
    index = KTH64ShardIndex(data_root)

    candidate_persons = list(range(21, 26))
    candidate_actions = list(range(6))
    missing_persons = [p for p in candidate_persons if p not in persons]
    missing_actions = [a for a in candidate_actions if a not in targets]
    if missing_persons or missing_actions:
        raise KeyError(
            f"Missing SRVP metadata keys. persons missing={missing_persons}, actions missing={missing_actions}"
        )

    vids_by_person_action: Dict[Tuple[int, int], List[int]] = {}
    target_sets = {a: set(targets[a]) for a in candidate_actions}
    for person in candidate_persons:
        person_set = set(persons[person])
        for action in candidate_actions:
            vids = sorted(person_set.intersection(target_sets[action]))
            if len(vids) < 4:
                raise ValueError(
                    f"Expected at least 4 trial videos for person={person}, action={action}; got {len(vids)}"
                )
            vids_by_person_action[(person, action)] = vids

    rng = np.random.RandomState(seed)
    specs: List[Tuple[int, int]] = []
    for _ in range(size):
        action = int(rng.randint(0, len(candidate_actions)))
        person = int(rng.randint(21, 26))
        trial = int(rng.randint(1, 5))
        video_idx = vids_by_person_action[(person, action)][trial - 1]
        video_len = index.get_video_length(video_idx)
        max_t0 = video_len - seq_len
        if max_t0 < 0:
            raise ValueError(
                f"Video {video_idx} too short for seq_len={seq_len}. video_len={video_len}"
            )
        t0 = int(rng.randint(max_t0 + 1))
        specs.append((video_idx, t0))

    return specs
