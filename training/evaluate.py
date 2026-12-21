"""Paper evaluation protocol for autoregressive video prediction.

For each of `num_videos` test videos, `num_samples` futures are generated autoregressively
(RK4, `nfe` steps per frame, bf16) for every source-noise mode:
    random      x0 ~ N(0, I)                      (pretrained / RIVER-style sampling)
    cnp_sample  x0 ~ q_phi(. | x_{t-2}, x_{t-1})  (CNP-Flow, reported in the paper; std scaled by
                `evaluation.temperature`: 1.0 for KTH / BAIR, 0.25 for CLEVRER)
    cnp_mean    x0 = E[q_phi(. | x_{t-2}, x_{t-1})]
Metrics per mode:
    PSNR / SSIM  best-of-N and average over the N samples, averaged over videos
    FVD          Frechet distance (TF-Hub I3D) between all num_videos * num_samples generated
                 videos and the num_videos real videos

Test sets (`evaluation.protocol` in configs/<dataset>/pipeline.yaml):
    srvp_kth   KTH, SRVP sampling of persons 21-25
    val_split  `val_videos` videos held out from the training shards (seed `seed`)
    dir        the first `num_videos` videos under `evaluation.data_root`

Multi-GPU: `torchrun --nproc_per_node=8 training/evaluate.py ...` splits the videos over ranks;
rank 0 merges the shards and writes <output_dir>/metrics.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.triplet_dataset import KTH64ShardIndex, build_video_split
from metrics.i3d_tfhub import extract_i3d_features, fvd_from_features
from training.finetune_fm import build_encoder_from_ckpt
from training.noise_fm_utils import (
    build_srvp_kth_sample_specs,
    decode_latents_to_frames,
    encode_frames_to_latents,
    forward_ode_from_noise,
    frame_to_tensor,
    load_river_model,
    ssim_per_sample_per_frame_srvp,
)

MODES = ("random", "cnp_sample", "cnp_mean")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="configs/<dataset>/pipeline.yaml")
    p.add_argument("--fm_ckpt", required=True, help="fine-tuned (or pretrained) flow-matching checkpoint")
    p.add_argument("--encoder_ckpt", default="", help="noise predictor checkpoint (needed for cnp_* modes)")
    p.add_argument("--modes", nargs="+", default=["cnp_sample"], choices=MODES)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_videos", type=int, default=None, help="override evaluation.num_videos")
    p.add_argument("--num_samples", type=int, default=None, help="override evaluation.num_samples")
    p.add_argument("--seed", type=int, default=None, help="override evaluation.seed")
    p.add_argument("--temperature", type=float, default=None, help="override evaluation.temperature")
    p.add_argument("--videos_batch", type=int, default=4, help="videos generated together per GPU")
    p.add_argument("--decode_batch", type=int, default=128, help="sequences decoded at once (lower on small GPUs)")
    return p.parse_args()


def build_test_specs(ev: dict, data_root: str, needed: int) -> List[tuple]:
    protocol = ev["protocol"]
    if protocol == "srvp_kth":
        return build_srvp_kth_sample_specs(data_root=data_root, seq_len=needed,
                                           size=ev["num_videos"], seed=ev["seed"])
    index = KTH64ShardIndex(data_root)
    if protocol == "val_split":
        _, ids = build_video_split(len(index), val_videos=ev["val_videos"], split_seed=ev["seed"])
    elif protocol == "dir":
        ids = list(range(len(index)))
    else:
        raise ValueError(f"unknown evaluation.protocol: {protocol}")
    ids = [v for v in ids if index.get_video_length(v) >= needed][: ev["num_videos"]]
    return [(int(v), 0) for v in ids]


@torch.no_grad()
def main():
    args = parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=12))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cfg = yaml.safe_load(open(args.config))
    ev = dict(cfg["evaluation"])
    ev.setdefault("temperature", 1.0)
    for k in ("num_videos", "num_samples", "seed", "temperature"):
        if getattr(args, k) is not None:
            ev[k] = getattr(args, k)
    torch.manual_seed(ev["seed"] + rank)

    model, _ = load_river_model(cfg["model"]["config_path"], args.fm_ckpt, device)
    encoder = None
    if any(m.startswith("cnp") for m in args.modes):
        if not args.encoder_ckpt:
            raise ValueError("cnp_* modes need --encoder_ckpt")
        encoder = build_encoder_from_ckpt(args.encoder_ckpt, device)

    ctx_n, pred_n = int(ev["context_frames"]), int(ev["predict_frames"])
    needed, ns, modes = ctx_n + pred_n, int(ev["num_samples"]), list(args.modes)
    nm = len(modes)
    data_root = ev.get("data_root", cfg["data"]["root"])
    crop = int(cfg["data"]["crop_size"])
    specs = build_test_specs(ev, data_root, needed)
    my_specs = specs[rank::world]
    index = KTH64ShardIndex(data_root)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    print(f"[rank {rank}/{world}] {len(my_specs)}/{len(specs)} videos | {ctx_n}->{pred_n} | "
          f"{ns} samples | modes={modes} | T={ev['temperature']} | protocol={ev['protocol']} ({data_root})", flush=True)

    out: Dict[str, list] = {"real_feats": []}
    for m in modes:
        out.update({f"{m}/best_psnr": [], f"{m}/avg_psnr": [], f"{m}/best_ssim": [],
                    f"{m}/avg_ssim": [], f"{m}/feats": []})

    vb = args.videos_batch
    for b0 in tqdm(range(0, len(my_specs), vb), desc=f"[rank {rank}]", file=sys.stdout):
        batch_specs = my_specs[b0:b0 + vb]
        nv = len(batch_specs)
        frames = []
        for vid, t0 in batch_specs:
            ref = index.video_refs[vid]
            g = index._get_file(ref.shard_idx)[ref.video_key]
            frames.append(torch.stack([frame_to_tensor(g[str(t0 + i)][()], crop) for i in range(needed)]))
        frames = torch.stack(frames).to(device)  # [nv, T, C, H, W] in [-1, 1]

        with amp:
            lat = encode_frames_to_latents(model, frames)
            gt_img = decode_latents_to_frames(model, lat[:, ctx_n:needed]).float()  # [nv, P, C, H, W]

        # [nv, ctx, c, h, w] -> [nv * nm * ns, ctx, c, h, w], ordered (video, mode, sample)
        hist = lat[:, :ctx_n].unsqueeze(1).unsqueeze(1).expand(-1, nm, ns, -1, -1, -1, -1)
        hist = hist.reshape(nv * nm * ns, ctx_n, *lat.shape[2:]).clone()
        dist_ones = torch.ones(hist.shape[0], device=device, dtype=hist.dtype)
        for _ in range(pred_n):
            ref_lat = hist[:, -1]
            cond_lat = hist[:, -2] if hist.shape[1] >= 2 else ref_lat
            x0 = []
            for vi in range(nv):
                for mi, m in enumerate(modes):
                    sl = slice((vi * nm + mi) * ns, (vi * nm + mi + 1) * ns)
                    if m == "random":
                        x0.append(torch.randn_like(ref_lat[sl]).float())
                    else:
                        enc_in = torch.cat([cond_lat[sl], ref_lat[sl]], dim=1).float()
                        mu, log_var = encoder.get_distribution_params(enc_in)
                        if m == "cnp_mean":
                            x0.append(mu.float())
                        else:
                            std = torch.exp(0.5 * log_var) * float(ev["temperature"])
                            x0.append((mu + std * torch.randn_like(mu)).float())
            with amp:
                nxt = forward_ode_from_noise(model, torch.cat(x0), ref_lat, cond_lat, num_steps=int(ev["nfe"]),
                                             index_distances=dist_ones, integration_method="rk4")
            hist = torch.cat([hist, nxt.unsqueeze(1)], dim=1)

        fut = hist[:, ctx_n:needed]
        preds = []
        for d in range(0, fut.shape[0], args.decode_batch):
            with amp:
                preds.append(decode_latents_to_frames(model, fut[d:d + args.decode_batch]).float())
        preds = torch.cat(preds)  # [nv * nm * ns, P, C, H, W] in [-1, 1]

        for vi in range(nv):
            gt = gt_img[vi]
            gt01 = ((gt + 1) / 2).clamp(0, 1)
            out["real_feats"].append(extract_i3d_features(gt01.unsqueeze(0)))
            for mi, m in enumerate(modes):
                block = preds[(vi * nm + mi) * ns:(vi * nm + mi + 1) * ns]
                block01 = ((block + 1) / 2).clamp(0, 1)
                psnr, ssim, feats = [], [], []
                for c in range(0, ns, 16):
                    b, b01 = block[c:c + 16], block01[c:c + 16]
                    mse = (b01 - gt01.unsqueeze(0)).pow(2).mean(dim=(1, 2, 3, 4)).clamp_min(1e-10)
                    psnr.append((10.0 * torch.log10(1.0 / mse)).cpu().numpy())
                    ssim.append(ssim_per_sample_per_frame_srvp(
                        b, gt.unsqueeze(0).expand(b.shape[0], -1, -1, -1, -1)).mean(dim=1).cpu().numpy())
                    feats.append(extract_i3d_features(b01, batch_size=8))
                psnr, ssim = np.concatenate(psnr), np.concatenate(ssim)
                best = int(np.argmax(psnr))
                out[f"{m}/best_psnr"].append(float(psnr[best]))
                out[f"{m}/avg_psnr"].append(float(psnr.mean()))
                out[f"{m}/best_ssim"].append(float(ssim[best]))
                out[f"{m}/avg_ssim"].append(float(ssim.mean()))
                out[f"{m}/feats"].append(np.concatenate(feats))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = {k: (np.concatenate(v) if k.endswith("feats") and v else v) for k, v in out.items()}
    torch.save(shard, out_dir / f"rank_{rank:02d}.pt")
    if world > 1:
        dist.barrier()
    if rank != 0:
        return

    shards = [torch.load(out_dir / f"rank_{r:02d}.pt", weights_only=False) for r in range(world)]
    real = np.concatenate([s["real_feats"] for s in shards])
    result = {"config": args.config, "fm_ckpt": args.fm_ckpt, "encoder_ckpt": args.encoder_ckpt,
              "num_videos": int(real.shape[0]), **{k: ev[k] for k in
              ("protocol", "context_frames", "predict_frames", "num_samples", "nfe", "seed", "temperature")}}
    for m in modes:
        fake = np.concatenate([s[f"{m}/feats"] for s in shards])
        result[m] = {k: float(np.mean(sum((s[f"{m}/{k}"] for s in shards), [])))
                     for k in ("best_psnr", "avg_psnr", "best_ssim", "avg_ssim")}
        result[m]["fvd"] = fvd_from_features(real, fake)
        result[m]["num_generated"] = int(fake.shape[0])
        r = result[m]
        print(f"{m:11s} PSNR best/avg {r['best_psnr']:.2f}/{r['avg_psnr']:.2f}  "
              f"SSIM best/avg {r['best_ssim']:.4f}/{r['avg_ssim']:.4f}  FVD {r['fvd']:.2f}", flush=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
