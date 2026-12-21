"""Stage 1: reverse the ODE of the pretrained flow-matching model to cache the source noise of every (t-2, t-1 -> t) triplet."""

from __future__ import annotations

import argparse
import time
import sys
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.triplet_dataset import KTH64TMinusDataset
from training.noise_fm_utils import (
    decode_latents_to_frames,
    encode_frames_to_latents,
    forward_ode_from_noise,
    load_yaml,
    load_river_model,
    psnr,
    reverse_ode_to_noise,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Reverse ODE with fixed t-2,t-1 conditioning")
    parser.add_argument("--config", type=str, default="configs/kth/pipeline.yaml")
    parser.add_argument("--model_ckpt", type=str, default="")
    parser.add_argument("--data_root", type=str, default="")
    parser.add_argument("--mode", type=str, choices=["verify", "batch"], default="batch")
    parser.add_argument("--num_steps", type=int, default=None, help="Legacy shortcut: use same steps for reverse/forward")
    parser.add_argument("--reverse_steps", type=int, default=None, help="Reverse ODE steps (t=1 -> t=0)")
    parser.add_argument("--forward_steps", type=int, default=None, help="Forward ODE steps for verify mode (t=0 -> t=1)")
    parser.add_argument("--reverse_method", type=str, default="euler", choices=["euler", "rk4"], help="Integration method for reverse ODE")
    parser.add_argument("--forward_method", type=str, default="rk4", choices=["euler", "rk4"], help="Integration method for forward ODE (verify mode)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=0)
    parser.add_argument("--val_videos", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--verify_batches", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--chunk_size", type=int, default=4096)
    parser.add_argument("--backend", type=str, default="nccl", choices=["nccl", "gloo"])
    return parser.parse_args()


def setup_distributed(backend: str):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        effective_backend = backend
        if (not torch.cuda.is_available()) and backend == "nccl":
            effective_backend = "gloo"
        dist.init_process_group(backend=effective_backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return {
        "distributed": distributed,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "device": device,
    }


def cleanup_distributed(runtime):
    if runtime["distributed"] and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


@torch.no_grad()
def reverse_ode_batch(args):
    runtime = setup_distributed(args.backend)
    rank = runtime["rank"]
    world_size = runtime["world_size"]
    device = runtime["device"]

    raw_cfg = load_yaml(args.config)
    model_cfg_path = raw_cfg.get("model", {}).get("config_path", args.config)
    model_ckpt = args.model_ckpt or raw_cfg.get("model", {}).get("fm_ckpt", "models/kth/model.pth")
    data_root = args.data_root or raw_cfg.get("data", {}).get("root", "data/kth64/KTH64_h5")
    crop_size = args.crop_size if args.crop_size > 0 else int(raw_cfg.get("data", {}).get("crop_size", 64))
    val_videos = args.val_videos if args.val_videos > 0 else int(raw_cfg.get("data", {}).get("val_videos", 30))
    split_seed = args.split_seed if args.split_seed > 0 else int(raw_cfg.get("data", {}).get("split_seed", 42))
    output_dir_cfg = raw_cfg.get("data", {}).get("noise_dir", "data/kth64/reverse_ode_noise/full")
    output_dir_arg = args.output_dir or output_dir_cfg

    rode_cfg = raw_cfg.get("reverse_ode", {})
    cfg_steps_default = int(rode_cfg.get("num_steps", 100))
    cfg_reverse_steps = int(rode_cfg.get("reverse_steps", cfg_steps_default))
    cfg_forward_steps = int(rode_cfg.get("forward_steps", cfg_reverse_steps))

    if args.reverse_steps is not None:
        reverse_steps = int(args.reverse_steps)
    elif args.num_steps is not None:
        reverse_steps = int(args.num_steps)
    else:
        reverse_steps = cfg_reverse_steps

    if args.forward_steps is not None:
        forward_steps = int(args.forward_steps)
    elif args.reverse_steps is not None:
        forward_steps = reverse_steps
    elif args.num_steps is not None:
        forward_steps = int(args.num_steps)
    else:
        forward_steps = cfg_forward_steps

    if reverse_steps <= 0 or forward_steps <= 0:
        raise ValueError(
            f"reverse_steps/forward_steps must be > 0, got reverse={reverse_steps}, forward={forward_steps}"
        )

    model, _ = load_river_model(model_cfg_path, model_ckpt, device)

    split = "val" if args.mode == "verify" else "train"
    if runtime["distributed"] and args.mode == "verify" and rank != 0:
        # Keep non-zero ranks idle in verify mode; avoid duplicated logs/work.
        cleanup_distributed(runtime)
        return

    dataset_all = KTH64TMinusDataset(
        root=data_root,
        split=split,
        crop_size=crop_size,
        val_videos=val_videos,
        split_seed=split_seed,
        max_samples=args.max_samples,
    )

    if runtime["distributed"] and args.mode == "batch":
        # Deterministic strided partition: disjoint and complete coverage, no duplicate padding.
        local_indices = list(range(rank, len(dataset_all), world_size))
        dataset = Subset(dataset_all, local_indices)
    else:
        dataset = dataset_all

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    output_dir = Path(output_dir_arg)
    if args.mode == "batch":
        if runtime["distributed"]:
            output_dir = output_dir / f"rank_{rank:02d}"
        output_dir.mkdir(parents=True, exist_ok=True)

    all_noises = []
    all_vid = []
    all_start = []
    chunk_id = 0
    processed_local = 0

    psnr_values = []
    t0 = time.time()

    pbar = tqdm(
        loader,
        desc=f"reverse_ode[{args.mode}][rank{rank}]",
        leave=False,
        disable=(runtime["distributed"] and rank != 0),
    )
    for batch_id, batch in enumerate(pbar):
        cond = batch["condition"].to(device, non_blocking=True)
        ref = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        stack = torch.stack([cond, ref, target], dim=1)
        latents = encode_frames_to_latents(model, stack)
        cond_lat, ref_lat, target_lat = latents[:, 0], latents[:, 1], latents[:, 2]

        x0 = reverse_ode_to_noise(
            model=model,
            x1=target_lat,
            reference_latents=ref_lat,
            conditioning_latents=cond_lat,
            num_steps=reverse_steps,
            integration_method=args.reverse_method,
        )

        if args.mode == "verify":
            recon = forward_ode_from_noise(
                model=model,
                x0=x0,
                reference_latents=ref_lat,
                conditioning_latents=cond_lat,
                num_steps=forward_steps,
                integration_method=args.forward_method,
            )
            recon_img = decode_latents_to_frames(model, recon)[:, 0]
            target_img = decode_latents_to_frames(model, target_lat)[:, 0]
            cur_psnr = psnr(recon_img, target_img)
            psnr_values.append(cur_psnr)
            pbar.set_postfix({"psnr": f"{cur_psnr:.2f}"})
            if batch_id + 1 >= args.verify_batches:
                break
            continue

        all_noises.append(x0.detach().cpu().half())
        all_vid.append(batch["video_idx"].detach().cpu().long())
        all_start.append(batch["start_idx"].detach().cpu().long())
        processed_local += int(x0.shape[0])

        total_items = sum(x.shape[0] for x in all_noises)
        if total_items >= args.chunk_size:
            chunk = {
                "noises": torch.cat(all_noises, dim=0),
                "video_indices": torch.cat(all_vid, dim=0),
                "start_indices": torch.cat(all_start, dim=0),
                "reverse_steps": reverse_steps,
                "source_ckpt": model_ckpt,
            }
            torch.save(chunk, output_dir / f"chunk_{chunk_id:05d}.pt")
            chunk_id += 1
            all_noises, all_vid, all_start = [], [], []

    if args.mode == "verify":
        if rank == 0:
            if not psnr_values:
                raise RuntimeError("No verification batches processed")
            mean_psnr = sum(psnr_values) / len(psnr_values)
            print(
                f"[verify] mean round-trip PSNR: {mean_psnr:.3f} dB over {len(psnr_values)} batches "
                f"(reverse_steps={reverse_steps}[{args.reverse_method}], "
                f"forward_steps={forward_steps}[{args.forward_method}])"
            )
        cleanup_distributed(runtime)
        return

    if all_noises:
        chunk = {
            "noises": torch.cat(all_noises, dim=0),
            "video_indices": torch.cat(all_vid, dim=0),
            "start_indices": torch.cat(all_start, dim=0),
            "reverse_steps": reverse_steps,
            "source_ckpt": model_ckpt,
        }
        torch.save(chunk, output_dir / f"chunk_{chunk_id:05d}.pt")
        chunk_id += 1

    elapsed = time.time() - t0
    if runtime["distributed"]:
        processed_tensor = torch.tensor([processed_local], device=device, dtype=torch.long)
        dist.all_reduce(processed_tensor, op=dist.ReduceOp.SUM)
        total_processed = int(processed_tensor.item())
        if rank == 0:
            print(
                f"[batch][ddp] world_size={world_size}, total_processed={total_processed}, "
                f"dataset_size={len(dataset_all)}, reverse_steps={reverse_steps}"
            )
            print(
                f"[batch][ddp] chunks saved under per-rank dirs: {Path(output_dir_arg)} / rank_XX / chunk_*.pt"
            )
    else:
        print(f"[batch] saved {chunk_id} chunks to {output_dir} in {elapsed / 60.0:.1f} min")

    cleanup_distributed(runtime)


if __name__ == "__main__":
    reverse_ode_batch(parse_args())
