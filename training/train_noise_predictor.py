"""Stage 2: train the Conditional Noise Predictor (CNP) on the reverse-ODE noise, conditioned on frames t-2 and t-1."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.triplet_dataset import KTH64TMinusDataset
from dataset.noise_pair_dataset import NoisePairTMinusDataset
from model.noise_encoder import NoiseEncoder
from training.noise_fm_utils import (
    build_srvp_kth_sample_specs,
    decode_latents_to_frames,
    encode_frames_to_latents,
    forward_ode_from_noise,
    load_river_model,
    load_yaml,
    maybe_load_checkpoint,
    psnr,
    run_autoregressive_eval_multi_modes,
    save_checkpoint,
)


AR_EVAL_MODES = [
    ("encoder_mean_tminus2", "mean", "tminus2"),
    ("encoder_mean_random_prev", "mean", "random_prev"),
    ("encoder_sample_tminus2", "sample", "tminus2"),
    ("encoder_sample_random_prev", "sample", "random_prev"),
    ("random_tminus2", "random", "tminus2"),
    ("random_random_prev", "random", "random_prev"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train noise encoder with reverse-ODE targets")
    parser.add_argument("--config", type=str, default="configs/kth/pipeline.yaml")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--noise_dir", type=str, default="")
    parser.add_argument("--quick-eval", action="store_true")
    parser.add_argument("--quick-eval-train-samples", type=int, default=256)
    parser.add_argument("--quick-eval-val-samples", type=int, default=256)
    parser.add_argument("--quick-eval-max-batches", type=int, default=8)
    parser.add_argument("--quick-ar-max-videos", type=int, default=2)
    parser.add_argument("--quick-ar-disable-video", action="store_true")
    parser.add_argument(
        "--eval-split",
        type=str,
        default="srvp_test",
        choices=["val", "srvp_test"],
        help="Validation split used during training-time eval.",
    )
    return parser.parse_args()


def encoder_loss(mu, log_var, target_noise, beta_kl: float):
    var = torch.exp(log_var)
    residual = target_noise - mu
    nll = 0.5 * (log_var + (residual * residual) / var)
    loss_nll = nll.mean()
    kl = 0.5 * (mu * mu + var - log_var - 1.0)
    loss_kl = kl.mean()
    loss = loss_nll + beta_kl * loss_kl
    return loss, {
        "loss_total": float(loss.item()),
        "loss_nll": float(loss_nll.item()),
        "loss_kl": float(loss_kl.item()),
        "mu_mean": float(mu.mean().item()),
        "mu_std": float(mu.std().item()),
        "sigma_mean": float(torch.exp(0.5 * log_var).mean().item()),
    }


@torch.no_grad()
def eval_on_triplets(model, encoder, loader, nfe: int, max_batches: int) -> dict:
    encoder.eval()
    det_scores = []
    sto_scores = []

    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break

        cond = batch["condition"].to(next(model.parameters()).device, non_blocking=True)
        ref = batch["reference"].to(next(model.parameters()).device, non_blocking=True)
        target = batch["target"].to(next(model.parameters()).device, non_blocking=True)

        stack = torch.stack([cond, ref, target], dim=1)
        lat = encode_frames_to_latents(model, stack)
        cond_lat, ref_lat, target_lat = lat[:, 0], lat[:, 1], lat[:, 2]

        enc_in = torch.cat([cond_lat, ref_lat], dim=1)
        x0_det = encoder.sample(enc_in, deterministic=True)
        x0_sto = encoder.sample(enc_in, deterministic=False)

        pred_det = forward_ode_from_noise(model, x0_det, ref_lat, cond_lat, num_steps=nfe)
        pred_sto = forward_ode_from_noise(model, x0_sto, ref_lat, cond_lat, num_steps=nfe)

        pred_det_img = decode_latents_to_frames(model, pred_det)[:, 0]
        pred_sto_img = decode_latents_to_frames(model, pred_sto)[:, 0]
        target_img = decode_latents_to_frames(model, target_lat)[:, 0]

        det_scores.append(psnr(pred_det_img, target_img))
        sto_scores.append(psnr(pred_sto_img, target_img))

    encoder.train()
    return {
        "val_psnr_det": float(sum(det_scores) / max(len(det_scores), 1)),
        "val_psnr_sto": float(sum(sto_scores) / max(len(sto_scores), 1)),
    }


def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    enc_cfg = cfg["encoder"]
    train_cfg = cfg["noise_encoder_training"]

    fm_model, _ = load_river_model(model_cfg["config_path"], model_cfg["fm_ckpt"], device)
    for p in fm_model.parameters():
        p.requires_grad_(False)

    crop_size = int(data_cfg.get("crop_size", 64))
    val_videos = int(data_cfg.get("val_videos", 30))
    split_seed = int(data_cfg.get("split_seed", 42))
    noise_dir = args.noise_dir or data_cfg["noise_dir"]
    eval_split_mode = args.eval_split
    eval_train_max_samples = int(train_cfg.get("eval_train_max_samples", 4096))
    eval_val_max_samples = int(train_cfg.get("val_max_samples", 4096))
    eval_max_batches = int(train_cfg.get("eval_max_batches", 100))

    with torch.no_grad():
        dummy = torch.zeros(1, 1, 3, crop_size, crop_size, device=device)
        dummy_lat = encode_frames_to_latents(fm_model, dummy)
    latent_ch = int(dummy_lat.shape[2])
    latent_res = int(dummy_lat.shape[3])

    train_dataset = NoisePairTMinusDataset(
        data_root=data_cfg["root"],
        noise_dir=noise_dir,
        crop_size=crop_size,
        val_videos=val_videos,
        split_seed=split_seed,
        max_samples=int(train_cfg.get("train_max_samples", 0)),
    )
    train_eval_dataset = KTH64TMinusDataset(
        root=data_cfg["root"],
        split="train",
        crop_size=crop_size,
        val_videos=val_videos,
        split_seed=split_seed,
        max_samples=eval_train_max_samples,
    )
    val_eval_dataset = KTH64TMinusDataset(
        root=data_cfg["root"],
        split="val",
        crop_size=crop_size,
        val_videos=val_videos,
        split_seed=split_seed,
        max_samples=eval_val_max_samples,
    )

    if args.quick_eval:
        train_eval_dataset = KTH64TMinusDataset(
            root=data_cfg["root"],
            split="train",
            crop_size=crop_size,
            val_videos=val_videos,
            split_seed=split_seed,
            max_samples=max(1, int(args.quick_eval_train_samples)),
        )
        val_eval_dataset = KTH64TMinusDataset(
            root=data_cfg["root"],
            split="val",
            crop_size=crop_size,
            val_videos=val_videos,
            split_seed=split_seed,
            max_samples=max(1, int(args.quick_eval_val_samples)),
        )
        eval_max_batches = max(1, int(args.quick_eval_max_batches))

    if eval_split_mode == "srvp_test":
        srvp_eval_size = len(val_eval_dataset)
        srvp_specs = build_srvp_kth_sample_specs(
            data_root=data_cfg["root"],
            seq_len=3,
            size=max(1, int(srvp_eval_size)),
            seed=split_seed,
        )
        val_eval_dataset.samples = [(int(v), int(s)) for v, s in srvp_specs]
        val_eval_dataset.sample_ids = [
            val_eval_dataset.encode_sample_id(int(v), int(s)) for v, s in val_eval_dataset.samples
        ]
        val_eval_dataset.sample_id_to_index = {sid: i for i, sid in enumerate(val_eval_dataset.sample_ids)}

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=int(train_cfg.get("eval_batch_size", train_cfg["batch_size"])),
        shuffle=False,
        num_workers=max(1, int(data_cfg.get("num_workers", 4)) // 2),
        pin_memory=torch.cuda.is_available(),
    )
    val_eval_loader = DataLoader(
        val_eval_dataset,
        batch_size=int(train_cfg.get("eval_batch_size", train_cfg["batch_size"])),
        shuffle=False,
        num_workers=max(1, int(data_cfg.get("num_workers", 4)) // 2),
        pin_memory=torch.cuda.is_available(),
    )

    encoder = NoiseEncoder(
        in_channels=2 * latent_ch,
        out_channels=2 * latent_ch,
        base_ch=int(enc_cfg.get("base_ch", 64)),
        ch_mult=tuple(enc_cfg.get("ch_mult", [1, 2, 4, 8])),
        num_res_blocks=int(enc_cfg.get("num_res_blocks", 2)),
        attn_resolutions=tuple(enc_cfg.get("attn_resolutions", [2])),
        dropout=float(enc_cfg.get("dropout", 0.1)),
        bottleneck_noise_scale=float(enc_cfg.get("bottleneck_noise_scale", 0.01)),
        resolution=latent_res,
    ).to(device)

    optimizer = torch.optim.AdamW(
        encoder.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    start_epoch = 0
    best_det = -1e9
    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    metrics_dir = Path(train_cfg["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        state = maybe_load_checkpoint(args.resume, device)
        if state is not None:
            encoder.load_state_dict(state["encoder"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state.get("epoch", 0))
            best_det = float(state.get("best_det", best_det))
            print(f"Resumed from {args.resume}, epoch={start_epoch}")

    log_path = metrics_dir / "noise_encoder_log.csv"
    if not log_path.exists() or start_epoch == 0:
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "loss_total",
                    "loss_nll",
                    "loss_kl",
                    "mu_mean",
                    "mu_std",
                    "sigma_mean",
                    "beta_kl",
                    "train_psnr_det",
                    "train_psnr_sto",
                    "val_psnr_det",
                    "val_psnr_sto",
                ],
            )
            writer.writeheader()

    epochs = int(train_cfg["epochs"])
    beta_kl = float(train_cfg.get("beta_kl", 1e-3))
    warmup_epochs = max(1, int(train_cfg.get("beta_kl_warmup_epochs", 10)))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    eval_every = max(1, int(train_cfg.get("eval_every", 1)))
    save_every = max(1, int(train_cfg.get("save_every", 5)))
    ar_every = max(1, int(train_cfg.get("autoregressive_eval_every", 5)))
    ar_save_video = bool(train_cfg.get("autoregressive_save_video", True))
    ar_video_fps = int(train_cfg.get("autoregressive_video_fps", 8))
    ar_video_scale = int(train_cfg.get("autoregressive_video_scale", 1))
    ar_video_ext = str(train_cfg.get("autoregressive_video_ext", "mp4"))
    ar_history_frames = int(train_cfg.get("autoregressive_history_frames", 10))
    ar_eval_batch_size = int(train_cfg.get("autoregressive_eval_batch_size", 1))
    ar_modes_per_batch = int(train_cfg.get("autoregressive_modes_per_batch", 1))
    ar_max_videos = int(train_cfg.get("autoregressive_max_videos", 8))
    if args.quick_eval:
        ar_max_videos = max(1, int(args.quick_ar_max_videos))
        if args.quick_ar_disable_video:
            ar_save_video = False

    print(
        f"Train encoder: epochs={epochs}, train_batches={len(train_loader)}, "
        f"eval_train={len(train_eval_dataset)}, eval_val={len(val_eval_dataset)}, "
        f"eval_max_batches={eval_max_batches}, latent_ch={latent_ch}, latent_res={latent_res}, "
        f"eval_split={eval_split_mode}, eval_mode=no_warm_start+encoder_mean_and_sample_or_random_noise_forward+6_modes, "
        f"ar_cfg=(history={ar_history_frames}, predict={int(train_cfg.get('autoregressive_predict_frames', 30))}, nfe={int(train_cfg.get('autoregressive_nfe', 50))}, batch={ar_eval_batch_size}, modes_per_batch={ar_modes_per_batch})"
    )

    for epoch in range(start_epoch, epochs):
        encoder.train()
        meter = {
            "loss_total": 0.0,
            "loss_nll": 0.0,
            "loss_kl": 0.0,
            "mu_mean": 0.0,
            "mu_std": 0.0,
            "sigma_mean": 0.0,
        }

        beta_cur = beta_kl * min(1.0, float(epoch + 1) / float(warmup_epochs))
        pbar = tqdm(train_loader, desc=f"encoder epoch {epoch + 1}/{epochs}", leave=False)

        for batch in pbar:
            cond_img = batch["condition"].to(device, non_blocking=True)
            target_noise = batch["target_noise"].to(device, non_blocking=True)

            cond_stack = torch.stack([cond_img[:, :3], cond_img[:, 3:]], dim=1)
            cond_lat = encode_frames_to_latents(fm_model, cond_stack)
            enc_in = torch.cat([cond_lat[:, 0], cond_lat[:, 1]], dim=1)

            mu, log_var = encoder.get_distribution_params(enc_in)
            loss, info = encoder_loss(mu, log_var, target_noise, beta_cur)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), grad_clip)
            optimizer.step()

            for k in meter:
                meter[k] += info[k]
            pbar.set_postfix({"loss": f"{info['loss_total']:.4f}"})

        num_batches = max(1, len(train_loader))
        for k in meter:
            meter[k] /= num_batches

        eval_metrics_train = {"train_psnr_det": float("nan"), "train_psnr_sto": float("nan")}
        eval_metrics_val = {"val_psnr_det": float("nan"), "val_psnr_sto": float("nan")}
        if (epoch + 1) % eval_every == 0:
            eval_train_raw = eval_on_triplets(
                model=fm_model,
                encoder=encoder,
                loader=train_eval_loader,
                nfe=int(train_cfg.get("eval_nfe", 50)),
                max_batches=eval_max_batches,
            )
            eval_val_raw = eval_on_triplets(
                model=fm_model,
                encoder=encoder,
                loader=val_eval_loader,
                nfe=int(train_cfg.get("eval_nfe", 50)),
                max_batches=eval_max_batches,
            )
            eval_metrics_train = {
                "train_psnr_det": eval_train_raw["val_psnr_det"],
                "train_psnr_sto": eval_train_raw["val_psnr_sto"],
            }
            eval_metrics_val = {
                "val_psnr_det": eval_val_raw["val_psnr_det"],
                "val_psnr_sto": eval_val_raw["val_psnr_sto"],
            }
            print(
                f"Epoch {epoch + 1}: "
                f"train(det={eval_metrics_train['train_psnr_det']:.3f}, sto={eval_metrics_train['train_psnr_sto']:.3f}), "
                f"val(det={eval_metrics_val['val_psnr_det']:.3f}, sto={eval_metrics_val['val_psnr_sto']:.3f})"
            )

        row = {
            "epoch": epoch + 1,
            "loss_total": meter["loss_total"],
            "loss_nll": meter["loss_nll"],
            "loss_kl": meter["loss_kl"],
            "mu_mean": meter["mu_mean"],
            "mu_std": meter["mu_std"],
            "sigma_mean": meter["sigma_mean"],
            "beta_kl": beta_cur,
            "train_psnr_det": eval_metrics_train["train_psnr_det"],
            "train_psnr_sto": eval_metrics_train["train_psnr_sto"],
            "val_psnr_det": eval_metrics_val["val_psnr_det"],
            "val_psnr_sto": eval_metrics_val["val_psnr_sto"],
        }
        with log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)

        if (epoch + 1) % ar_every == 0:
            ar_dir = metrics_dir / "autoregressive"
            ar_dir.mkdir(parents=True, exist_ok=True)
            total_modes = len(AR_EVAL_MODES)
            print(
                f"[AR][epoch {epoch + 1}] start {total_modes} modes with modes_per_batch={ar_modes_per_batch}",
                flush=True,
            )
            all_start = time.time()
            mode_specs = []
            for mode_idx, (mode_name, noise_mode, conditioning_mode) in enumerate(AR_EVAL_MODES):
                mode_specs.append(
                    {
                        "name": mode_name,
                        "noise_mode": noise_mode,
                        "conditioning_mode": conditioning_mode,
                        "random_seed": int(split_seed * 1000 + (epoch + 1) * 10 + mode_idx),
                        "output_json": str(ar_dir / f"epoch_{epoch + 1:03d}_{mode_name}.json"),
                        "video_dir": str(ar_dir / f"epoch_{epoch + 1:03d}_{mode_name}_videos"),
                    }
                )

            ar_mode_results = run_autoregressive_eval_multi_modes(
                model=fm_model,
                encoder=encoder,
                data_root=data_cfg["root"],
                crop_size=crop_size,
                split=str(train_cfg.get("autoregressive_split", "srvp_test")),
                val_videos=val_videos,
                split_seed=split_seed,
                context_frames=ar_history_frames,
                predict_frames=int(train_cfg.get("autoregressive_predict_frames", 30)),
                nfe=int(train_cfg.get("autoregressive_nfe", 50)),
                mode_specs=mode_specs,
                max_videos=ar_max_videos,
                batch_size=ar_eval_batch_size,
                modes_per_batch=ar_modes_per_batch,
                save_videos=ar_save_video,
                video_fps=ar_video_fps,
                video_scale=ar_video_scale,
                video_ext=ar_video_ext,
                progress_prefix=f"[AR][epoch {epoch + 1}]",
            )
            first_mode_metrics = ar_mode_results[AR_EVAL_MODES[0][0]]
            if not bool(first_mode_metrics.get("fvd_enabled", False)):
                print(
                    f"[AR][epoch {epoch + 1}] FVD unavailable: {first_mode_metrics.get('fvd_unavailable_reason', '')}",
                    flush=True,
                )

            for mode_idx, (mode_name, _, _) in enumerate(AR_EVAL_MODES):
                ar_metrics = ar_mode_results[mode_name]
                print(
                    f"[AR][epoch {epoch + 1}] ({mode_idx + 1}/{total_modes}) done mode={mode_name} "
                    f"psnr={ar_metrics['psnr_mean']:.3f}, "
                    f"ssim={ar_metrics['ssim_mean']:.4f}, "
                    f"fvd={ar_metrics['fvd']:.3f}",
                    flush=True,
                )
            print(
                f"[AR][epoch {epoch + 1}] all modes done elapsed={time.time() - all_start:.1f}s",
                flush=True,
            )

            with (ar_dir / f"epoch_{epoch + 1:03d}_summary.json").open("w", encoding="utf-8") as f:
                json.dump(ar_mode_results, f, indent=2)

            print(
                f"AR epoch {epoch + 1}: "
                + ", ".join(
                    [
                        f"{k}(psnr={v['psnr_mean']:.3f}, ssim={v['ssim_mean']:.4f}, fvd={v['fvd']:.3f})"
                        for k, v in ar_mode_results.items()
                    ]
                )
            )

        state = {
            "epoch": epoch + 1,
            "encoder": encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_det": best_det,
            "encoder_config": {
                "in_channels": 2 * latent_ch,
                "out_channels": 2 * latent_ch,
                "base_ch": int(enc_cfg.get("base_ch", 64)),
                "ch_mult": list(enc_cfg.get("ch_mult", [1, 2, 4, 8])),
                "num_res_blocks": int(enc_cfg.get("num_res_blocks", 2)),
                "attn_resolutions": list(enc_cfg.get("attn_resolutions", [2])),
                "dropout": float(enc_cfg.get("dropout", 0.1)),
                "bottleneck_noise_scale": float(enc_cfg.get("bottleneck_noise_scale", 0.01)),
                "resolution": latent_res,
                "latent_channels": latent_ch,
            },
            "meta": {
                "model_ckpt": model_cfg["fm_ckpt"],
                "config_path": model_cfg["config_path"],
            },
        }
        save_checkpoint(state, ckpt_dir / "encoder_latest.pt")

        if (epoch + 1) % save_every == 0:
            save_checkpoint(state, ckpt_dir / f"encoder_epoch{epoch + 1:03d}.pt")

        if eval_metrics_val["val_psnr_det"] > best_det:
            best_det = eval_metrics_val["val_psnr_det"]
            state["best_det"] = best_det
            save_checkpoint(state, ckpt_dir / "encoder_best.pt")

    final_summary = {
        "best_val_psnr_det": best_det,
        "epochs": epochs,
        "log_csv": str(log_path),
    }
    with (metrics_dir / "noise_encoder_summary.json").open("w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)
    print(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
