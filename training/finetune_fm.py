"""Stage 3: fine-tune the flow-matching model with CNP source noise (with --from_scratch --gaussian_noise: train BAIR's base model)."""

from __future__ import annotations

import argparse
import contextlib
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
    strip_module_prefix,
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
    parser = argparse.ArgumentParser(description="Fine-tune FM using encoder noise samples")
    parser.add_argument("--config", type=str, default="configs/kth/pipeline.yaml")
    parser.add_argument("--encoder_ckpt", type=str, default="")
    parser.add_argument("--gaussian_noise", action="store_true",
                        help="Adapter mode: use x0 ~ N(0,I) instead of encoder noise (Stage 0 re-align)")
    parser.add_argument("--from_scratch", action="store_true",
                        help="Skip loading FM weights (random init). AE still loaded from config.")
    parser.add_argument("--resume", type=str, default="")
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
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"],
                        help="Training precision. bf16 recommended for AMD GPUs.")
    parser.add_argument("--warmup_steps", type=int, default=0,
                        help="Linear warmup steps (0=no warmup, use config LR from start)")
    parser.add_argument("--max_steps", type=int, default=0,
                        help="Stop after N total training steps (0=use epochs from config)")
    return parser.parse_args()


def build_encoder_from_ckpt(encoder_ckpt: str, device: torch.device) -> NoiseEncoder:
    state = torch.load(encoder_ckpt, map_location="cpu", weights_only=False)
    enc_cfg = state.get("encoder_config")
    if enc_cfg is None:
        raise KeyError(f"encoder_config missing in {encoder_ckpt}")

    encoder = NoiseEncoder(
        in_channels=int(enc_cfg["in_channels"]),
        out_channels=int(enc_cfg["out_channels"]),
        base_ch=int(enc_cfg["base_ch"]),
        ch_mult=tuple(enc_cfg["ch_mult"]),
        num_res_blocks=int(enc_cfg["num_res_blocks"]),
        attn_resolutions=tuple(enc_cfg["attn_resolutions"]),
        dropout=float(enc_cfg["dropout"]),
        bottleneck_noise_scale=float(enc_cfg.get("bottleneck_noise_scale", 0.01)),
        resolution=int(enc_cfg["resolution"]),
    )
    enc_state = strip_module_prefix(state["encoder"])
    if not any(k.startswith("dist_projection.") for k in enc_state):
        # Older noise-predictor checkpoints were trained without the Delta-t embedding.
        encoder.use_dist_projection = False
        del encoder.dist_projection
    encoder.load_state_dict(enc_state)
    encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


@torch.no_grad()
def eval_fm(model, encoder, loader, nfe: int, max_batches: int) -> dict:
    model.eval()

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
        if encoder is None:
            # In Gaussian adapter mode: both "det" and "sto" draw independent N(0,I)
            x0_det = torch.randn_like(target_lat)
            x0_sto = torch.randn_like(target_lat)
        else:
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

    model.train()
    return {
        "val_psnr_det": float(sum(det_scores) / max(1, len(det_scores))),
        "val_psnr_sto": float(sum(sto_scores) / max(1, len(sto_scores))),
    }


def fm_train_step(model, encoder, cond_img, ref_img, target_img,
                  autocast_ctx=None):
    stack = torch.stack([cond_img, ref_img, target_img], dim=1)
    lat = encode_frames_to_latents(model, stack)
    cond_lat, ref_lat, target_lat = lat[:, 0], lat[:, 1], lat[:, 2]

    with torch.no_grad():
        if encoder is None:
            x0 = torch.randn_like(target_lat)
        else:
            enc_in = torch.cat([cond_lat, ref_lat], dim=1)
            x0 = encoder.sample(enc_in, deterministic=False)

    sigma = float(model.sigma)
    b = target_lat.shape[0]
    t = torch.rand(b, 1, 1, 1, device=target_lat.device, dtype=target_lat.dtype)
    x_t = (1.0 - (1.0 - sigma) * t) * x0 + t * target_lat
    target_vec = (target_lat - (1.0 - sigma) * x_t) / (1.0 - (1.0 - sigma) * t)

    timestamps = t.squeeze(-1).squeeze(-1).squeeze(-1)
    index_distances = torch.ones(b, device=target_lat.device, dtype=target_lat.dtype)

    ctx = autocast_ctx if autocast_ctx is not None else contextlib.nullcontext()
    with ctx:
        pred_vec = model.vector_field_regressor(
            input_latents=x_t,
            reference_latents=ref_lat,
            conditioning_latents=cond_lat,
            index_distances=index_distances,
            timestamps=timestamps,
        )
        return F.mse_loss(pred_vec, target_vec)


def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["finetune_training"]

    if args.from_scratch:
        # Build Model from config (which loads AE via autoencoder.ckpt_path), skip FM ckpt load
        from lutils.configuration import Configuration
        from model import Model
        cfg_obj = Configuration(model_cfg["config_path"])
        fm_model = Model(config=cfg_obj["model"]).to(device)
        print(f"[from_scratch] FM random-init, AE loaded from {cfg_obj['model']['autoencoder']['ckpt_path']}",
              flush=True)
    else:
        fm_model, _ = load_river_model(model_cfg["config_path"], model_cfg["fm_ckpt"], device)
    fm_model.train()

    for p in fm_model.ae.parameters():
        p.requires_grad_(False)
    fm_model.ae.eval()

    if args.gaussian_noise:
        encoder = None
        encoder_ckpt = ""
        print("[Stage-0 adapter mode] encoder=None, x0 ~ N(0,I)", flush=True)
    else:
        encoder_ckpt = args.encoder_ckpt or train_cfg["encoder_ckpt"]
        encoder = build_encoder_from_ckpt(encoder_ckpt, device)

    crop_size = int(data_cfg.get("crop_size", 64))
    val_videos = int(data_cfg.get("val_videos", 30))
    split_seed = int(data_cfg.get("split_seed", 42))
    eval_split_mode = args.eval_split
    eval_train_max_samples = int(train_cfg.get("eval_train_max_samples", 4096))
    eval_val_max_samples = int(train_cfg.get("val_max_samples", 4096))
    eval_max_batches = int(train_cfg.get("eval_max_batches", 100))

    train_dataset = KTH64TMinusDataset(
        root=data_cfg["root"],
        split="train",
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

    if args.gaussian_noise or args.from_scratch:
        opt_params = fm_model.parameters()
        print("[optimizer] all model.parameters() (AE + VFR, matching paper)", flush=True)
    else:
        opt_params = fm_model.vector_field_regressor.parameters()
        print("[optimizer] VFR only (encoder finetune mode)", flush=True)
    optimizer = torch.optim.AdamW(
        opt_params,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    metrics_dir = Path(train_cfg["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_det = -1e9
    if args.resume:
        state = maybe_load_checkpoint(args.resume, device)
        if state is not None:
            fm_model.load_state_dict(strip_module_prefix(state["model"]))
            try:
                optimizer.load_state_dict(state["optimizer"])
            except (ValueError, RuntimeError) as e:
                print(f"[resume] skipped optimizer state (param group mismatch): {e}", flush=True)
            start_epoch = int(state.get("epoch", 0))
            best_det = float(state.get("best_det", best_det))
            global_step = int(state.get("global_step", 0))
            print(f"Resumed from {args.resume}, epoch={start_epoch}, step={global_step}")

    log_path = metrics_dir / "finetune_log.csv"
    if not log_path.exists() or start_epoch == 0:
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "train_psnr_det",
                    "train_psnr_sto",
                    "val_psnr_det",
                    "val_psnr_sto",
                ],
            )
            writer.writeheader()

    epochs = int(train_cfg["epochs"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    eval_every = max(1, int(train_cfg.get("eval_every", 1)))
    save_every = max(1, int(train_cfg.get("save_every", 5)))
    ar_every = max(1, int(train_cfg.get("autoregressive_eval_every", 5)))

    # Mixed precision
    use_amp = args.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else None
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16"))
    print(f"[precision] {args.precision}  autocast={use_amp}  scaler={scaler.is_enabled()}", flush=True)

    # Warmup + max_steps
    warmup_steps = int(args.warmup_steps)
    max_steps = int(args.max_steps)
    base_lr = float(train_cfg["lr"])
    global_step = 0

    # LR scheduler: polynomial decay with warmup (same schedule as RIVER)
    from transformers import get_polynomial_decay_schedule_with_warmup
    total_training_steps = max_steps if max_steps > 0 else (epochs * len(train_loader))
    lr_scheduler = get_polynomial_decay_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
        power=0.5,
    )
    print(f"[lr_schedule] polynomial_decay(warmup={warmup_steps}, total={total_training_steps}, power=0.5)",
          flush=True)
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
        f"Fine-tune FM: epochs={epochs}, train_batches={len(train_loader)}, "
        f"eval_train={len(train_eval_dataset)}, eval_val={len(val_eval_dataset)}, "
        f"eval_max_batches={eval_max_batches}, "
        f"eval_split={eval_split_mode}, eval_mode=no_warm_start+encoder_mean_and_sample_or_random_noise_forward+6_modes, "
        f"ar_cfg=(history={ar_history_frames}, predict={int(train_cfg.get('autoregressive_predict_frames', 30))}, nfe={int(train_cfg.get('autoregressive_nfe', 50))}, batch={ar_eval_batch_size}, modes_per_batch={ar_modes_per_batch})"
    )

    for epoch in range(start_epoch, epochs):
        fm_model.train()
        running_loss = 0.0
        n_steps_epoch = 0
        hit_max = False
        pbar = tqdm(train_loader, desc=f"finetune epoch {epoch + 1}/{epochs}", leave=False)

        for batch in pbar:
            cond = batch["condition"].to(device, non_blocking=True)
            ref = batch["reference"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            loss = fm_train_step(fm_model, encoder, cond, ref, target,
                                 autocast_ctx=autocast_ctx)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(fm_model.vector_field_regressor.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()

            running_loss += float(loss.item())
            n_steps_epoch += 1
            global_step += 1
            cur_lr = optimizer.param_groups[0]["lr"]
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "step": global_step, "lr": f"{cur_lr:.2e}"})

            if max_steps > 0 and global_step >= max_steps:
                hit_max = True
                break

        train_loss = running_loss / max(1, n_steps_epoch)
        eval_metrics_train = {"train_psnr_det": float("nan"), "train_psnr_sto": float("nan")}
        eval_metrics_val = {"val_psnr_det": float("nan"), "val_psnr_sto": float("nan")}

        if (epoch + 1) % eval_every == 0:
            eval_train_raw = eval_fm(
                model=fm_model,
                encoder=encoder,
                loader=train_eval_loader,
                nfe=int(train_cfg.get("eval_nfe", 50)),
                max_batches=eval_max_batches,
            )
            eval_val_raw = eval_fm(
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
                f"Epoch {epoch + 1}: train_loss={train_loss:.6f}, "
                f"train(det={eval_metrics_train['train_psnr_det']:.3f}, sto={eval_metrics_train['train_psnr_sto']:.3f}), "
                f"val(det={eval_metrics_val['val_psnr_det']:.3f}, sto={eval_metrics_val['val_psnr_sto']:.3f})"
            )

        with log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "train_psnr_det",
                    "train_psnr_sto",
                    "val_psnr_det",
                    "val_psnr_sto",
                ],
            )
            writer.writerow(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_psnr_det": eval_metrics_train["train_psnr_det"],
                    "train_psnr_sto": eval_metrics_train["train_psnr_sto"],
                    "val_psnr_det": eval_metrics_val["val_psnr_det"],
                    "val_psnr_sto": eval_metrics_val["val_psnr_sto"],
                }
            )

        if (epoch + 1) % ar_every == 0:
            ar_dir = metrics_dir / "autoregressive"
            ar_dir.mkdir(parents=True, exist_ok=True)
            ar_modes = [m for m in AR_EVAL_MODES if encoder is not None or m[1] == "random"]
            total_modes = len(ar_modes)
            print(
                f"[AR][epoch {epoch + 1}] start {total_modes} modes with modes_per_batch={ar_modes_per_batch}",
                flush=True,
            )
            all_start = time.time()
            mode_specs = []
            for mode_idx, (mode_name, noise_mode, conditioning_mode) in enumerate(ar_modes):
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
            first_mode_metrics = ar_mode_results[ar_modes[0][0]]
            if not bool(first_mode_metrics.get("fvd_enabled", False)):
                print(
                    f"[AR][epoch {epoch + 1}] FVD unavailable: {first_mode_metrics.get('fvd_unavailable_reason', '')}",
                    flush=True,
                )
            for mode_idx, (mode_name, _, _) in enumerate(ar_modes):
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
            "model": fm_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_det": best_det,
            "model_config": fm_model.config,
            "source_ckpt": model_cfg["fm_ckpt"],
            "encoder_ckpt": encoder_ckpt,
        }
        save_checkpoint(state, ckpt_dir / "fm_finetune_latest.pt")

        if (epoch + 1) % save_every == 0:
            save_checkpoint(state, ckpt_dir / f"fm_finetune_epoch{epoch + 1:03d}.pt")

        if eval_metrics_val["val_psnr_det"] > best_det:
            best_det = eval_metrics_val["val_psnr_det"]
            state["best_det"] = best_det
            save_checkpoint(state, ckpt_dir / "fm_finetune_best.pt")

        if hit_max:
            print(f"[max_steps] reached {global_step}/{max_steps} at epoch {epoch+1}, stopping.",
                  flush=True)
            break

    summary = {
        "best_val_psnr_det": best_det,
        "epochs": epochs,
        "log_csv": str(log_path),
    }
    with (metrics_dir / "finetune_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
