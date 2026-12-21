"""Train the BAIR autoencoder (ldm-vq f8_small VQGAN) used by CNP-Flow on BAIR.

Loss = L1 + beta_lpips * LPIPS + beta_vq * VQ + beta_gan * adaptive_weight * G_loss,
with a PatchGAN discriminator (hinge loss) switched on after --disc_start_steps.
Defaults reproduce our setting (batch 128, beta_vq 1.0, beta_gan 0.8, GAN from step 20k, ~300k steps).
The best checkpoint (by validation PSNR) is written to <save_dir>/vqvae_best.ckpt.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import lpips  # https://github.com/richzhang/PerceptualSimilarity

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.vqgan.taming.autoencoder import VQModel, vq_f8_small_ddconfig


# ================================ PatchGAN (NLayerDiscriminator) ================================
# Direct port of taming-transformers/taming/modules/discriminator/model.py
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class PatchDiscriminator(nn.Module):
    def __init__(self, input_nc: int = 3, ndf: int = 64, n_layers: int = 3, use_actnorm: bool = False):
        super().__init__()
        norm_layer = nn.BatchNorm2d if not use_actnorm else nn.Identity
        use_bias = norm_layer == nn.Identity
        kw, padw = 4, 1
        layers = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult, nf_mult_prev = 1, 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw),
        ]
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


def hinge_d_loss(logits_real: torch.Tensor, logits_fake: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean())


def calculate_adaptive_weight(recon_loss: torch.Tensor, g_loss: torch.Tensor, last_layer: torch.Tensor) -> torch.Tensor:
    grads_r = torch.autograd.grad(recon_loss, last_layer, retain_graph=True)[0]
    grads_g = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    w = (grads_r.norm() + 1e-4) / (grads_g.norm() + 1e-4)
    return torch.clamp(w, 0.0, 1e4).detach()


# ================================ Dataset (same as v1) ================================
class BAIRFrameDataset(Dataset):
    def __init__(self, shard_dir: str, crop_size: int = 64):
        self.shard_paths = sorted(
            glob.glob(str(Path(shard_dir) / "*.hdf5")) + glob.glob(str(Path(shard_dir) / "*.h5"))
        )
        if not self.shard_paths:
            raise FileNotFoundError(shard_dir)
        self.crop_size = int(crop_size)
        self.entries = []
        for si, sp in enumerate(self.shard_paths):
            with h5py.File(sp, "r") as f:
                for vk in sorted(f["len"].keys(), key=lambda x: int(x)):
                    vlen = int(f["len"][vk][()])
                    for t in range(vlen):
                        self.entries.append((si, vk, t))
        self._handles = {}

    def __len__(self):
        return len(self.entries)

    def _get(self, si):
        h = self._handles.get(si)
        if h is None:
            h = h5py.File(self.shard_paths[si], "r")
            self._handles[si] = h
        return h

    def __getitem__(self, idx):
        si, vk, t = self.entries[idx]
        f = self._get(si)
        img = f[vk][str(t)][()]
        if img.shape[0] > self.crop_size or img.shape[1] > self.crop_size:
            top = (img.shape[0] - self.crop_size) // 2
            left = (img.shape[1] - self.crop_size) // 2
            img = img[top:top + self.crop_size, left:left + self.crop_size]
        return torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0


def psnr_batch(recon, target):
    r = ((recon + 1.0) / 2.0).clamp(0, 1)
    t = ((target + 1.0) / 2.0).clamp(0, 1)
    mse = torch.mean((r - t) ** 2).clamp_min(1e-10)
    return float(10.0 * torch.log10(1.0 / mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--crop_size", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--disc_lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--beta_vq", type=float, default=1.0)
    ap.add_argument("--beta_lpips", type=float, default=1.0, help="perceptual loss weight")
    ap.add_argument("--beta_gan", type=float, default=0.8, help="adversarial loss weight (scaled by adaptive)")
    ap.add_argument("--disc_start_steps", type=int, default=20000, help="start GAN loss after N steps")
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every_epochs", type=int, default=1)
    ap.add_argument("--val_max_samples", type=int, default=2048)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--resume_from", type=str, default="", help="optional checkpoint to resume the autoencoder from")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    # ---- Models ----
    ddconfig = dict(vq_f8_small_ddconfig)
    ae = VQModel(ddconfig=ddconfig).to(device)
    if args.resume_from:
        sd = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        missing, unexpected = ae.load_state_dict(sd, strict=False)
        print(f"[resume] loaded {args.resume_from}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    disc = PatchDiscriminator(input_nc=3, ndf=64, n_layers=3).to(device)
    disc.apply(weights_init)

    # LPIPS (VGG backbone). lpips expects inputs in [-1, 1] (which we use).
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    print(f"[model] AE params={sum(p.numel() for p in ae.parameters())/1e6:.1f}M | "
          f"Disc params={sum(p.numel() for p in disc.parameters())/1e6:.1f}M", flush=True)

    # ---- Data ----
    full_ds = BAIRFrameDataset(args.data_root, crop_size=args.crop_size)
    n_val = max(256, min(args.val_max_samples, int(len(full_ds) * 0.01)))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(full_ds))
    val_idx = perm[:n_val].tolist()
    train_idx = perm[n_val:].tolist()
    train_ds = torch.utils.data.Subset(full_ds, train_idx)
    val_ds = torch.utils.data.Subset(full_ds, val_idx)
    print(f"[data] train={len(train_ds)} val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    opt_ae = torch.optim.AdamW(ae.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.0, betas=(0.5, 0.9))

    def get_lr(step, base):
        return base * min(1.0, step / max(1, args.warmup_steps))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_val_psnr = -float("inf")
    for epoch in range(1, args.epochs + 1):
        ae.train(); disc.train()
        t0 = time.time()
        run = {"recon": 0, "lpips": 0, "vq": 0, "g": 0, "d": 0, "psnr": 0, "cnt": 0}
        for x in train_loader:
            x = x.to(device, non_blocking=True)
            for g in opt_ae.param_groups: g["lr"] = get_lr(global_step, args.lr)
            for g in opt_d.param_groups: g["lr"] = get_lr(global_step, args.disc_lr)

            # --- AE step ---
            opt_ae.zero_grad(set_to_none=True)
            recon, emb_loss = ae(x)
            recon_l1 = F.l1_loss(recon, x)
            with torch.autocast(device_type="cuda", enabled=False):
                lpips_loss = lpips_fn(recon, x).mean()
            # GAN term (after warmup)
            do_gan = global_step >= args.disc_start_steps
            if do_gan:
                logits_fake = disc(recon)
                g_loss = -logits_fake.mean()
                # adaptive weight on GAN (taming recipe)
                try:
                    last_layer = ae.decoder.conv_out.weight
                    d_weight = calculate_adaptive_weight(recon_l1 + args.beta_lpips * lpips_loss, g_loss, last_layer)
                except RuntimeError:
                    d_weight = torch.tensor(1.0, device=device)
            else:
                g_loss = torch.tensor(0.0, device=device)
                d_weight = torch.tensor(0.0, device=device)

            loss_ae = recon_l1 + args.beta_lpips * lpips_loss + args.beta_vq * emb_loss + d_weight * args.beta_gan * g_loss
            loss_ae.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(ae.parameters(), args.grad_clip)
            opt_ae.step()

            # --- D step ---
            d_loss_val = 0.0
            if do_gan:
                opt_d.zero_grad(set_to_none=True)
                logits_real = disc(x.detach())
                logits_fake = disc(recon.detach())
                d_loss = hinge_d_loss(logits_real, logits_fake)
                d_loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
                opt_d.step()
                d_loss_val = float(d_loss.item())

            with torch.no_grad():
                run["recon"] += float(recon_l1.item())
                run["lpips"] += float(lpips_loss.item())
                run["vq"] += float(emb_loss.item())
                run["g"] += float(g_loss.item()) * float(d_weight.item() if isinstance(d_weight, torch.Tensor) else d_weight)
                run["d"] += d_loss_val
                run["psnr"] += psnr_batch(recon.detach(), x)
                run["cnt"] += 1

            global_step += 1
            if global_step % args.log_every == 0:
                n = max(1, run["cnt"])
                print(
                    f"[ep {epoch:02d} step {global_step:6d}] lr={get_lr(global_step, args.lr):.2e} "
                    f"recon_l1={run['recon']/n:.4f} lpips={run['lpips']/n:.4f} vq={run['vq']/n:.4f} "
                    f"g={run['g']/n:.4f} d={run['d']/n:.4f} PSNR_train={run['psnr']/n:.2f} dB "
                    f"({time.time()-t0:.0f}s)", flush=True)

        # ---- VAL ----
        ae.eval()
        with torch.no_grad():
            val_l1, val_psnr, val_n = 0.0, 0.0, 0
            for x in val_loader:
                x = x.to(device, non_blocking=True)
                recon, _ = ae(x)
                val_l1 += float(F.l1_loss(recon, x).item()) * x.shape[0]
                val_psnr += psnr_batch(recon, x) * x.shape[0]
                val_n += x.shape[0]
            val_l1 /= max(1, val_n); val_psnr /= max(1, val_n)

        print(f"[ep {epoch:02d} VAL] recon_l1={val_l1:.4f} PSNR={val_psnr:.2f} dB (n={val_n})", flush=True)

        state = {"state_dict": ae.state_dict(), "epoch": epoch,
                 "val_psnr": val_psnr, "val_recon_l1": val_l1}
        torch.save(state, save_dir / "vqvae_last.ckpt")
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save(state, save_dir / "vqvae_best.ckpt")
            print(f"[save] new BEST val_psnr={val_psnr:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
