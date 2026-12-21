<h1 align="center">
  <br>
  Learning Conditional Source Distribution
  <br>
  via Flow Reversal for Temporal Flow Matching
  <br>
</h1>

<h3 align="center"><a href="https://arxiv.org/abs/2610.05349">Paper</a></h3>

<p align="center">
  <br>
  <img src="assets/teaser.png" width="94%" alt="CNP-Flow teaser">
  <br><br>
</p>

🎉 **Accepted to ICLR 2027.**

## Set Up the Environment

Tested on Linux with AMD MI300X (ROCm 7.2). For NVIDIA GPUs, swap the PyTorch wheels in `environment.yml`.

```bash
conda env create -f environment.yml
conda activate cnp-flow
# I3D (TF-Hub, SRVP protocol) for FVD; download once on a machine with internet
export TFHUB_CACHE_DIR=$PWD/.tfhub_cache
python -c "import tensorflow_hub as hub; hub.load('https://tfhub.dev/deepmind/i3d-kinetics-400/1')"
```

## Run the Experiments

CNP-Flow trains in three stages on top of a pretrained [RIVER](https://github.com/Araachie/river)-style model: reverse ODE → train the Conditional Noise Predictor (CNP) → fine-tune flow matching. Each dataset has one config, `configs/<dataset>/pipeline.yaml`. Commands are shown for KTH; replace `kth` with `bair` or `clevrer` and use the per-dataset flags listed in each step.

### 1. Prepare the datasets and pretrained checkpoints

Run each command once.

```bash
# KTH 64x64 -> data/kth64/KTH64_h5
bash scripts/prepare_kth.sh
# BAIR 64x64 -> data/bair64/BAIR64_h5
bash scripts/prepare_bair.sh
# CLEVRER 128x128 -> data/clevrer/clevrer_h5
bash scripts/prepare_clevrer.sh

# Pretrained RIVER weights (KTH, CLEVRER)
mkdir -p models/kth models/clevrer models/bair
wget -O models/kth/vqvae.ckpt    https://huggingface.co/cvg-unibe/river_kth_64/resolve/main/vqvae.ckpt
wget -O models/kth/model.pth     https://huggingface.co/cvg-unibe/river_kth_64/resolve/main/model.pth
wget -O models/clevrer/vqvae.pth https://huggingface.co/cvg-unibe/river_clevrer_128/resolve/main/vqvae.pth
wget -O models/clevrer/model.pth https://huggingface.co/cvg-unibe/river_clevrer_128/resolve/main/model.pth
```

For BAIR, train the autoencoder and the flow-matching model (N(0, I) source) first.

```bash
python training/train_bair_autoencoder.py --data_root data/bair64/BAIR64_h5/train --save_dir checkpoints/bair_autoencoder
cp checkpoints/bair_autoencoder/vqvae_best.ckpt models/bair/vqvae.ckpt
python training/finetune_fm.py --config configs/bair/pretrain_fm.yaml --from_scratch --gaussian_noise \
  --precision bf16 --warmup_steps 5000 --max_steps 376810 --eval-split val --quick-eval
cp checkpoints/bair_pretrain/fm_finetune_best.pt models/bair/model.pth
```

### 2. Stage 1: Reverse ODE

```bash
# KTH: --reverse_steps 100 --reverse_method euler --batch_size 2048
# BAIR: --reverse_steps 50 --reverse_method rk4 --batch_size 512
# CLEVRER: --reverse_steps 20 --reverse_method euler --batch_size 1024
torchrun --standalone --nproc_per_node=8 training/reverse_ode.py --config configs/kth/pipeline.yaml \
  --mode batch --reverse_steps 100 --reverse_method euler --batch_size 2048
```

### 3. Stage 2: Train the noise predictor

```bash
# BAIR / CLEVRER: --eval-split val
python training/train_noise_predictor.py --config configs/kth/pipeline.yaml \
  --eval-split srvp_test --quick-eval --quick-ar-max-videos 32
```

### 4. Stage 3: Fine-tune flow matching

```bash
# BAIR: --precision bf16 --warmup_steps 1000 --max_steps 50000 --eval-split val
# CLEVRER: --max_steps 150000 --eval-split val   (LR schedule length; training stops after 8 epochs, set in the config)
python training/finetune_fm.py --config configs/kth/pipeline.yaml --max_steps 200000 \
  --eval-split srvp_test --quick-eval --quick-ar-max-videos 32
```

Checkpoints are saved to `checkpoints/<dataset>/`.

### 5. Evaluate

Each config's `evaluation` section sets the protocol: KTH 10→30, BAIR 1→15, CLEVRER 2→14, on 256 test videos with 100 samples each. The script reports PSNR / SSIM (best-of-100 and average) and FVD (TF-Hub I3D, all 25,600 samples).

```bash
torchrun --standalone --nproc_per_node=8 training/evaluate.py --config configs/kth/pipeline.yaml \
  --fm_ckpt checkpoints/kth/fm_finetune_best.pt --encoder_ckpt checkpoints/kth/encoder_best.pt \
  --modes cnp_sample --output_dir results/kth/eval
```

## Citation

```bibtex
@misc{tu2026learningconditionalsourcedistribution,
  title={Learning Conditional Source Distribution via Flow Reversal for Temporal Flow Matching},
  author={Kuan-Hsun Tu and Hsuan-Chi Liu and Jia-Wei Liao and Chien-Sheng Chiang
          and Cheng-Fu Chou and Tsung-Wei Ke},
  year={2026},
  eprint={2610.05349},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.05349},
}
```
