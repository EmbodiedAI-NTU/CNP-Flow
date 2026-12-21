"""Noise pair dataset for training noise encoder on fixed t-2,t-1 conditioning."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from dataset.triplet_dataset import KTH64TMinusDataset


class NoisePairTMinusDataset(Dataset):
    """Load (condition, target_noise, target_frame) from reverse-ODE chunks."""

    def __init__(
        self,
        data_root: str,
        noise_dir: str,
        crop_size: int = 64,
        val_videos: int = 30,
        split_seed: int = 42,
        max_samples: int = 0,
    ):
        self.noise_dir = Path(noise_dir)
        if not self.noise_dir.exists():
            raise FileNotFoundError(f"noise_dir not found: {self.noise_dir}")

        self.triplet_ds = KTH64TMinusDataset(
            root=data_root,
            split="train",
            crop_size=crop_size,
            val_videos=val_videos,
            split_seed=split_seed,
        )

        self.records: List[Tuple[int, int, torch.Tensor]] = []
        # Support both single-GPU output_dir/chunk_*.pt and multi-GPU output_dir/rank_xx/chunk_*.pt
        chunk_files = sorted(self.noise_dir.rglob("chunk_*.pt"))
        if not chunk_files:
            raise FileNotFoundError(f"No chunk_*.pt found in {self.noise_dir}")

        for cf in chunk_files:
            chunk = torch.load(cf, map_location="cpu")
            noises = chunk["noises"]
            video_indices = chunk.get("video_indices")
            start_indices = chunk.get("start_indices")

            if video_indices is not None and start_indices is not None:
                for i in range(noises.shape[0]):
                    self.records.append((int(video_indices[i]), int(start_indices[i]), noises[i].float()))
                continue

            sample_ids = chunk.get("sample_ids")
            if sample_ids is None:
                raise KeyError(
                    f"Chunk {cf} missing both (video_indices,start_indices) and sample_ids"
                )
            for i, sid in enumerate(sample_ids):
                vid, start = KTH64TMinusDataset.decode_sample_id(sid)
                self.records.append((vid, start, noises[i].float()))

        if max_samples > 0:
            self.records = self.records[:max_samples]

        print(
            f"NoisePairTMinusDataset loaded {len(self.records)} samples from {len(chunk_files)} chunks"
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        video_idx, start_idx, target_noise = self.records[idx]
        sample_id = KTH64TMinusDataset.encode_sample_id(video_idx, start_idx)
        triplet_idx = self.triplet_ds.sample_id_to_index.get(sample_id)
        if triplet_idx is None:
            raise KeyError(f"Sample id not found in triplet dataset: {sample_id}")

        sample = self.triplet_ds[triplet_idx]
        condition = torch.cat([sample["condition"], sample["reference"]], dim=0)
        return {
            "condition": condition,
            "target_noise": target_noise,
            "target": sample["target"],
            "sample_id": sample_id,
        }
