"""HDF5 video-triplet dataset (frames t-2, t-1 -> t) shared by KTH, BAIR and CLEVRER."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _sorted_numeric_keys(keys: Sequence[str]) -> List[str]:
    return sorted(keys, key=lambda x: int(x))


@dataclass(frozen=True)
class VideoRef:
    shard_idx: int
    video_key: str
    length: int


class KTH64ShardIndex:
    """Index helper for KTH64 HDF5 shards."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"KTH64 root not found: {self.root}")

        self.shard_paths = sorted(list(self.root.glob("*.hdf5")) + list(self.root.glob("*.h5")))
        if not self.shard_paths:
            raise FileNotFoundError(f"No HDF5 shards found under: {self.root}")

        self.video_refs: List[VideoRef] = []
        for shard_idx, shard_path in enumerate(self.shard_paths):
            with h5py.File(shard_path, "r") as f:
                if "len" not in f:
                    raise KeyError(f"Shard missing 'len' group: {shard_path}")
                len_keys = _sorted_numeric_keys(list(f["len"].keys()))
                for video_key in len_keys:
                    video_len = int(f["len"][video_key][()])
                    self.video_refs.append(VideoRef(shard_idx=shard_idx, video_key=video_key, length=video_len))

        self._file_handles: Dict[int, h5py.File] = {}

    def __len__(self) -> int:
        return len(self.video_refs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file_handles"] = {}
        return state

    def _get_file(self, shard_idx: int) -> h5py.File:
        handle = self._file_handles.get(shard_idx)
        if handle is None:
            handle = h5py.File(self.shard_paths[shard_idx], "r")
            self._file_handles[shard_idx] = handle
        return handle

    def get_video_length(self, video_idx: int) -> int:
        return self.video_refs[video_idx].length

    def load_frames(self, video_idx: int, frame_ids: Sequence[int]) -> Tuple[np.ndarray, ...]:
        ref = self.video_refs[video_idx]
        for fid in frame_ids:
            if fid < 0 or fid >= ref.length:
                raise IndexError(f"Frame id {fid} out of range for video {video_idx} with len={ref.length}")
        f = self._get_file(ref.shard_idx)
        video_group = f[ref.video_key]
        return tuple(video_group[str(int(fid))][()] for fid in frame_ids)



def build_video_split(num_videos: int, val_videos: int = 30, split_seed: int = 42) -> Tuple[List[int], List[int]]:
    """Hold out `val_videos` random videos (seeded) for validation; the rest are used for training."""
    if num_videos <= 1:
        raise ValueError("num_videos must be > 1")
    if val_videos <= 0 or val_videos >= num_videos:
        raise ValueError(f"val_videos must be in [1, {num_videos - 1}], got {val_videos}")

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(num_videos)
    val_idx = sorted(perm[:val_videos].tolist())
    val_set = set(val_idx)
    train_idx = [i for i in range(num_videos) if i not in val_set]
    return train_idx, val_idx


class KTH64TMinusDataset(Dataset):
    """Fixed triplet dataset where condition=t-2, reference=t-1, target=t."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        crop_size: int = 64,
        val_videos: int = 30,
        split_seed: int = 42,
        max_samples: int = 0,
    ):
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split}")

        self.index = KTH64ShardIndex(root)
        self.crop_size = int(crop_size)
        self.split = split

        train_video_idx, val_video_idx = build_video_split(
            num_videos=len(self.index),
            val_videos=val_videos,
            split_seed=split_seed,
        )
        self.video_indices = train_video_idx if split == "train" else val_video_idx

        self.samples: List[Tuple[int, int]] = []
        self.sample_ids: List[str] = []
        for vid in self.video_indices:
            vlen = self.index.get_video_length(vid)
            for target_idx in range(2, vlen):
                start_idx = target_idx - 2
                self.samples.append((vid, start_idx))
                self.sample_ids.append(self.encode_sample_id(vid, start_idx))

        if max_samples > 0:
            self.samples = self.samples[:max_samples]
            self.sample_ids = self.sample_ids[:max_samples]

        self.sample_id_to_index = {sid: i for i, sid in enumerate(self.sample_ids)}
        print(
            f"KTH64TMinusDataset[{split}] videos={len(self.video_indices)} "
            f"samples={len(self.samples)} crop={self.crop_size}"
        )

    @staticmethod
    def encode_sample_id(video_idx: int, start_idx: int) -> str:
        return f"v{video_idx:05d}_t{start_idx:05d}"

    @staticmethod
    def decode_sample_id(sample_id: str) -> Tuple[int, int]:
        left, right = sample_id.split("_")
        video_idx = int(left[1:])
        start_idx = int(right[1:])
        return video_idx, start_idx

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _to_tensor(frame: np.ndarray) -> torch.Tensor:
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

        t = torch.from_numpy(arr).permute(2, 0, 1).float()
        return t / 127.5 - 1.0

    def _center_crop(self, frame: torch.Tensor) -> torch.Tensor:
        _, h, w = frame.shape
        cs = self.crop_size
        if cs > h or cs > w:
            raise ValueError(f"crop_size={cs} larger than frame size {(h, w)}")
        if cs == h and cs == w:
            return frame
        top = (h - cs) // 2
        left = (w - cs) // 2
        return frame[:, top: top + cs, left: left + cs]

    def __getitem__(self, idx: int):
        video_idx, start_idx = self.samples[idx]
        cond_np, ref_np, target_np = self.index.load_frames(video_idx, [start_idx, start_idx + 1, start_idx + 2])

        cond = self._center_crop(self._to_tensor(cond_np))
        ref = self._center_crop(self._to_tensor(ref_np))
        target = self._center_crop(self._to_tensor(target_np))
        sample_id = self.encode_sample_id(video_idx, start_idx)

        return {
            "condition": cond,
            "reference": ref,
            "target": target,
            "sample_id": sample_id,
            "video_idx": video_idx,
            "start_idx": start_idx,
        }
