"""Convert BAIR softmotion30_44k TFRecord shards → HDF5 in the layout used by
`dataset.triplet_dataset.KTH64ShardIndex`:

    f['len'][<video_id>][()] = int  # frame count
    f[<video_id>][str(i)][()]  = np.uint8 (H, W, 3)  for i in 0..T-1

Each BAIR trajectory has 30 frames of 64x64x3 raw uint8 bytes stored under
`{step}/image_aux1/encoded` (we use the auxiliary camera view per SRVP/paper
convention). We chunk trajectories into shards matching the existing file
naming scheme (shard_0001.hdf5, ...).

Usage:

    python -m dataset.bair_tfrecord_to_h5 \
        --tfrecord-dir data/bair64/softmotion30_44k/train \
        --out-dir data/bair64/BAIR64_h5/train \
        --shards-per-split 6 \
        --image-key image_aux1
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf


BAIR_FRAMES = 30
BAIR_H = BAIR_W = 64
BAIR_C = 3
RAW_FRAME_BYTES = BAIR_H * BAIR_W * BAIR_C  # 12288


def _decode_frame(raw_bytes: bytes) -> np.ndarray:
    """BAIR raw uint8 HWC bytes → np.uint8 (H, W, 3)."""
    if len(raw_bytes) != RAW_FRAME_BYTES:
        # Some BAIR re-packs use JPEG-encoded images; fall back to tf.image.decode.
        img = tf.image.decode_image(raw_bytes, channels=3).numpy()
        if img.shape[0] != BAIR_H or img.shape[1] != BAIR_W:
            img = tf.image.resize(img, [BAIR_H, BAIR_W], method="bilinear").numpy().astype(np.uint8)
        return img
    return np.frombuffer(raw_bytes, dtype=np.uint8).reshape(BAIR_H, BAIR_W, BAIR_C)


def trajectories(tfrecord_files, image_key: str):
    """Yield (video_idx, frames: np.uint8 (30, H, W, 3)) tuples across tfrecord files."""
    raw_ds = tf.data.TFRecordDataset(list(tfrecord_files))
    video_idx = 0
    for raw in raw_ds:
        ex = tf.train.Example()
        ex.ParseFromString(raw.numpy())
        feats = ex.features.feature
        frames = np.empty((BAIR_FRAMES, BAIR_H, BAIR_W, BAIR_C), dtype=np.uint8)
        for step in range(BAIR_FRAMES):
            key = f"{step}/{image_key}/encoded"
            if key not in feats:
                raise KeyError(f"Missing {key} in example {video_idx}")
            frames[step] = _decode_frame(feats[key].bytes_list.value[0])
        yield video_idx, frames
        video_idx += 1


def write_shard(shard_path: Path, buffer):
    """Write a list of (video_idx, frames) pairs to a single HDF5 shard."""
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(shard_path, "w") as f:
        len_grp = f.create_group("len")
        for vid_in_shard, (vid_global, frames) in enumerate(buffer):
            key = str(vid_in_shard)  # video id is shard-local index as a string
            len_grp.create_dataset(key, data=np.int64(frames.shape[0]))
            g = f.create_group(key)
            for t in range(frames.shape[0]):
                g.create_dataset(str(t), data=frames[t], dtype="uint8", compression="gzip", compression_opts=4)
    print(f"  wrote {shard_path} ({len(buffer)} videos)")


def convert_split(tfrecord_dir: Path, out_dir: Path, shards_per_split: int, image_key: str):
    tfrecord_files = sorted(glob.glob(str(tfrecord_dir / "*.tfrecords")))
    if not tfrecord_files:
        raise FileNotFoundError(f"No .tfrecords under {tfrecord_dir}")
    print(f"Converting {len(tfrecord_files)} tfrecord file(s) at {out_dir}", flush=True)

    # Single-pass streaming: fixed trajectories-per-shard by consuming files in
    # round-robin fashion. `shards_per_split` here = target number of output
    # shards; we split tfrecord files evenly among them.
    groups = [tfrecord_files[i::shards_per_split] for i in range(shards_per_split)]
    out_dir.mkdir(parents=True, exist_ok=True)

    for shard_idx, group in enumerate(groups, start=1):
        if not group:
            continue
        print(f"Shard {shard_idx}/{shards_per_split}: {len(group)} tfrecord file(s)", flush=True)
        buffer = []
        for vid_global, frames in trajectories(group, image_key):
            buffer.append((vid_global, frames))
            if len(buffer) % 500 == 0:
                print(f"  shard {shard_idx}: buffered {len(buffer)} videos so far", flush=True)
        if buffer:
            write_shard(out_dir / f"shard_{shard_idx:04d}.hdf5", buffer)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tfrecord-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shards-per-split", type=int, default=6)
    p.add_argument("--image-key", choices=["image_aux1", "image_main"], default="image_aux1")
    return p.parse_args()


def main():
    args = parse_args()
    convert_split(args.tfrecord_dir, args.out_dir, args.shards_per_split, args.image_key)


if __name__ == "__main__":
    main()
