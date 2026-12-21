"""Convert CLEVRER mp4 videos to HDF5 shards (parallel ffmpeg decoding).

Frames are decoded and resized with `ffmpeg -vf scale=<size>:<size>` (rgb24), the
preprocessing our CLEVRER models were trained and evaluated with. Videos are indexed
in sorted path order; unreadable videos are skipped.

Usage:
    python -m dataset.convert_clevrer_to_h5 --video_dir data/clevrer/raw/val --out_dir data/clevrer/clevrer_h5/val
"""
import os, sys, glob, h5py, subprocess, numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

def read_video(args):
    mp4_path, size = args
    cmd = ["ffmpeg", "-i", mp4_path, "-vf", f"scale={size}:{size}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-v", "error", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or len(r.stdout) == 0:
        return None
    raw = np.frombuffer(r.stdout, dtype=np.uint8)
    n = len(raw) // (size * size * 3)
    return raw.reshape(n, size, size, 3) if n > 0 else None

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--shard_size", type=int, default=1000)
    p.add_argument("--workers", type=int, default=min(16, cpu_count()))
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mp4s = sorted(glob.glob(os.path.join(args.video_dir, "**/*.mp4"), recursive=True))
    print(f"Found {len(mp4s)} videos, {args.workers} workers, size={args.size}", flush=True)

    pool = Pool(args.workers)
    
    for shard_start in range(0, len(mp4s), args.shard_size):
        shard_num = shard_start // args.shard_size + 1
        shard_path = os.path.join(args.out_dir, f"shard_{shard_num:04d}.hdf5")
        if os.path.exists(shard_path):
            print(f"  shard {shard_num}: exists, skip", flush=True)
            continue

        batch = mp4s[shard_start:shard_start + args.shard_size]
        print(f"  shard {shard_num}: {len(batch)} videos...", end="", flush=True)

        results = list(pool.imap(read_video, [(m, args.size) for m in batch]))

        h5 = h5py.File(shard_path, "w")
        len_grp = h5.create_group("len")
        count = 0
        for i, frames in enumerate(results):
            if frames is None:
                continue
            vid_idx = shard_start + i
            grp = h5.create_group(str(vid_idx))
            for fi in range(len(frames)):
                grp.create_dataset(str(fi), data=frames[fi])
            len_grp.create_dataset(str(vid_idx), data=len(frames))
            count += 1
        h5.close()
        sz = os.path.getsize(shard_path) / 1e9
        print(f" {count} videos, {sz:.1f}G", flush=True)

    pool.close()
    print(f"\nDone: {len(glob.glob(os.path.join(args.out_dir, 'shard_*.hdf5')))} shards")

if __name__ == "__main__":
    main()
