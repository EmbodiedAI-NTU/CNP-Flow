#!/usr/bin/env bash
# CLEVRER (128x128, 128 frames / video): download mp4 -> HDF5 shards (1000 videos / shard).
# Output: data/clevrer/clevrer_h5/{train,val}/shard_*.hdf5
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=data/clevrer
mkdir -p "$ROOT/raw"

[ -f "$ROOT/raw/video_train.zip" ] || \
  wget -c -O "$ROOT/raw/video_train.zip" http://data.csail.mit.edu/clevrer/videos/train/video_train.zip
[ -f "$ROOT/raw/video_validation.zip" ] || \
  wget -c -O "$ROOT/raw/video_validation.zip" http://data.csail.mit.edu/clevrer/videos/validation/video_validation.zip
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$ROOT/raw/video_train.zip" "$ROOT/raw/train"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$ROOT/raw/video_validation.zip" "$ROOT/raw/val"

python -m dataset.convert_clevrer_to_h5 --video_dir "$ROOT/raw/train" --out_dir "$ROOT/clevrer_h5/train" --size 128
python -m dataset.convert_clevrer_to_h5 --video_dir "$ROOT/raw/val"   --out_dir "$ROOT/clevrer_h5/val"   --size 128
