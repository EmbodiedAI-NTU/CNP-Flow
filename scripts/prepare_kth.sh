#!/usr/bin/env bash
# KTH (64x64): download -> extract frames -> HDF5 shard -> person/action metadata.
# Output: data/kth64/KTH64_h5/{shard_0001.hdf5, persons.pkl, targets.pkl}
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=data/kth64
mkdir -p "$ROOT/raw" "$ROOT/frames/all"

for action in boxing handclapping handwaving jogging running walking; do
  [ -f "$ROOT/raw/${action}.zip" ] || wget -c -O "$ROOT/raw/${action}.zip" "https://www.csc.kth.se/cvap/actions/${action}.zip"
  python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$ROOT/raw/${action}.zip" "$ROOT/raw/${action}"
done

# 25 fps, resized to 64x64 (same as SRVP / RIVER)
for avi in "$ROOT"/raw/*/*.avi; do
  name=$(basename "$avi" .avi)
  out="$ROOT/frames/all/$name"
  [ -d "$out" ] && continue
  mkdir -p "$out"
  ffmpeg -loglevel error -i "$avi" -r 25 -s 64x64 "$out/%05d.png"
done

python -m dataset.convert_to_h5 --data_dir "$ROOT/frames" --out_dir "$ROOT/KTH64_h5" \
  --splits all --flat --image_size 64 --extension png
python -m dataset.make_kth_metadata --frames_dir "$ROOT/frames/all" --h5_dir "$ROOT/KTH64_h5"
