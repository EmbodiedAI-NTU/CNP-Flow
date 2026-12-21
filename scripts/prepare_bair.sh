#!/usr/bin/env bash
# BAIR robot pushing (64x64, 30 frames / trajectory): download TFRecords -> HDF5 shards.
# Output: data/bair64/BAIR64_h5/{train,test}/shard_*.hdf5   (requires `tensorflow` for reading TFRecords)
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=data/bair64
mkdir -p "$ROOT"

[ -f "$ROOT/bair_robot_pushing_dataset_v0.tar" ] || \
  wget -c -O "$ROOT/bair_robot_pushing_dataset_v0.tar" http://rail.eecs.berkeley.edu/datasets/bair_robot_pushing_dataset_v0.tar
[ -d "$ROOT/softmotion30_44k" ] || tar -xf "$ROOT/bair_robot_pushing_dataset_v0.tar" -C "$ROOT"

# 43,264 train trajectories -> 6 shards; 256 test trajectories -> 1 shard (aux1 camera, SRVP convention)
python -m dataset.bair_tfrecord_to_h5 --tfrecord-dir "$ROOT/softmotion30_44k/train" \
  --out-dir "$ROOT/BAIR64_h5/train" --shards-per-split 6 --image-key image_aux1
python -m dataset.bair_tfrecord_to_h5 --tfrecord-dir "$ROOT/softmotion30_44k/test" \
  --out-dir "$ROOT/BAIR64_h5/test" --shards-per-split 1 --image-key image_aux1
