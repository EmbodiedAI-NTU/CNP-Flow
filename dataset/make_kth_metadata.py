"""Write persons.pkl / targets.pkl next to the KTH HDF5 shards.

The KTH shard stores videos in the sorted order of their frame directories
(``person01_boxing_d1``, ``person01_boxing_d2``, ...), so video index ``i`` is the
i-th sorted directory. We record, for every video index, its person id (1..25) and
action id (0..5, alphabetical: boxing, handclapping, handwaving, jogging, running,
walking). These files drive the standard SRVP / RIVER protocol:
train = persons 1-20, test = persons 21-25.

Usage:
    python -m dataset.make_kth_metadata --frames_dir data/kth64/frames/all --h5_dir data/kth64/KTH64_h5
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
from collections import defaultdict

ACTIONS = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]
PATTERN = re.compile(r"person(\d+)_([a-z]+)_d(\d)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_dir", required=True, help="Directory with one sub-directory of frames per video")
    parser.add_argument("--h5_dir", required=True, help="Directory holding the KTH shard_*.hdf5 files")
    args = parser.parse_args()

    persons, targets = defaultdict(list), defaultdict(list)
    video_dirs = sorted(os.listdir(args.frames_dir))  # same order as dataset/convert_to_h5.py
    for idx, name in enumerate(video_dirs):
        m = PATTERN.match(name)
        if m is None:
            raise ValueError(f"Unexpected KTH video directory name: {name}")
        persons[int(m.group(1))].append(idx)
        targets[ACTIONS.index(m.group(2))].append(idx)

    os.makedirs(args.h5_dir, exist_ok=True)
    with open(os.path.join(args.h5_dir, "persons.pkl"), "wb") as f:
        pickle.dump(dict(persons), f)
    with open(os.path.join(args.h5_dir, "targets.pkl"), "wb") as f:
        pickle.dump(dict(targets), f)
    print(f"{len(video_dirs)} videos, {len(persons)} persons, {len(targets)} actions -> {args.h5_dir}")


if __name__ == "__main__":
    main()
