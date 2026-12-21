import argparse
import os
import sys
from glob import glob

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    from dataset.h5 import HDF5Maker
except ImportError:  # executed as a plain script from dataset/
    from h5 import HDF5Maker


def get_seq(video_dirs, extension="png", image_size=64):
    for f in video_dirs:
        images = sorted(glob(os.path.join(f, f"*.{extension}")))
        image_seq = []
        for image_name in images:
            img = Image.open(image_name).convert("RGB").resize((image_size, image_size))
            arr = np.array(img.getdata()).reshape(img.size[1], img.size[0], 3)
            image_seq.append(arr)

        yield image_seq


def make_h5(data_root, split, image_size=64, extension="png", out_dir='./h5_ds', vids_per_shard=100000, force_h5=False):

    # H5 maker
    h5_maker = HDF5Maker(out_dir, num_per_shard=vids_per_shard, force=force_h5, video=True)

    data_dir = os.path.join(data_root, split)
    video_dirs = [os.path.join(data_dir, vd) for vd in sorted(os.listdir(data_dir))]

    seq_generator = get_seq(video_dirs, extension=extension, image_size=image_size)

    for seq in tqdm(seq_generator, total=len(video_dirs)):
        try:
            h5_maker.add_data(seq, dtype='uint8')
        except StopIteration:
            break
        except (KeyboardInterrupt, SystemExit):
            print("Ctrl+C!!")
            break
        except:
            e = sys.exc_info()[0]
            print("ERROR:", e)

    h5_maker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, help="Directory to save .hdf5 files")
    parser.add_argument('--data_dir', type=str, help="Directory with videos")
    parser.add_argument('--image_size', type=int, help="Resolution to resize the images to")
    parser.add_argument('--extension', type=str, help="Video frames extension")
    parser.add_argument('--splits', type=str, nargs='+', default=["train", "val", "test"],
                        help="Sub-directories of --data_dir to convert (missing ones are skipped)")
    parser.add_argument('--flat', action='store_true',
                        help="Write shards directly to --out_dir instead of --out_dir/<split> (single split only)")
    args = parser.parse_args()

    for split in args.splits:
        if not os.path.isdir(os.path.join(args.data_dir, split)):
            print(f"[convert_to_h5] skip missing split: {split}")
            continue
        make_h5(
            data_root=args.data_dir,
            split=split,
            extension=args.extension,
            image_size=args.image_size,
            out_dir=args.out_dir if args.flat else os.path.join(args.out_dir, split))
