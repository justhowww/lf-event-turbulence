#!/usr/bin/env python3
"""Generate a CSV index of clip directories for the data loaders.

Each training/validation config points at a CSV via its ``data_file`` field. The
file is a headerless list of absolute clip-directory paths, one per line (read
with ``pandas.read_csv(header=None)``). A *clip* is any directory containing
``view_*`` subdirectories -- the same definition used by
``parse_h5_to_memmap.py``.

Usage:
    # one split
    python data_prep/make_csv.py --clips_dir /path/to/lf_ev_turb_data/train/lf \
        --output /path/to/lf_ev_turb_data/train.csv

    # combine several roots into one index
    python data_prep/make_csv.py \
        --clips_dir /path/to/lf_ev_turb_data/train/lf \
        --clips_dir /path/to/lf_ev_turb_data/train/cv \
        --output /path/to/lf_ev_turb_data/train.csv
"""
import argparse
import os


def find_clips(root):
    """A clip is any directory that contains at least one ``view_*`` subdir."""
    clips = []
    for dirpath, dirnames, _ in os.walk(root):
        if any(d.startswith("view_") for d in dirnames):
            clips.append(os.path.abspath(dirpath))
    return clips


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips_dir", action="append", required=True, metavar="DIR",
                    help="Root to recurse for clip dirs; repeat to combine multiple roots")
    ap.add_argument("--output", required=True, help="Path to the CSV to write")
    args = ap.parse_args()

    clips = []
    for root in args.clips_dir:
        found = find_clips(root)
        print(f"{root}: {len(found)} clip(s)")
        clips.extend(found)
    clips = sorted(set(clips))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write("\n".join(clips) + "\n")
    print(f"Wrote {len(clips)} clip path(s) to {args.output}")


if __name__ == "__main__":
    main()
