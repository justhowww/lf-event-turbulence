#!/usr/bin/env python3
"""Convert raw v2e event recordings into the memory-mapped .npy layout the data
loaders read.

The released dataset ships the compact sources (per-view ``events.h5`` from
[v2e](https://github.com/SensorsINI/v2e), plus ground truth as ``gt.h5`` or a
clip-level ``images.npy``). Run this once after download to expand them into the
per-view event memmaps the model consumes.

A *clip* is any directory containing ``view_*`` subdirectories. For each clip:

  clip/
    images.npy            (clip-level GT frames, shared across views)
    images_ts.npy         (clip-level GT timestamps, microseconds)
    dataset_config.json
    view_xx/
      events_ts.npy       <- from events.h5
      events_xy.npy       <- from events.h5
      events_p.npy        <- from events.h5
      image_event_indices.npy

Ground truth is resolved in order: an existing ``images.npy`` is kept as-is;
otherwise it is built from ``gt.h5`` (looked up in the clip, ``view_cv`` or
``view_00``); otherwise from the PNG frames in ``--gt-view``.

Usage:
    python data_prep/parse_h5_to_memmap.py --data_root /path/to/lf_ev_turb_data
"""
import argparse
import glob
import json
import os

import numpy as np
import h5py


def read_h5_events(path):
    """Read a v2e events.h5 (Nx4 matrix in [timestamp, x, y, polarity] order)."""
    with h5py.File(path, "r") as f:
        events = f["events"][()]
    return events[:, 0], events[:, 1], events[:, 2], events[:, 3]


def find_clips(data_root):
    """A clip is any directory that contains at least one ``view_*`` subdir."""
    clips = []
    for dirpath, dirnames, _ in os.walk(data_root):
        if any(d.startswith("view_") for d in dirnames):
            clips.append(dirpath)
    return sorted(clips)


def _read_gt_frames(clip_dir, gt_view):
    """Return GT frames as an (N, H, W) uint8 array, or None if no GT is found.

    Source priority: gt.h5 (clip / view_cv / view_00) -> PNG frames in gt_view.
    """
    for cand in ("gt.h5", os.path.join("view_cv", "gt.h5"), os.path.join("view_00", "gt.h5")):
        gt_h5 = os.path.join(clip_dir, cand)
        if os.path.exists(gt_h5):
            with h5py.File(gt_h5, "r") as f:
                num_imgs = int(f.attrs["num_imgs"])
                group = f["images"]
                return np.stack([group[f"image{i:09d}"][()] for i in range(num_imgs)])

    png_dir = os.path.join(clip_dir, gt_view)
    pngs = sorted(glob.glob(os.path.join(png_dir, "*.png")))
    if not pngs:
        return None
    import imageio.v2 as imageio
    frames = np.stack([imageio.imread(p) for p in pngs])
    if frames.ndim == 4 and frames.shape[-1] >= 3:  # RGB(A) -> luma
        frames = frames[..., :3].mean(axis=-1).astype(np.uint8)
    return frames


def prepare_gt(clip_dir, fps, gt_view, overwrite):
    """Ensure clip-level images.npy / images_ts.npy exist. Returns images_ts or None."""
    images_path = os.path.join(clip_dir, "images.npy")
    images_ts_path = os.path.join(clip_dir, "images_ts.npy")

    if not overwrite and os.path.exists(images_path) and os.path.exists(images_ts_path):
        return np.load(images_ts_path)  # already prepared (e.g. v5 ships images.npy)

    frames = _read_gt_frames(clip_dir, gt_view)
    if frames is None:
        return None

    images = np.expand_dims(frames, axis=-1)                                  # (N, H, W, 1)
    images_ts = (np.arange(len(frames)) / fps).astype(np.float64) * 1e6       # microseconds
    images_ts = np.expand_dims(images_ts, axis=1)                             # (N, 1)
    np.save(images_path, images, allow_pickle=False)
    np.save(images_ts_path, images_ts, allow_pickle=False)
    return images_ts


def compute_image_event_indices(events_ts, images_ts_flat):
    """For each image timestamp, the index of the nearest event in events_ts."""
    indices = np.searchsorted(events_ts, images_ts_flat, side="left")
    out = []
    for i, idx in enumerate(indices):
        if idx == 0:
            closest = 0
        elif idx == len(events_ts):
            closest = len(events_ts) - 1
        else:
            closest = idx - 1 if abs(images_ts_flat[i] - events_ts[idx - 1]) < \
                abs(images_ts_flat[i] - events_ts[idx]) else idx
        out.append(closest)
    return np.array(out).reshape(-1, 1)


def parse_view(view_dir, images_ts_flat, sensor_size, crop_size, overwrite):
    """Expand view_dir/events.h5 into events_{ts,xy,p}.npy + image_event_indices.npy."""
    h5_path = os.path.join(view_dir, "events.h5")
    if not os.path.exists(h5_path):
        print(f"    [{os.path.basename(view_dir)}] no events.h5, skipping")
        return

    events_ts_path = os.path.join(view_dir, "events_ts.npy")
    events_xy_path = os.path.join(view_dir, "events_xy.npy")
    events_p_path = os.path.join(view_dir, "events_p.npy")
    indices_path = os.path.join(view_dir, "image_event_indices.npy")

    events_exist = all(os.path.exists(p) for p in (events_ts_path, events_xy_path, events_p_path))
    if not overwrite and events_exist:
        events_ts = np.load(events_ts_path)
    else:
        ts, x, y, p = read_h5_events(h5_path)
        events_ts = ts.astype(np.float64)
        # center-crop events from sensor_size to crop_size
        x_off = sensor_size[1] // 2 - crop_size[1] // 2
        y_off = sensor_size[0] // 2 - crop_size[0] // 2
        mask = ((x >= x_off) & (x < x_off + crop_size[1]) &
                (y >= y_off) & (y < y_off + crop_size[0]))
        events_ts = events_ts[mask]
        events_xy = np.stack([x[mask] - x_off, y[mask] - y_off], axis=-1)
        np.save(events_ts_path, events_ts, allow_pickle=False)
        np.save(events_xy_path, events_xy, allow_pickle=False)
        np.save(events_p_path, p[mask], allow_pickle=False)
        print(f"    [{os.path.basename(view_dir)}] {len(events_ts)} events")

    if overwrite or not os.path.exists(indices_path):
        idx = compute_image_event_indices(events_ts, images_ts_flat)
        np.save(indices_path, idx, allow_pickle=False)


def _sensor_from_config(d):
    """Read sensor_resolution from a dir's dataset_config.json, or None."""
    cfg = os.path.join(d, "dataset_config.json")
    if os.path.exists(cfg):
        with open(cfg) as f:
            res = tuple(json.load(f).get("sensor_resolution", ()))
        if res:
            return res
    return None


def resolve_sizes(view_dir, clip_dir, sensor_arg, crop_arg):
    """Sensor/crop size for a single view (no crop by default).

    Priority: --sensor-size CLI > view-level dataset_config.json >
    clip-level dataset_config.json. The per-view fallback lets a clip mix
    resolutions across views (e.g. test_video's 256x256 light-field views
    alongside a 768x768 ``view_cv``)."""
    sensor = tuple(sensor_arg) if sensor_arg else None
    if sensor is None:
        sensor = _sensor_from_config(view_dir) or _sensor_from_config(clip_dir)
    if not sensor:
        raise ValueError(
            f"Cannot determine sensor size for {view_dir}; pass --sensor-size H W")
    crop = tuple(crop_arg) if crop_arg else sensor   # default: no crop
    return sensor, crop


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True,
                    help="Directory to recurse for clips (dirs containing view_* subdirs)")
    ap.add_argument("--fps", type=float, default=120.0,
                    help="GT frame rate, used for image timestamps (default: 120)")
    ap.add_argument("--sensor-size", type=int, nargs=2, metavar=("H", "W"), default=None,
                    help="Event sensor resolution; default read from dataset_config.json")
    ap.add_argument("--crop-size", type=int, nargs=2, metavar=("H", "W"), default=None,
                    help="Center-crop events to this size; default = sensor size (no crop)")
    ap.add_argument("--gt-view", default="view_04",
                    help="View whose PNG frames are GT when no gt.h5/images.npy (default: view_04)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Regenerate .npy files even if they already exist")
    args = ap.parse_args()

    clips = find_clips(args.data_root)
    print(f"Found {len(clips)} clip(s) under {args.data_root}")
    for n, clip_dir in enumerate(clips, 1):
        print(f"[{n}/{len(clips)}] {clip_dir}")
        images_ts = prepare_gt(clip_dir, args.fps, args.gt_view, args.overwrite)
        if images_ts is None:
            print("  no ground truth found (images.npy / gt.h5 / PNGs), skipping")
            continue
        images_ts_flat = np.asarray(images_ts).flatten()
        for view_dir in sorted(glob.glob(os.path.join(clip_dir, "view_*"))):
            sensor, crop = resolve_sizes(view_dir, clip_dir, args.sensor_size, args.crop_size)
            parse_view(view_dir, images_ts_flat, sensor, crop, args.overwrite)


if __name__ == "__main__":
    main()
