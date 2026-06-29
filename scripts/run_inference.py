#!/usr/bin/env python3
"""Unified inference runner. Reads a YAML config and executes inference.py commands."""

import argparse
import glob
import os
import subprocess
import sys

import yaml


def resolve_clips(dataset):
    """Resolve (clip_id, raw_index) pairs from clip_range, clip_pattern, or glob_subdirs.

    Returns list of (clip_id, index) tuples.
    """
    if "dir" in dataset:
        return [(dataset["dir"], None)]
    
    if "glob_subdirs" in dataset:
        base = dataset["glob_subdirs"]
        if not os.path.isdir(base):
            print(f"WARNING: directory {base} does not exist, skipping glob")
            return []
        names = sorted(os.path.basename(d.rstrip("/")) for d in glob.glob(os.path.join(base, "*/")))
        return [(name, None) for name in names]

    clip_range = dataset.get("clip_range")
    pattern = dataset.get("clip_pattern", "clip_{:03d}")
    split = dataset.get("split", "")
    
    if clip_range is None:
        return [(None, None)] 
    
    start, end = clip_range
    results = []

    for i in range(start, end + 1):
        formatted_pattern = pattern.format(i)
        print(f"Resolving pattern: {formatted_pattern}")
        # Always use glob. This resolves wildcards AND verifies existence for exact paths.
        matches = sorted(glob.glob(os.path.join(dataset.get("data_root", ""), split, formatted_pattern)))
        print(f"Found matches: {matches}")
        if not matches:
            # You might want to log a warning here if strict data validation is needed
            # print(f"WARNING: Pattern {formatted_pattern} matched no files.")
            continue

        for match in matches:
            # We use os.path.basename so we get 'clip_001.mp4' instead of 'data/clip_001.mp4'
            results.append((os.path.basename(match), i))

    return results

def build_commands(config, args):
    """Build list of (description, command) tuples from config."""
    defaults = config.get("defaults", {})
    device = args.device if args.device is not None else str(defaults.get("device", 0))
    flip_voxels_vertical = args.flip_voxels_vertical or defaults.get("flip_voxels_vertical", False)
    loader_type = defaults.get("loader_type", "LFMemMap")
    voxel_method = defaults.get("voxel_method", "between_frames")
    fps_variants_table = config.get("fps_variants", {})

    commands = []
    for job in config["jobs"]:
        # Support single dataset (backward compat) or list for cross-product expansion
        dataset_refs = job.get("datasets") or job["dataset"]
        if isinstance(dataset_refs, str):
            dataset_refs = [dataset_refs]
        # Legacy fps_variant loop (provides dir_suffix + num_accumulated_frames)
        fps_variant_keys = job.get("fps_variants") or (
            job["fps_variant"] if "fps_variant" in job else [None]
        )
        # New slowing_factor loop (independent dimension, defaults to [1])
        slowing_factors = job.get("slowing_factors") or (
            [job["slowing_factor"]] if "slowing_factor" in job else [1]
        )
        if isinstance(slowing_factors, int):
            slowing_factors = [slowing_factors]

        for dataset_ref in dataset_refs:
            for fps_variant_key in fps_variant_keys:
                for slowing_factor in slowing_factors:
                    dataset = config["datasets"][dataset_ref]

                    base_fps = (
                        job.get("base_fps")
                        or dataset.get("base_fps")
                        or defaults.get("base_fps")
                    )
                    effective_fps = (base_fps / slowing_factor) if base_fps is not None else None

                    # Resolve fps_variant: provides dir_suffix and num_accumulated_frames
                    if fps_variant_key and fps_variant_key in fps_variants_table:
                        variant = fps_variants_table[fps_variant_key]
                        dir_suffix = variant.get("dir_suffix", "")
                        num_accumulated_frames = variant["num_accumulated_frames"]
                    else:
                        dir_suffix = ""
                        num_accumulated_frames = (
                            job.get("num_accumulated_frames")
                            or dataset.get("num_accumulated_frames", 1)
                        )

                    fmt = dict(dataset=dataset_ref, fps_variant=fps_variant_key or "",
                               slowing_factor=slowing_factor, effective_fps=effective_fps,
                               num_accumulated_frames=num_accumulated_frames)
                    job_name = job["name"].format(**fmt)

                    if args.jobs and job_name not in args.jobs:
                        continue

                    checkpoint = job["checkpoint_path"]

                    # Build effective dataset: dir_base + dir_suffix, or plain dir
                    if "dir_base" in dataset:
                        effective_dataset = {**dataset, "dir": dataset["dir_base"] + dir_suffix}
                    else:
                        effective_dataset = dataset

                    data_root = effective_dataset.get("data_root") or effective_dataset.get("glob_subdirs", "")
                    split = effective_dataset.get("split", "")
                    output_root = args.output_root or job.get("output_root") or defaults.get("output_root", "/tmp/output")
                    output_subdir = job.get("output_subdir", job_name)
                    output_subdir = output_subdir.format(**fmt) if isinstance(output_subdir, str) else output_subdir

                    job_flip = flip_voxels_vertical or job.get("flip_voxels_vertical", False)

                    # Merge dataset-level and job-level flags/extra_args (job wins on conflict)
                    ds_flags = effective_dataset.get("flags", [])
                    job_flags = job.get("flags", [])
                    flags = list(dict.fromkeys(ds_flags + job_flags))  # deduplicate, preserve order

                    ds_extra = effective_dataset.get("extra_args", {})
                    job_extra = job.get("extra_args", {})
                    extra_args = {**ds_extra, **job_extra}

                    # Dataset-level turb image resolution
                    turb_image_root = effective_dataset.get("turb_image_root")
                    turb_clip_pattern = effective_dataset.get("turb_clip_pattern", effective_dataset.get("clip_pattern", "clip_{:03d}"))
                    cv_view_name = effective_dataset.get("cv_view_name")

                    is_dir_dataset = "dir" in effective_dataset
                    clips = resolve_clips(effective_dataset)
                    for clip_id, index in clips:
                        if is_dir_dataset:
                            # clip_id is the literal directory path; use it directly
                            events_path = clip_id
                            out_clip = os.path.basename(clip_id.rstrip("/"))
                            output_folder = os.path.join(output_root, output_subdir, out_clip)
                        else:
                            # Build events_file_path
                            parts = [data_root]
                            if split:
                                parts.append(split)
                            if clip_id is not None:
                                parts.append(clip_id)
                            events_path = os.path.join(*parts)

                            # Build output_folder
                            out_parts = [output_root, output_subdir]
                            if clip_id is not None:
                                out_parts.append(clip_id)
                            output_folder = os.path.join(*out_parts)

                        cmd = [
                            sys.executable, "inference.py",
                            "--checkpoint_path", checkpoint,
                            "--device", device,
                            "--events_file_path", events_path,
                            "--loader_type", loader_type,
                            "--output_folder", output_folder,
                            "--voxel_method", voxel_method,
                            "--num_accumulated_frames", str(num_accumulated_frames),
                            "--slowing_factor", str(slowing_factor),
                        ]

                        for flag in flags:
                            cmd.append(f"--{flag}")

                        if job_flip:
                            cmd.append("--flip_voxels_vertical")

                        if cv_view_name:
                            cmd.extend(["--cv_view_name", cv_view_name])

                        # Auto-add turb_image_folder from dataset turb_image_root
                        if turb_image_root:
                            if index is not None:
                                turb_clip_id = turb_clip_pattern.format(index)
                            elif is_dir_dataset:
                                turb_clip_id = os.path.basename(clip_id.rstrip("/"))
                            elif clip_id is not None:
                                turb_clip_id = clip_id
                            else:
                                turb_clip_id = None
                            if turb_clip_id:
                                cmd.extend(["--turb_image_folder", os.path.join(turb_image_root, turb_clip_id)])

                        for key, val in extra_args.items():
                            cmd.append(f"--{key}")
                            if val is not True:
                                cmd.append(str(val))

                        desc = f"[{job_name}] {clip_id or 'single'}"
                        commands.append((desc, cmd))

    return commands


def main():
    parser = argparse.ArgumentParser(description="Unified inference runner")
    parser.add_argument("config", type=str, help="Path to YAML inference config")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--device", type=str, default=None, help="Override CUDA device")
    parser.add_argument("--output-root", type=str, default=None, help="Override output root directory")
    parser.add_argument("--jobs", nargs="*", default=None, help="Run only these job names")
    parser.add_argument("--flip-voxels-vertical", action="store_true", help="Flip voxels vertically before feeding into model")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    commands = build_commands(config, args)

    if not commands:
        print("No commands to run. Check --jobs filter or config.")
        return

    print(f"Total commands: {len(commands)}")
    print("=" * 72)

    for i, (desc, cmd) in enumerate(commands, 1):
        print(f"\n[{i}/{len(commands)}] {desc}")
        cmd_str = " \\\n    ".join(cmd)
        print(f"  {cmd_str}")

        if not args.dry_run:
            print("-" * 72)
            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"ERROR: command failed with return code {result.returncode}")
                sys.exit(result.returncode)

    print("\n" + "=" * 72)
    print(f"{'DRY RUN complete' if args.dry_run else 'All commands complete'}. {len(commands)} total.")


if __name__ == "__main__":
    main()
