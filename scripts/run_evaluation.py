#!/usr/bin/env python3
"""Evaluation script. Reads a YAML config and computes
MSE, SSIM, and LPIPS matching the logic of the complex framework (Script 2).
Uses pyiqa for LPIPS to ensure exact parity."""

import argparse
import glob
import os
import sys

import numpy as np
import torch
import yaml
import pyiqa  # LPIPS metric (downloads weights from the network on first run)
from PIL import Image
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import mean_squared_error as compare_mse
from skimage import color
try:
    from pytorch_msssim import ms_ssim as _ms_ssim
    _HAS_MSSSIM = True
except ImportError:
    _HAS_MSSSIM = False
# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_inference import resolve_clips

def load_gt_images(data_root, split, clip_id, view="view_04"):
    """Load ground truth images from memmap or dir of frames. Returns (N, H, W) uint8 array."""
    parts = [data_root]
    if split:
        parts.append(split)
    if clip_id is not None:
        parts.append(clip_id)
    clip_level_image_path = os.path.join(*parts, "images.npy")
    if view:
        parts.append(view)
    images_path = os.path.join(*parts, "images.npy")
    
    if not os.path.exists(images_path):
        return None
    images = np.load(images_path, mmap_mode="r")
    # check if images are uint8 or float32
    # Shape is (N, H, W, 1) — squeeze last dim
    if images.ndim == 4 and images.shape[-1] == 1:
        return images[:, :, :, 0]
    # RGB to grayscale if needed (some datasets store GT as RGB even if it's grayscale)
    if images.shape[-1] == 3:
        gray_float_batch =  color.rgb2gray(images)
        return (gray_float_batch * 255).astype(np.uint8)
    return images


def find_output_frames(output_root, output_subdir, clip_id, pred_view="output"):
    """Find inference output frames. Returns sorted list of (frame_index, filepath).

    Supports two naming conventions:
      - frame_XXXXXXXXXX.png  (this repo's inference output): index from filename
      - any other *.png       (external methods): sequential index from 0
    """
    parts = [output_root, output_subdir]
    if clip_id is not None:
        parts.append(clip_id)
    output_dir = os.path.join(*parts, pred_view)
    if not os.path.isdir(output_dir):
        return []

    # Try frame_*.png first (this repo's convention)
    frame_paths = sorted(glob.glob(os.path.join(output_dir, "frame_*.png")))
    if frame_paths:
        results = []
        for p in frame_paths:
            basename = os.path.splitext(os.path.basename(p))[0]  # frame_0000000042
            idx = int(basename.split("_")[1])
            results.append((idx, p))
        return results

    # Fallback: all PNGs sorted alphabetically, indices 0, 1, 2, ...
    all_pngs = sorted(glob.glob(os.path.join(output_dir, "*.png")))
    return list(enumerate(all_pngs))


def compute_mse(gt, pred):
    """MSE between two float32 images [0.0, 1.0]."""
    return compare_mse(gt, pred)


def compute_psnr_from_mse(mse_val):
    """Derive PSNR from MSE assuming data range 1.0."""
    if mse_val == 0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse_val)


def compute_ssim(gt, pred):
    """SSIM between two float32 images [0.0, 1.0] using Script 2 parameters."""
    # Script 2 uses: gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0
    return compare_ssim(
        gt, 
        pred, 
        data_range=1.0, 
        gaussian_weights=True, 
        sigma=1.5, 
        use_sample_covariance=False
    )


def compute_ms_ssim(gt, pred, device):
    """MS-SSIM between two float32 images [0.0, 1.0].
    Returns None if image is too small for the default 5-scale pyramid (min ~161 px)
    or if pytorch_msssim is not installed."""
    if not _HAS_MSSSIM:
        return None
    h, w = gt.shape
    # Default 5 levels need >= (11-1)*2^4 + 1 = 161 px on each side
    if min(h, w) < 161:
        return None
    with torch.no_grad():
        gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device)
        pred_t = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0).to(device)
        return float(_ms_ssim(pred_t, gt_t, data_range=1.0, size_average=True).item())


def gray_to_pyiqa_tensor(img, device):
    """Convert HxW float32 image [0.0, 1.0] to 1x3xHxW float tensor."""
    t = torch.from_numpy(img)
    t = t.unsqueeze(0).unsqueeze(0).expand(-1, 3, -1, -1)  # 1x3xHxW
    return t.to(device)


def center_pad_to(img, target_h, target_w):
    """Zero-pad img (HxW float32) to target_h x target_w, centered."""
    h, w = img.shape
    pad_top = (target_h - h) // 2
    pad_bottom = target_h - h - pad_top
    pad_left = (target_w - w) // 2
    pad_right = target_w - w - pad_left
    return np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant", constant_values=0.0)


def _compute_match_lut(src, ref):
    """Per-tile uint8 LUT mapping src histogram to ref histogram via CDF inversion."""
    src_hist, _ = np.histogram(src.ravel(), 256, [0, 256])
    ref_hist, _ = np.histogram(ref.ravel(), 256, [0, 256])
    src_cdf = np.cumsum(src_hist).astype(np.float64)
    ref_cdf = np.cumsum(ref_hist).astype(np.float64)
    if src_cdf[-1] == 0 or ref_cdf[-1] == 0:
        return np.arange(256, dtype=np.uint8)
    src_cdf /= src_cdf[-1]
    ref_cdf /= ref_cdf[-1]
    lut = np.interp(src_cdf, ref_cdf, np.arange(256))
    return np.clip(lut, 0, 255).astype(np.uint8)


def local_histogram_match(source, reference, tile_size=64):
    """Match source (uint8 HxW) to reference (uint8 HxW) using a tile grid of
    per-tile CDF LUTs, blended bilinearly between tile centers (CLAHE-style)."""
    assert source.shape == reference.shape, f"shape mismatch {source.shape} vs {reference.shape}"
    h, w = source.shape
    n_y = max(1, int(round(h / tile_size)))
    n_x = max(1, int(round(w / tile_size)))
    y_edges = np.linspace(0, h, n_y + 1, dtype=int)
    x_edges = np.linspace(0, w, n_x + 1, dtype=int)

    luts = np.zeros((n_y, n_x, 256), dtype=np.uint8)
    for ty in range(n_y):
        for tx in range(n_x):
            y0, y1 = y_edges[ty], y_edges[ty + 1]
            x0, x1 = x_edges[tx], x_edges[tx + 1]
            luts[ty, tx] = _compute_match_lut(source[y0:y1, x0:x1], reference[y0:y1, x0:x1])

    cy = (y_edges[:-1] + y_edges[1:]) / 2.0
    cx = (x_edges[:-1] + x_edges[1:]) / 2.0
    ty_idx = np.interp(np.arange(h), cy, np.arange(n_y))
    tx_idx = np.interp(np.arange(w), cx, np.arange(n_x))
    ty0 = np.clip(np.floor(ty_idx).astype(int), 0, n_y - 1)
    tx0 = np.clip(np.floor(tx_idx).astype(int), 0, n_x - 1)
    ty1 = np.clip(ty0 + 1, 0, n_y - 1)
    tx1 = np.clip(tx0 + 1, 0, n_x - 1)
    wy = (ty_idx - ty0)[:, None]
    wx = (tx_idx - tx0)[None, :]

    Ty0 = ty0[:, None]; Ty1 = ty1[:, None]
    Tx0 = tx0[None, :]; Tx1 = tx1[None, :]
    v00 = luts[Ty0, Tx0, source]
    v01 = luts[Ty0, Tx1, source]
    v10 = luts[Ty1, Tx0, source]
    v11 = luts[Ty1, Tx1, source]
    out = (1 - wy) * (1 - wx) * v00 + (1 - wy) * wx * v01 + wy * (1 - wx) * v10 + wy * wx * v11
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_ewarp(prev_pred_float, cur_pred_float, prev_gt_uint8, cur_gt_uint8, occlusion_thresh=1.0):
    """Temporal warping error. Uses Farneback flow on GT (prev -> cur) to warp
    cur_pred back to the prev_pred frame and computes a masked squared l2.
    Occlusion mask = forward/backward flow consistency on the GT flow."""
    import cv2
    h, w = prev_gt_uint8.shape
    flow_fwd = cv2.calcOpticalFlowFarneback(prev_gt_uint8, cur_gt_uint8, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow_bwd = cv2.calcOpticalFlowFarneback(cur_gt_uint8, prev_gt_uint8, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + flow_fwd[..., 0]
    map_y = yy + flow_fwd[..., 1]
    warped = cv2.remap(cur_pred_float, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    bwd_x = cv2.remap(flow_bwd[..., 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bwd_y = cv2.remap(flow_bwd[..., 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = (flow_fwd[..., 0] + bwd_x) ** 2 + (flow_fwd[..., 1] + bwd_y) ** 2
    mask = (fb_err < occlusion_thresh ** 2).astype(np.float32)
    # also drop pixels mapped outside the image
    valid = ((map_x >= 0) & (map_x < w) & (map_y >= 0) & (map_y < h)).astype(np.float32)
    mask = mask * valid

    if mask.sum() == 0:
        return None
    sq_err = (prev_pred_float - warped) ** 2
    return float((sq_err * mask).sum() / mask.sum())


def save_visualization(gt_float, pred_float, pred_orig_uint8, frame_idx, viz_dir, border_crop=None):
    """Save GT | pred | error | original-pred-with-crop-rect side by side."""
    import cv2

    def to_bgr3(img_float):
        return cv2.cvtColor((img_float * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    panel_h = gt_float.shape[0]
    err_color = cv2.applyColorMap((np.abs(gt_float - pred_float) * 255).astype(np.uint8), cv2.COLORMAP_JET)

    # 4th panel: original pred resized to panel_h, crop rectangle drawn in green
    orig_h, orig_w = pred_orig_uint8.shape
    scale = panel_h / orig_h
    orig_resized = cv2.resize(
        cv2.cvtColor(pred_orig_uint8, cv2.COLOR_GRAY2BGR),
        (int(orig_w * scale), panel_h),
        interpolation=cv2.INTER_AREA,
    )
    if border_crop is not None:
        top, bottom, left, right = border_crop
        pt1 = (int(left * scale), int(top * scale))
        pt2 = (int(right * scale), int(bottom * scale))
        cv2.rectangle(orig_resized, pt1, pt2, color=(0, 255, 0), thickness=2)

    row = np.concatenate([to_bgr3(gt_float), to_bgr3(pred_float), err_color, orig_resized], axis=1)
    os.makedirs(viz_dir, exist_ok=True)
    cv2.imwrite(os.path.join(viz_dir, f"frame_{frame_idx:010d}.png"), row)


def evaluate_clip(gt_images, output_frames, skip_initial, lpips_vgg, lpips_alex, device, downsample_factor=1, zero_pad=False, viz_dir=None, border_crop=None, hist_match_tile=None, do_itf=False, do_ewarp=False, ewarp_occlusion_thresh=1.0, gt_index_offset=0, eval_resolution=None):
    """Evaluate a single clip. Returns dict with per-frame and aggregate metrics."""
    mses, psnrs, ssims, ms_ssims, lpipss_vgg, lpipss_alex = [], [], [], [], [], []
    itfs, ewarps = [], []
    prev_pred_float = None
    prev_gt_uint8_for_flow = None
    prev_frame_idx = None

    valid_frames = [(idx, p) for idx, p in output_frames if idx >= skip_initial]
    for frame_idx, frame_path in valid_frames:
        gt_idx = frame_idx + gt_index_offset
        if gt_idx < 0 or gt_idx >= len(gt_images):
            print(f"  WARNING: frame_idx {frame_idx} (gt_idx {gt_idx}) out of range [0, {len(gt_images)}), skipping")
            continue

        # 1. Load images
        gt_uint8 = gt_images[gt_idx]
        pred_uint8 = np.array(Image.open(frame_path).convert("L"))
        pred_orig_uint8 = pred_uint8  # keep original for visualization
        gt_file_shape = gt_uint8.shape
        pred_file_shape = pred_uint8.shape
        is_first_frame = (frame_idx == skip_initial)
        if is_first_frame:
            print(f"  [file_res] pred={pred_file_shape} | gt={gt_file_shape}")

        # Crop border from pred (in original pred coords) BEFORE any resize,
        # so padded-event borders are removed before upsampling.
        if border_crop is not None:
            import cv2
            top, bottom, left, right = border_crop
            pred_in_shape, gt_in_shape = pred_uint8.shape, gt_uint8.shape
            pred_uint8 = pred_uint8[top:bottom, left:right]
            pred_h, pred_w = pred_uint8.shape
            gt_uint8 = cv2.resize(gt_uint8, (pred_w, pred_h), interpolation=cv2.INTER_CUBIC)
            if is_first_frame:
                print(f"  [border_crop] crop={border_crop} | "
                      f"pred {pred_in_shape}->{pred_uint8.shape} | "
                      f"gt {gt_in_shape}->{gt_uint8.shape} (INTER_CUBIC)")

        # Resize both pred and GT to a common target resolution (synthetic case
        # where there is no real-camera border to crop, just a resolution mismatch).
        if eval_resolution is not None:
            import cv2
            if isinstance(eval_resolution, int):
                tgt_h = tgt_w = eval_resolution
            else:
                tgt_h, tgt_w = eval_resolution
            pred_in_shape, gt_in_shape = pred_uint8.shape, gt_uint8.shape
            if pred_uint8.shape != (tgt_h, tgt_w):
                pred_uint8 = cv2.resize(pred_uint8, (tgt_w, tgt_h), interpolation=cv2.INTER_CUBIC)
            if gt_uint8.shape != (tgt_h, tgt_w):
                gt_uint8 = cv2.resize(gt_uint8, (tgt_w, tgt_h), interpolation=cv2.INTER_CUBIC)
            if is_first_frame:
                print(f"  [eval_resolution] target=({tgt_h},{tgt_w}) | "
                      f"pred {pred_in_shape}->{pred_uint8.shape} | "
                      f"gt {gt_in_shape}->{gt_uint8.shape} (INTER_CUBIC)")

        # Local histogram matching (pred -> gt) when shapes already match
        if hist_match_tile is not None and gt_uint8.shape == pred_uint8.shape:
            pred_uint8 = local_histogram_match(pred_uint8, gt_uint8, tile_size=hist_match_tile)

        # Shape mismatch handling
        if gt_uint8.shape != pred_uint8.shape:
            if not zero_pad:
                print(f"  WARNING: shape mismatch at frame {frame_idx}: GT {gt_uint8.shape} vs pred {pred_uint8.shape}, skipping")
                continue
            target_h = max(gt_uint8.shape[0], pred_uint8.shape[0])
            target_w = max(gt_uint8.shape[1], pred_uint8.shape[1])
            gt_float = center_pad_to(gt_uint8.astype(np.float32) / 255.0, target_h, target_w)
            pred_float = center_pad_to(pred_uint8.astype(np.float32) / 255.0, target_h, target_w)
            if frame_idx == 0:
                print(f"  Zero-padded: GT {gt_uint8.shape} + pred {pred_uint8.shape} -> ({target_h}, {target_w})")
        else:
            gt_float = gt_uint8.astype(np.float32) / 255.0
            pred_float = pred_uint8.astype(np.float32) / 255.0

        gt_float = np.clip(gt_float, 0.0, 1.0)
        pred_float = np.clip(pred_float, 0.0, 1.0)

        if is_first_frame:
            print(f"  [pre_downsample] eval shape: gt={gt_float.shape} pred={pred_float.shape}")

        if downsample_factor > 1:
            # bicubic downsample both pred and gt using same method
            import cv2
            ds_in_shape = gt_float.shape
            new_size = (gt_float.shape[1] // downsample_factor, gt_float.shape[0] // downsample_factor)
            gt_float = cv2.resize(gt_float, new_size, interpolation=cv2.INTER_CUBIC)
            pred_float = cv2.resize(pred_float, new_size, interpolation=cv2.INTER_CUBIC)
            if is_first_frame:
                print(f"  [downsample] factor={downsample_factor} | {ds_in_shape} -> {gt_float.shape} (INTER_CUBIC)")
            
        
        # 3. COMPUTE METRICS
        # MSE
        mse_val = compute_mse(gt_float, pred_float)
        mses.append(mse_val)
        
        # PSNR (Derived for convenience)
        psnrs.append(compute_psnr_from_mse(mse_val))

        # SSIM (Using specific Gaussian weights)
        ssims.append(compute_ssim(gt_float, pred_float))

        # MS-SSIM (skipped silently for too-small images / missing dep)
        ms_val = compute_ms_ssim(gt_float, pred_float, device)
        if ms_val is not None:
            ms_ssims.append(ms_val)

        # LPIPS (Using pyiqa)
        with torch.no_grad():
            gt_t = gray_to_pyiqa_tensor(gt_float, device)
            pred_t = gray_to_pyiqa_tensor(pred_float, device)
            lpipss_vgg.append(lpips_vgg(pred_t, gt_t).item())
            lpipss_alex.append(lpips_alex(pred_t, gt_t).item())

        # Temporal metrics: ITF (PSNR between consecutive pred frames), E_warp (flow-warped L1)
        if (do_itf or do_ewarp) and prev_pred_float is not None and prev_frame_idx == frame_idx - 1 \
                and prev_pred_float.shape == pred_float.shape:
            if do_itf:
                itf_mse = compute_mse(prev_pred_float, pred_float)
                itfs.append(compute_psnr_from_mse(itf_mse))
            if do_ewarp:
                cur_gt_uint8_for_flow = (np.clip(gt_float, 0.0, 1.0) * 255).astype(np.uint8)
                if prev_gt_uint8_for_flow is not None and prev_gt_uint8_for_flow.shape == cur_gt_uint8_for_flow.shape:
                    e = compute_ewarp(prev_pred_float, pred_float, prev_gt_uint8_for_flow, cur_gt_uint8_for_flow, occlusion_thresh=ewarp_occlusion_thresh)
                    if e is not None:
                        ewarps.append(e)

        prev_pred_float = pred_float
        prev_frame_idx = frame_idx
        if do_ewarp:
            prev_gt_uint8_for_flow = (np.clip(gt_float, 0.0, 1.0) * 255).astype(np.uint8)

        if viz_dir is not None:
            save_visualization(gt_float, pred_float, pred_orig_uint8, frame_idx, viz_dir, border_crop=border_crop)

    if not mses:
        return None

    return {
        "mse": np.mean(mses),
        "psnr": np.mean(psnrs),
        "ssim": np.mean(ssims),
        "ms_ssim": float(np.mean(ms_ssims)) if ms_ssims else None,
        "lpips_vgg": np.mean(lpipss_vgg),
        "lpips_alex": np.mean(lpipss_alex),
        "n_frames": len(mses),
        "itf": float(np.mean(itfs)) if itfs else None,
        "ewarp": float(np.mean(ewarps)) if ewarps else None,
        "n_pairs": len(itfs) if itfs else len(ewarps),
    }


def save_metrics(path, job_results, job_averages):
    """Write per-clip and per-job-average metrics to JSON or CSV (inferred from extension)."""
    import json, csv
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1].lower()

    def _clean(r):
        return {k: (None if v is None else (float(v) if isinstance(v, (np.floating, float)) else v))
                for k, v in r.items()}

    if ext == ".csv":
        fieldnames = ["job", "clip_id", "n_frames", "n_pairs", "mse", "psnr", "ssim", "ms_ssim",
                      "lpips_vgg", "lpips_alex", "itf", "ewarp"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for job_name, results in job_results.items():
                for r in results:
                    row = {"job": job_name, "clip_id": r.get("clip_id", "")}
                    for k in fieldnames[2:]:
                        row[k] = r.get(k)
                    w.writerow(row)
                avg = job_averages.get(job_name, {})
                row = {"job": job_name, "clip_id": "__AVERAGE__"}
                for k in fieldnames[2:]:
                    row[k] = avg.get(k)
                w.writerow(row)
    else:
        payload = {
            "jobs": {
                name: {
                    "clips": [_clean(r) for r in results],
                    "average": job_averages.get(name, {}),
                }
                for name, results in job_results.items()
            }
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Evaluation: MSE/SSIM/LPIPS for inference outputs")
    parser.add_argument("config", type=str, help="Path to YAML inference config")
    parser.add_argument("--device", type=str, default="0", help="CUDA device (default: 0)")
    parser.add_argument("--output-root", type=str, default=None, help="Override output root directory")
    parser.add_argument("--jobs", nargs="*", default=None, help="Evaluate only these job names")
    parser.add_argument("--skip-initial", type=int, default=0, help="Skip first N frames (model warmup)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be evaluated without computing")
    parser.add_argument("--zero-pad", action="store_true", help="Zero-pad smaller image to larger size on shape mismatch instead of skipping")
    parser.add_argument("--visualize", action="store_true", help="Save side-by-side GT | pred | error map for each frame")
    parser.add_argument("--debug-gt", action="store_true", help="Dump raw GT frames and stats before any processing")
    parser.add_argument("--hist-match", action="store_true", help="Apply tile-based local histogram matching (pred -> gt) before metrics")
    parser.add_argument("--hist-match-tile", type=int, default=64, help="Tile size (px) for local histogram matching (default: 64)")
    parser.add_argument("--itf", action="store_true", help="Also compute Inter-Frame Transform Fidelity (PSNR between consecutive pred frames)")
    parser.add_argument("--ewarp", action="store_true", help="Also compute Temporal Warping Error (E_warp) using Farneback flow on GT")
    parser.add_argument("--ewarp-occ-thresh", type=float, default=1.0, help="Occlusion threshold (px) for E_warp fwd/bwd consistency (default: 1.0)")
    parser.add_argument("--bottom-align", action="store_true", help="Temporally align pred to the END of GT (last pred frame -> last GT frame) instead of frame 0")
    parser.add_argument("--save-metrics", type=str, default=None, help="Path to write per-clip and per-job metrics. Format inferred from extension: .json or .csv")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    defaults = config.get("defaults", {})
    device_str = args.device
    device = torch.device(f"cuda:{device_str}" if torch.cuda.is_available() else "cpu")

    # Build evaluation jobs from config
    eval_jobs = []
    for job in config["jobs"]:
        job_name = job["name"]
        if args.jobs and job_name not in args.jobs:
            continue

        dataset_ref = job["dataset"]
        dataset = config["datasets"][dataset_ref]
        data_root = dataset.get("data_root", "")
        split = dataset.get("split", "")
        gt_view = dataset.get("gt_view")
        output_root = args.output_root or job.get("output_root") or defaults.get("output_root", "/tmp/output")
        output_subdir = job.get("output_subdir", job_name)
        pred_view = job.get("pred_view", "output")
        downsample_factor = job.get("downsample_factor", 1)
        zero_pad = args.zero_pad or job.get("zero_pad", defaults.get("zero_pad", False))
        visualize = args.visualize or job.get("visualize", defaults.get("visualize", False))
        border_crop = job.get("border_crop", defaults.get("border_crop", None))  # [top, bottom, left, right]
        eval_resolution = job.get("eval_resolution", defaults.get("eval_resolution", None))  # int or [h, w]
        job_hist_match = job.get("hist_match", defaults.get("hist_match", None))  # bool or {tile: int}
        if args.hist_match or job_hist_match:
            if isinstance(job_hist_match, dict):
                hist_match_tile = job_hist_match.get("tile", args.hist_match_tile)
            else:
                hist_match_tile = args.hist_match_tile
        else:
            hist_match_tile = None

        clips = resolve_clips(dataset)
        for clip_id, index in clips:
            eval_jobs.append({
                "job_name": job_name,
                "clip_id": clip_id,
                "data_root": data_root,
                "split": split,
                "gt_view": gt_view,
                "output_root": output_root,
                "output_subdir": output_subdir,
                "pred_view": pred_view,
                "downsample_factor": downsample_factor,
                "zero_pad": zero_pad,
                "visualize": visualize,
                "border_crop": border_crop,
                "eval_resolution": eval_resolution,
                "hist_match_tile": hist_match_tile,
                "bottom_align": args.bottom_align or job.get("bottom_align", defaults.get("bottom_align", False)),
                "flip_gt": job.get("flip_gt", defaults.get("flip_gt", False)),
            })

    if not eval_jobs:
        print("No clips to evaluate. Check --jobs filter or config.")
        return

    print(f"Total clips to evaluate: {len(eval_jobs)}")
    if args.skip_initial > 0:
        print(f"Skipping first {args.skip_initial} frames per clip")
    print("=" * 80)

    if args.dry_run:
        for ej in eval_jobs:
            out_dir = os.path.join(ej["output_root"], ej["output_subdir"],
                                   ej["clip_id"] or "", ej["pred_view"])
            gt_parts = [ej["data_root"]]
            if ej["split"]:
                gt_parts.append(ej["split"])
            if ej["clip_id"]:
                gt_parts.append(ej["clip_id"])
            if ej["gt_view"]:
                gt_parts.append(ej["gt_view"])
            gt_dir = os.path.join(*gt_parts)
            print(f"[{ej['job_name']}] {ej['clip_id'] or 'single'}")
            print(f"  Output: {out_dir}")
            print(f"  GT:     {gt_dir}")
        print(f"\nDRY RUN complete. {len(eval_jobs)} clips.")
        return

    print("Initializing LPIPS (pyiqa)...")
    lpips_vgg = pyiqa.create_metric('lpips-vgg', device=device)
    lpips_alex = pyiqa.create_metric('lpips', device=device)  # defaults to alex backbone

    # Evaluate
    job_results = {}  # job_name -> list of clip results
    for ej in eval_jobs:
        job_name = ej["job_name"]
        clip_id = ej["clip_id"] or "single"

        gt_images = load_gt_images(ej["data_root"], ej["split"], ej["clip_id"], view=ej["gt_view"])
        if gt_images is None:
            print(f"[{job_name}] {clip_id}: GT images not found, skipping")
            continue

        if ej["flip_gt"]:
            gt_images = gt_images[:, ::-1, :]
            print(f"[{job_name}] {clip_id}: flipped GT vertically (upside down)")

        if args.debug_gt:
            import cv2
            debug_dir = os.path.join(ej["output_root"], ej["output_subdir"], clip_id, "debug_gt")
            os.makedirs(debug_dir, exist_ok=True)
            print(f"[{job_name}] {clip_id}: DEBUG GT shape={gt_images.shape} dtype={gt_images.dtype} "
                  f"min={gt_images.min()} max={gt_images.max()}")
            n_debug = min(5, len(gt_images))
            for di in range(n_debug):
                frame = gt_images[di]
                # Save raw frame as-is (uint8) and also a normalized version
                raw_path = os.path.join(debug_dir, f"raw_frame_{di:04d}.png")
                norm_path = os.path.join(debug_dir, f"norm_frame_{di:04d}.png")
                if frame.dtype == np.uint8:
                    cv2.imwrite(raw_path, frame)
                else:
                    norm = ((frame - frame.min()) / (frame.max() - frame.min() + 1e-8) * 255).astype(np.uint8)
                    cv2.imwrite(raw_path, frame.astype(np.uint8))
                    cv2.imwrite(norm_path, norm)
                print(f"  frame[{di}]: shape={frame.shape} dtype={frame.dtype} min={frame.min():.3f} max={frame.max():.3f}")
            print(f"  Saved {n_debug} debug GT frames to {debug_dir}")

        output_frames = find_output_frames(ej["output_root"], ej["output_subdir"], ej["clip_id"], pred_view=ej["pred_view"])
        if not output_frames:
            print(f"[{job_name}] {clip_id}: No output frames found, skipping")
            continue

        if ej["eval_resolution"] is not None:
            print(f"[{job_name}] {clip_id}: eval_resolution={ej['eval_resolution']} "
                  f"(both pred & GT will be resized to this size with INTER_CUBIC) "
                  f"| gt_view={ej['gt_view']} gt_shape={gt_images.shape}")

        border_crop = ej["border_crop"]
        if border_crop is not None:
            top, bottom, left, right = border_crop
            h_crop, w_crop = bottom - top, right - left
            gt_h, gt_w = gt_images.shape[1], gt_images.shape[2]
            print(f"[{job_name}] {clip_id}: border_crop=({top},{bottom},{left},{right}) "
                  f"crop=({h_crop},{w_crop}) scale=({gt_h/h_crop:.3f},{gt_w/w_crop:.3f})")

        n_pred = len(output_frames)
        n_gt = len(gt_images)
        if n_pred != n_gt:
            print(f"[{job_name}] {clip_id}: WARNING: pred has {n_pred} frames, GT has {n_gt}")

        viz_dir = os.path.join(ej["output_root"], ej["output_subdir"], clip_id, "viz") if ej["visualize"] else None

        gt_index_offset = 0
        if ej["bottom_align"]:
            max_pred_idx = max(idx for idx, _ in output_frames)
            gt_index_offset = (len(gt_images) - 1) - max_pred_idx
            print(f"[{job_name}] {clip_id}: bottom-align: gt_index_offset={gt_index_offset} "
                  f"(n_gt={len(gt_images)}, max_pred_idx={max_pred_idx})")

        result = evaluate_clip(gt_images, output_frames, args.skip_initial, lpips_vgg, lpips_alex, device, downsample_factor=ej["downsample_factor"], zero_pad=ej["zero_pad"], viz_dir=viz_dir, border_crop=border_crop, hist_match_tile=ej["hist_match_tile"], do_itf=args.itf, do_ewarp=args.ewarp, ewarp_occlusion_thresh=args.ewarp_occ_thresh, gt_index_offset=gt_index_offset, eval_resolution=ej["eval_resolution"])
        if result is None:
            print(f"[{job_name}] {clip_id}: No valid frames after filtering, skipping")
            continue

        extra = ""
        if result.get("ms_ssim") is not None:
            extra += f" MS-SSIM={result['ms_ssim']:.3f}"
        if result.get("itf") is not None:
            extra += f" ITF={result['itf']:.2f}"
        if result.get("ewarp") is not None:
            extra += f" Ewarp={result['ewarp']:.5f}"
        print(f"[{job_name}] {clip_id}: "
              f"MSE={result['mse']:.5f} PSNR={result['psnr']:.2f} "
              f"SSIM={result['ssim']:.3f} LPIPS_VGG={result['lpips_vgg']:.4f} LPIPS_ALEX={result['lpips_alex']:.4f}"
              f"{extra} "
              f"({result['n_frames']} frames)")

        result["clip_id"] = clip_id
        if job_name not in job_results:
            job_results[job_name] = []
        job_results[job_name].append(result)

    # Print per-job averages
    print("\n" + "=" * 80)
    print("AVERAGES")
    print("=" * 80)
    job_averages = {}
    for job_name, results in job_results.items():
        total_frames = sum(r["n_frames"] for r in results)
        # Weighted average by number of frames
        avg_mse = sum(r["mse"] * r["n_frames"] for r in results) / total_frames
        avg_psnr = sum(r["psnr"] * r["n_frames"] for r in results) / total_frames
        avg_ssim = sum(r["ssim"] * r["n_frames"] for r in results) / total_frames
        avg_lpips_vgg = sum(r["lpips_vgg"] * r["n_frames"] for r in results) / total_frames
        avg_lpips_alex = sum(r["lpips_alex"] * r["n_frames"] for r in results) / total_frames

        ms_results = [r for r in results if r.get("ms_ssim") is not None]
        avg_ms_ssim = (sum(r["ms_ssim"] * r["n_frames"] for r in ms_results) /
                       sum(r["n_frames"] for r in ms_results)) if ms_results else None

        extra = ""
        if avg_ms_ssim is not None:
            extra += f" MS-SSIM={avg_ms_ssim:.3f}"
        itf_results = [r for r in results if r.get("itf") is not None]
        ewarp_results = [r for r in results if r.get("ewarp") is not None]
        if itf_results:
            n_pairs = sum(r["n_pairs"] for r in itf_results)
            avg_itf = sum(r["itf"] * r["n_pairs"] for r in itf_results) / n_pairs
            extra += f" ITF={avg_itf:.2f}"
        if ewarp_results:
            n_pairs = sum(r["n_pairs"] for r in ewarp_results)
            avg_ewarp = sum(r["ewarp"] * r["n_pairs"] for r in ewarp_results) / n_pairs
            extra += f" Ewarp={avg_ewarp:.5f}"
        print(f"[{job_name}] AVERAGE: "
              f"MSE={avg_mse:.5f} PSNR={avg_psnr:.2f} "
              f"SSIM={avg_ssim:.3f} LPIPS_VGG={avg_lpips_vgg:.4f} LPIPS_ALEX={avg_lpips_alex:.4f}"
              f"{extra} "
              f"({total_frames} frames, {len(results)} clips)")

        avg_dict = {
            "mse": float(avg_mse), "psnr": float(avg_psnr), "ssim": float(avg_ssim),
            "lpips_vgg": float(avg_lpips_vgg), "lpips_alex": float(avg_lpips_alex),
            "n_frames": int(total_frames), "n_clips": len(results),
        }
        if avg_ms_ssim is not None:
            avg_dict["ms_ssim"] = float(avg_ms_ssim)
        if itf_results:
            avg_dict["itf"] = float(sum(r["itf"] * r["n_pairs"] for r in itf_results) / sum(r["n_pairs"] for r in itf_results))
        if ewarp_results:
            avg_dict["ewarp"] = float(sum(r["ewarp"] * r["n_pairs"] for r in ewarp_results) / sum(r["n_pairs"] for r in ewarp_results))
        job_averages[job_name] = avg_dict

    if args.save_metrics:
        save_metrics(args.save_metrics, job_results, job_averages)
        print(f"\nMetrics written to {args.save_metrics}")


if __name__ == "__main__":
    main()