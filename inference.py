import argparse
import glob
import torch
import numpy as np
from os.path import join
import os
import cv2
from tqdm import tqdm

from utils.util import ensure_dir, flow2bgr_np
from model import model as model_arch
from data_loader.data_loaders import InferenceDataLoader
from model.model import ColorNet
from utils.util import CropParameters, get_height_width, torch2cv2, \
                       append_timestamp, setup_output_folder
from utils.timers import CudaTimer
from utils.henri_compatible import make_henri_compatible

from parse_config import ConfigParser
import parse_config  # Ensure the module is imported

# Add the specific class to the allowlist
model_info = {}
flip_flags = [[0, 1], [0, 0], [0, 1], [1, 1], [1, 0], [1, 1], [0, 1], [0, 0], [0, 1]]
VIEW_PATTERNS = {
    1: [4],
    2: [4, 3],
    3: [4, 1, 7],
    4: [4, 3, 5, 1],
    5: [4, 3, 5, 1, 7],
    6: [1, 2, 4, 5, 7, 8],
    7: [4, 3, 5, 1, 7, 0, 2],
    8: [4, 3, 5, 1, 7, 0, 2, 6],
    9: [4, 3, 5, 1, 7, 0, 2, 6, 8],
}


def select_and_duplicate_views(voxel, num_views, num_bins_per_view):
    """
    Select a subset of views and duplicate to fill 9 views.

    Args:
        voxel: tensor of shape (B, V*T, H, W) where V=9
        num_views: number of unique views to use (1-9)
        num_bins_per_view: number of temporal bins per view (T)

    Returns:
        voxel with selected views duplicated to 9 views
    """
    if num_views == 9:
        return voxel  # No change needed

    B, _, H, W = voxel.shape
    T = num_bins_per_view

    # Reshape to (B, 9, T, H, W)
    voxel_reshaped = voxel.reshape(B, 9, T, H, W)

    # Get the view indices to use
    selected_indices = VIEW_PATTERNS[num_views]

    # Select only those views: (B, num_views, T, H, W)
    selected_views = voxel_reshaped[:, selected_indices, :, :, :]
    print(f"Selected views: {selected_indices} out of 9 total views")  # Debug print

    # Duplicate to fill 9 views by cycling through selected views
    duplicated_views = []
    for i in range(9):
        idx = i % num_views
        duplicated_views.append(selected_views[:, idx:idx+1, :, :, :])
        

    # Concatenate along view dimension: (B, 9, T, H, W)
    voxel_duplicated = torch.cat(duplicated_views, dim=1)

    # Reshape back to (B, 9*T, H, W)
    voxel_out = voxel_duplicated.reshape(B, 9 * T, H, W)

    return voxel_out

def voxel_to_rgb(voxel):
    """
    Convert voxel grid to RGB image.
    Positive values shown in red, negative in blue.
    Args:
        voxel: numpy array of shape (C, H, W) or (B, C, H, W)
    Returns:
        RGB image of shape (H, W, 3) as uint8
    """
    if voxel.ndim == 4:
        voxel = voxel.squeeze(0)  # Remove batch dim
    # Sum across temporal bins
    voxel_sum = voxel.sum(axis=0)
    # Separate positive and negative
    pos = np.clip(voxel_sum, 0, None)
    neg = np.abs(np.clip(voxel_sum, None, 0))
    # Normalize
    max_val = max(pos.max(), neg.max(), 1e-5)
    pos = (pos / max_val * 255).astype(np.uint8)
    neg = (neg / max_val * 255).astype(np.uint8)
    # Create RGB: Red=positive, Blue=negative
    rgb = np.stack([pos, np.zeros_like(pos), neg], axis=-1)
    return rgb


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def legacy_compatibility(args, checkpoint):
    assert not (args.e2vid and args.firenet_legacy)
    if args.e2vid:
        args.legacy_norm = True
        final_activation = 'sigmoid'
    elif args.firenet_legacy:
        args.legacy_norm = True
        final_activation = ''
    else:
        return args, checkpoint
    # Make compatible with Henri saved models
    if not isinstance(checkpoint.get('config', None), ConfigParser) or args.e2vid or args.firenet_legacy:
        checkpoint = make_henri_compatible(checkpoint, final_activation)
    if args.firenet_legacy:
        checkpoint['config']['arch']['type'] = 'FireNet_legacy'
    return args, checkpoint


def load_model(checkpoint):
    config = checkpoint['config']
    state_dict = checkpoint['state_dict']

    try:
        model_info['num_bins'] = config['arch']['args']['unet_kwargs']['num_bins']
    except KeyError:
        model_info['num_bins'] = config['arch']['args']['num_bins']
    logger = config.get_logger('test')

    # build model architecture
    model = config.init_obj('arch', model_arch)
    logger.info(model)
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()
    if args.color:
        model = ColorNet(model)
    for param in model.parameters():
        param.requires_grad = False

    return model

def main(args, model):
    num_bins = model_info['num_bins']//args.num_views if args.use_lf else model_info['num_bins']
    if not args.combined_voxel_channels:
        num_bins = num_bins//2
    dataset_kwargs = { 
                      "transforms": {
                        "Pad": {
                            "divisible_by": 8
                        }
                    },
                      'max_length': None,
                      'use_lf': args.use_lf,
                      'cv_view_name': args.cv_view_name,
                      'sensor_resolution': None,
                      'num_bins': num_bins,
                      'filter_hot_events': args.filter_hot_events,
                      'voxel_method': {'method': args.voxel_method,
                                       'k': args.k,
                                       't': args.t,
                                       'sliding_window_w': args.sliding_window_w,
                                       'sliding_window_t': args.sliding_window_t},
                      'combined_voxel_channels': args.combined_voxel_channels,
                      'num_accumulated_frames': args.num_accumulated_frames,
                      'slowing_factor': args.slowing_factor,
                      'max_views': args.num_views,
                      }
    if args.update:
        print("Updated style model")
        dataset_kwargs['combined_voxel_channels'] = False

    if args.legacy_norm:
        print('Using legacy voxel normalization')
        dataset_kwargs['transforms'] = {'LegacyNorm': {}}

    data_loader = InferenceDataLoader(args.events_file_path, dataset_kwargs=dataset_kwargs, ltype=args.loader_type)

    height, width = get_height_width(data_loader)

    model_info['input_shape'] = height, width
    print(f"input_shape: {model_info['input_shape']}")
    crop = CropParameters(width, height, model.num_encoders)

    ts_fname = setup_output_folder(args.output_folder)
    
    model.reset_states()
    
    os.makedirs(os.path.join(args.output_folder, "output"), exist_ok=True)
    os.makedirs(os.path.join(args.output_folder, "voxel"), exist_ok=True)
    
    # load turb images
    turb_images = []
    if args.turb_image_folder is not None:
        if args.use_lf:
            # load all nine views images from view_00 to view_08 directories
            view_dirs = [os.path.join(args.turb_image_folder, f"view_{v:02d}") for v in range(9)]
            # Get frame files from each view
            view_files = []
            for view_dir in view_dirs:
                print(f"searching turb images in {view_dir}")
                files = sorted(glob.glob(os.path.join(view_dir, "*.png")))
                if len(files) == 0:
                    files = sorted(glob.glob(os.path.join(view_dir, "*.jpg")))
                view_files.append(files)
            # Group by frame index
            num_frames = len(view_files[0]) if view_files[0] else 0
            for frame_idx in range(num_frames):
                frame_views = []
                for view_idx in range(9):
                    img_path = view_files[view_idx][frame_idx]
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        # make it three channels grayscale
                        
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                        if args.flip_turb_images:
                            flip_code = flip_flags[view_idx]
                            if flip_code[0] == 1:
                                img = cv2.flip(img, 0)  # flip_code: 0=vertical, 1=horizontal, -1=both
                            if flip_code[1] == 1:
                                img = cv2.flip(img, 1)
                    frame_views.append(img)
                turb_images.append(frame_views)
        else:
            # load only center view images (view_04)
            center_view_dir = os.path.join(args.turb_image_folder, "view_04")
            turb_files = sorted(glob.glob(os.path.join(center_view_dir, "*.png")))
            if len(turb_files) == 0:
                turb_files = sorted(glob.glob(os.path.join(center_view_dir, "*.jpg")))
            for img_path in turb_files:
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    # make it three channels grayscale
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    if args.flip_turb_images:
                        img = cv2.flip(img, 0)  # flip vertically
                turb_images.append(img)
    print(f"Loaded {len(turb_images)} turb images for overlay")

    voxel_average_list = []
    for i, item in enumerate(tqdm(data_loader)):
        # Skip initial frames to allow model states to stabilize
        if i < args.delay_start_n_frames:
            continue
        voxel = item['events'].to(device)
        
        voxel_average = voxel.mean().item()
        voxel_average_list.append(voxel_average)
        
        # # Apply view ablation: select subset of views and duplicate to fill 9 views
        # if args.use_lf:
        #     voxel = select_and_duplicate_views(voxel, 3, 5)

        if not args.color:
            voxel = crop.pad(voxel)
        with CudaTimer('Inference'):
            voxel = voxel/args.scale_voxel_value # Scale voxel values
            if args.flip_voxels_vertical:
                voxel = torch.flip(voxel, dims=[-2])
            # if args.voxel_range is not None:
            #     voxel -= 0.0016
            #     voxel = torch.clamp(voxel, args.voxel_range[0], args.voxel_range[1]) # Clip voxel values to specified range
            #     print(voxel.min().item(), voxel.max().item())
            output = model(voxel)


        # save sample images, or do something with output here
        if args.is_flow:
            flow_t = torch.squeeze(crop.crop(output['flow']))
            # Convert displacement to flow
            if item['dt'] == 0:
                flow = flow_t.cpu().numpy()
            else:
                flow = flow_t.cpu().numpy() / item['dt'].numpy()
            ts = item['timestamp'].cpu().numpy()
            flow_dict = flow
            fname = 'flow_{:010d}.npy'.format(i)
            np.save(os.path.join(args.output_folder, "output",fname), flow_dict)
            with open(os.path.join(args.output_folder, "output",fname), "a") as myfile:
                myfile.write("\n")
                myfile.write("timestamp: {:.10f}".format(ts[0]))
            flow_img = flow2bgr_np(flow[0, :, :], flow[1, :, :])
            fname = 'flow_{:010d}.png'.format(i)
            cv2.imwrite(os.path.join(args.output_folder, "output",fname), flow_img)
        else:
            if args.color:
                image = output['image']
            else:
                image = crop.crop(output['image'])
                image = torch2cv2(image)
            fname = 'frame_{:010d}.png'.format(i)
            cv2.imwrite(join(args.output_folder, "output",fname), image)
        append_timestamp(ts_fname, fname, item['timestamp'].item())
        
        if i < len(data_loader):
            # overlay event frames on top of prediction
            voxel_np = voxel.cpu().numpy()
            use_prediction_bg = not args.is_flow and not args.color
            if args.use_lf:
                voxel_np = voxel_np.reshape(args.num_views, -1, voxel_np.shape[2], voxel_np.shape[3])

                grid_side = int(round(args.num_views ** 0.5))
                rows = []
                for row_idx in range(grid_side):
                    row_images = []
                    for col_idx in range(grid_side):
                        view_idx = row_idx * grid_side + col_idx
                        rgb = voxel_to_rgb(voxel_np[view_idx])
                        event_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        if use_prediction_bg:
                            background = image.copy()
                            if background.shape[:2] != event_bgr.shape[:2]:
                                background = cv2.resize(background, (event_bgr.shape[1], event_bgr.shape[0]))
                            if background.ndim == 2 or (background.ndim == 3 and background.shape[2] == 1):
                                background = cv2.cvtColor(background.squeeze(), cv2.COLOR_GRAY2BGR)
                            alpha = 0.7
                            overlay = cv2.addWeighted(background, 1.2 - alpha, event_bgr, alpha, 0)
                            row_images.append(overlay)
                        else:
                            row_images.append(event_bgr)
                    rows.append(np.concatenate(row_images, axis=1))
                grid = np.concatenate(rows, axis=0)
                voxel_fname = 'voxel_{:010d}.png'.format(i)
                cv2.imwrite(join(args.output_folder, "voxel", voxel_fname), grid)
            else:
                rgb = voxel_to_rgb(voxel_np)
                event_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if use_prediction_bg:
                    background = image.copy()
                    if background.shape[:2] != event_bgr.shape[:2]:
                        background = cv2.resize(background, (event_bgr.shape[1], event_bgr.shape[0]))
                    if background.ndim == 2 or (background.ndim == 3 and background.shape[2] == 1):
                        background = cv2.cvtColor(background.squeeze(), cv2.COLOR_GRAY2BGR)
                    # alpha = 0.7
                    # event_bgr = cv2.addWeighted(background, 1.2 - alpha, event_bgr, alpha, 0)
                voxel_fname = 'voxel_{:010d}.png'.format(i)
                cv2.imwrite(join(args.output_folder, "voxel", voxel_fname), event_bgr)
        

    # save voxel average list as a plot
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(voxel_average_list)
    plt.xlabel('Frame Index')
    plt.ylabel('Average Voxel Value')
    plt.title(f'Average Voxel Value per Frame max={max(voxel_average_list):.4f} min={min(voxel_average_list):.4f}')
    plt.savefig(os.path.join(args.output_folder, "voxel", "voxel_average_plot.png"))
    plt.close()
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Template')
    parser.add_argument('--checkpoint_path', required=True, type=str,
                        help='path to latest checkpoint (default: None)')
    parser.add_argument('--events_file_path', required=True, type=str,
                        help='path to events (HDF5)')
    parser.add_argument('--output_folder', default="/tmp/output", type=str,
                        help='where to save outputs to')
    parser.add_argument('--device', default='0', type=str,
                        help='indices of GPUs to enable')
    parser.add_argument('--is_flow', action='store_true',
                        help='If true, save output to flow npy file')
    parser.add_argument('--update', action='store_true',
                        help='Set this if using updated models')
    parser.add_argument('--color', action='store_true', default=False,
                      help='Perform color reconstruction')
    parser.add_argument('--voxel_method', default='between_frames', type=str,
                        help='which method should be used to form the voxels',
                        choices=['between_frames', 'k_events', 't_seconds'])
    parser.add_argument('--k', type=int,
                        help='new voxels are formed every k events (required if voxel_method is k_events)')
    parser.add_argument('--sliding_window_w', type=int,
                        help='sliding_window size (required if voxel_method is k_events)')
    parser.add_argument('--t', type=float,
                        help='new voxels are formed every t seconds (required if voxel_method is t_seconds)')
    parser.add_argument('--sliding_window_t', type=float,
                        help='sliding_window size in seconds (required if voxel_method is t_seconds)')
    parser.add_argument('--loader_type', default='H5', type=str,
                        help='Which data format to load (HDF5 recommended)')
    parser.add_argument('--filter_hot_events', action='store_true',
                        help='If true, auto-detect and remove hot pixels')
    parser.add_argument('--legacy_norm', action='store_true', default=False,
                        help='Normalize nonzero entries in voxel to have mean=0, std=1 according to Rebecq20PAMI and Scheerlinck20WACV.'
                        'If --e2vid or --firenet_legacy are set, --legacy_norm will be set to True (default False).')
    parser.add_argument('--e2vid', action='store_true', default=False,
                        help='set required parameters to run original e2vid as described in Rebecq20PAMI')
    parser.add_argument('--firenet_legacy', action='store_true', default=False,
                        help='set required parameters to run legacy firenet as described in Scheerlinck20WACV (not for retrained models using updated code)')
    parser.add_argument('--use_lf', action='store_true', default=False,
                        help='Use left-right flow')
    parser.add_argument('--flip_turb_images', action='store_true', default=False)
    parser.add_argument('--flip_voxels_vertical', action='store_true', default=False,
                        help='Flip voxel grid vertically before feeding into the model')
    parser.add_argument('--delay_start_n_frames', type=int, default=0,
                        help='number of initial frames to skip for inference (to avoid unstable model states at beginning)')
    parser.add_argument('--turb_image_folder', required=False, type=str,
                        help='path to turb image folder')
    parser.add_argument('--gt_image_folder', required=False, type=str,
                        help='path to gt image folder')
    parser.add_argument('--combined_voxel_channels', action='store_true', default=False,
                        help='If true, combine voxel channels into a single channel')
    parser.add_argument('--scale_voxel_value', type=float, default=1.0,
                        help='Scale factor for voxel values before feeding into the model')
    parser.add_argument('--voxel_range', type=float, nargs=2, default=None,
                        help='If set, clip voxel values to this range (min max) before feeding into the model')
    parser.add_argument('--cv_view_name', type=str, default="view_04",
                        help='Name of the center view to use for cross-view evaluation (default: view_04)')
    parser.add_argument('--num_accumulated_frames', type=int, default=1,
                        help='Number of past frames to accumulate for each voxel (default: 1, meaning only current frame)')
    parser.add_argument('--slowing_factor', type=int, default=1,
                        help='Temporal downsampling factor: each output frame spans this many input frame periods (default: 1)')
    parser.add_argument('--num_views', type=int, default=9,
                        help='Total number of LF views the model expects (9 for 3x3, 25 for 5x5). Used with --use_lf to compute bins-per-view.')
    args = parser.parse_args()
    
    if args.device is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    print('Loading checkpoint: {} ...'.format(args.checkpoint_path))
    checkpoint = torch.load(args.checkpoint_path, weights_only=False)
    args, checkpoint = legacy_compatibility(args, checkpoint)
    model = load_model(checkpoint)
    main(args, model)
