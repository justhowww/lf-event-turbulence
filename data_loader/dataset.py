import glob

from torch.utils.data import Dataset
import numpy as np
import random
import torch
import h5py
import os
# local modules
from utils.data_augmentation import *
from utils.data import data_sources
from events_contrast_maximization.utils.event_utils import events_to_voxel_torch, \
    events_to_neg_pos_voxel_torch, binary_search_torch_tensor, events_to_image_torch, \
    binary_search_h5_dset, get_hot_event_mask, save_image
from utils.util import read_json, write_json


def spatiotemporal_denoise_filter(xs, ys, ts, ps, time_window_ms=1.0, spatial_radius=1):
    """
    Apply spatiotemporal nearest neighbor filter to remove isolated noise events.
    An event is kept only if it has at least one neighbor within the specified
    time window and spatial distance.

    Args:
        xs: x coordinates of events (numpy array)
        ys: y coordinates of events (numpy array)
        ts: timestamps of events (numpy array, in seconds)
        ps: polarities of events (numpy array)
        time_window_ms: time window in milliseconds (default: 1.0)
        spatial_radius: spatial radius in pixels (default: 1)

    Returns:
        Filtered xs, ys, ts, ps arrays
    """
    if len(xs) < 2:
        return xs, ys, ts, ps

    # Convert time window to seconds
    time_window = time_window_ms / 1000.0

    # Create a mask for events to keep
    n_events = len(xs)
    keep_mask = np.zeros(n_events, dtype=bool)

    # For efficiency, we use a spatial hash map approach
    # Group events by quantized spatial location
    spatial_bins = {}
    for i in range(n_events):
        # Quantize spatial location to grid cells
        gx = int(xs[i]) // (spatial_radius + 1)
        gy = int(ys[i]) // (spatial_radius + 1)
        key = (gx, gy)
        if key not in spatial_bins:
            spatial_bins[key] = []
        spatial_bins[key].append(i)

    # For each event, check neighbors in adjacent spatial bins
    for i in range(n_events):
        if keep_mask[i]:
            continue

        x_i, y_i, t_i = xs[i], ys[i], ts[i]
        gx = int(x_i) // (spatial_radius + 1)
        gy = int(y_i) // (spatial_radius + 1)

        # Check 3x3 neighborhood of spatial bins
        found_neighbor = False
        for dx in [-1, 0, 1]:
            if found_neighbor:
                break
            for dy in [-1, 0, 1]:
                key = (gx + dx, gy + dy)
                if key not in spatial_bins:
                    continue

                for j in spatial_bins[key]:
                    if i == j:
                        continue

                    # Check spatial distance
                    if abs(xs[j] - x_i) <= spatial_radius and abs(ys[j] - y_i) <= spatial_radius:
                        # Check temporal distance
                        if abs(ts[j] - t_i) <= time_window:
                            keep_mask[i] = True
                            keep_mask[j] = True
                            found_neighbor = True
                            break

                if found_neighbor:
                    break

    # Apply mask
    return xs[keep_mask], ys[keep_mask], ts[keep_mask], ps[keep_mask]


VIEW_PATTERNS = {
    1: [4],
    2: [4, 3],
    3: [4, 3, 5],
    4: [4, 3, 5, 1],
    5: [4, 3, 5, 1, 7],
    6: [4, 3, 5, 1, 7, 0],
    7: [4, 3, 5, 1, 7, 0, 2],
    8: [4, 3, 5, 1, 7, 0, 2, 6],
    9: [4, 3, 5, 1, 7, 0, 2, 6, 8],
}



class BaseVoxelDataset(Dataset):
    """
    Dataloader for voxel grids given file containing events.
    Also loads time-synchronized frames and optic flow if available.
    Voxel grids are formed on-the-fly.
    For each index, returns a dict containing:
        * frame is a H x W tensor containing the first frame whose
          timestamp >= event tensor
        * events is a C x H x W tensor containing the voxel grid
        * flow is a 2 x H x W tensor containing the flow (displacement) from
          the current frame to the last frame
        * dt is the time spanned by 'events'
        * data_source_idx is the index of the data source (simulated, IJRR, MVSEC etc)
    Subclasses must implement:
        - get_frame(index) method which retrieves the frame at index i
        - get_flow(index) method which retrieves the optic flow at index i
        - get_events(idx0, idx1) method which gets the events between idx0 and idx1
            (in format xs, ys, ts, ps, where each is a np array
            of x, y positions, timestamps and polarities respectively)
        - load_data() initialize the data loading method and ensure the following
            members are filled:
            sensor_resolution - the sensor resolution
            has_flow - if this dataset has optic flow
            t0 - timestamp of first event
            tk - timestamp of last event
            num_events - the total number of events
            frame_ts - list of the timestamps of the frames
            num_frames - the number of frames
        - find_ts_index(timestamp) given a timestamp, find the index of
            the corresponding event

    Parameters:
        data_path Path to the file containing the event/image data
        transforms Dict containing the desired augmentations
        sensor_resolution The size of the image sensor from which the events originate
        num_bins The number of bins desired in the voxel grid
        voxel_method Which method should be used to form the voxels.
            Currently supports:
            * "k_events" (new voxels are formed every k events)
            * "t_seconds" (new voxels are formed every t seconds)
            * "between_frames" (all events between frames are taken, requires frames to exist)
            A sliding window width must be given for k_events and t_seconds,
            which determines overlap (no overlap if set to 0). Eg:
            method={'method':'k_events', 'k':10000, 'sliding_window_w':100}
            method={'method':'t_events', 't':0.5, 'sliding_window_t':0.1}
            method={'method':'between_frames'}
            Default is 'between_frames'.
    """

    def get_frame(self, index):
        """
        Get frame at index
        """
        raise NotImplementedError

    def get_flow(self, index):
        """
        Get optic flow at index
        """
        raise NotImplementedError

    def get_events(self, idx0, idx1):
        """
        Get events between idx0, idx1
        """
        raise NotImplementedError

    def load_data(self, data_path):
        """
        Perform initialization tasks and ensure essential members are populated.
        Required members are:
            members are filled:
            self.sensor_resolution - the sensor resolution
            self.has_flow - if this dataset has optic flow
            self.t0 - timestamp of first event
            self.tk - timestamp of last event
            self.num_events - the total number of events
            self.frame_ts - list of the timestamps of the frames
            self.num_frames - the number of frames
        """
        raise NotImplementedError

    def find_ts_index(self, timestamp):
        """
        Given a timestamp, find the event index
        """
        raise NotImplementedError


    def __init__(self, data_path, transforms={}, sensor_resolution=None, num_bins=5,
                 voxel_method=None, max_length=None, combined_voxel_channels=True,
                 filter_hot_events=False, denoise_filter=False, denoise_time_ms=1.0,
                 denoise_xy_pixels=1):
        """
        self.transform applies to event voxels, frames and flow.
        self.vox_transform applies to event voxels only.

        Args:
            denoise_filter: If True, apply spatiotemporal nearest neighbor filter
            denoise_time_ms: Time window in milliseconds for denoising (default: 1.0)
            denoise_xy_pixels: Spatial radius in pixels for denoising (default: 1)
        """

        self.num_bins = num_bins
        self.data_path = data_path
        self.combined_voxel_channels = combined_voxel_channels
        self.sensor_resolution = sensor_resolution
        self.data_source_idx = -1
        self.has_flow = False
        self.channels = self.num_bins if combined_voxel_channels else self.num_bins*2
        self.denoise_filter = denoise_filter
        self.denoise_time_ms = denoise_time_ms
        self.denoise_xy_pixels = denoise_xy_pixels

        self.sensor_resolution, self.t0, self.tk, self.num_events, self.frame_ts, self.num_frames = \
            None, None, None, None, None, None

        self.load_data(data_path)

        if self.sensor_resolution is None or self.has_flow is None or self.t0 is None \
                or self.tk is None or self.num_events is None or self.frame_ts is None \
                or self.num_frames is None:
            raise Exception("Dataloader failed to intialize all required members ({})".format(self.data_path))

        self.sensor_resolution = (int(self.sensor_resolution[0]), int(self.sensor_resolution[1]))
        self.num_pixels = self.sensor_resolution[0] * self.sensor_resolution[1]
        self.duration = self.tk - self.t0

        if filter_hot_events:
            secs_for_hot_mask = 0.2
            hot_pix_percent = 0.01
            hot_num = min(self.find_ts_index(secs_for_hot_mask+self.t0), self.num_events)
            xs, ys, ts, ps = self.get_events(0, hot_num)
            self.hot_events_mask = get_hot_event_mask(xs.astype(np.int), ys.astype(np.int), ps, self.sensor_resolution, num_hot=int(self.num_pixels*hot_pix_percent))
            self.hot_events_mask = np.stack([self.hot_events_mask]*self.channels, axis=2).transpose(2,0,1)
        else:
            self.hot_events_mask = np.ones([self.channels, *self.sensor_resolution])
        self.hot_events_mask = torch.from_numpy(self.hot_events_mask).float()

        if voxel_method is None:
            voxel_method = {'method': 'between_frames'}
        self.set_voxel_method(voxel_method)

        if 'LegacyNorm' in transforms.keys() and 'RobustNorm' in transforms.keys():
            raise Exception('Cannot specify both LegacyNorm and RobustNorm')

        self.normalize_voxels = False
        for norm in ['RobustNorm', 'LegacyNorm']:
            if norm in transforms.keys():
                vox_transforms_list = [eval(t)(**kwargs) for t, kwargs in transforms.items()]
                del (transforms[norm])
                self.normalize_voxels = True
                self.vox_transform = Compose(vox_transforms_list)
                break

        transforms_list = [eval(t)(**kwargs) for t, kwargs in transforms.items()]

        if len(transforms_list) == 0:
            self.transform = None
        elif len(transforms_list) == 1:
            self.transform = transforms_list[0]
        else:
            self.transform = Compose(transforms_list)
        if not self.normalize_voxels:
            self.vox_transform = self.transform

        if max_length is not None:
            self.length = min(self.length, max_length + 1)

    def __getitem__(self, index, seed=None):
        """
        Get data at index.
            :param index: index of data
            :param seed: random seed for data augmentation
        """
        assert 0 <= index < self.__len__(), "index {} out of bounds (0 <= x < {})".format(index, self.__len__())
        seed = random.randint(0, 2 ** 32) if seed is None else seed

        idx0, idx1 = self.get_event_indices(index)
        xs, ys, ts, ps = self.get_events(idx0, idx1)

        # Apply spatiotemporal denoising filter if enabled
        if self.denoise_filter and len(xs) > 0:
            xs, ys, ts, ps = spatiotemporal_denoise_filter(
                xs, ys, ts, ps,
                time_window_ms=self.denoise_time_ms,
                spatial_radius=self.denoise_xy_pixels
            )

        try:
            ts_0, ts_k  = ts[0], ts[-1]
        except:
            ts_0, ts_k = 0, 0
        if len(xs) < 3:
            voxel = self.get_empty_voxel_grid(self.combined_voxel_channels)
        else:
            xs = torch.from_numpy(xs.astype(np.float32))
            ys = torch.from_numpy(ys.astype(np.float32))
            ts = torch.from_numpy((ts-ts_0).astype(np.float32))
            ps = torch.from_numpy(ps.astype(np.float32))
            voxel = self.get_voxel_grid(xs, ys, ts, ps, combined_voxel_channels=self.combined_voxel_channels)

        voxel = self.transform_voxel(voxel, seed).float()
        dt = ts_k - ts_0
        if dt == 0:
            dt = np.array(0.0)

        #print("Get voxel: event_t0={}, event_tk={}, image_ts={}".format(ts_0, ts_k, self.frame_ts[index]))
        if self.voxel_method['method'] == 'between_frames':
            frame = self.get_frame(index)
            frame = self.transform_frame(frame, seed)

            if self.has_flow:
                flow = self.get_flow(index)
                # convert to displacement (pix)
                flow = flow * dt
                flow = self.transform_flow(flow, seed)
            else:
                flow = torch.zeros((2, frame.shape[-2], frame.shape[-1]), dtype=frame.dtype, device=frame.device)

            timestamp = torch.tensor(self.frame_ts[index], dtype=torch.float64)
            item = {'frame': frame,
                    'flow': flow,
                    'events': voxel,
                    'timestamp': timestamp,
                    'data_source_idx': self.data_source_idx,
                    'dt': torch.tensor(dt, dtype=torch.float64)}
        else:
            print("Not between")
            item = {'events': voxel,
                    'timestamp': torch.tensor(ts_k, dtype=torch.float64),
                    'data_source_idx': self.data_source_idx,
                    'dt': torch.tensor(dt, dtype=torch.float64)}
        return item

    def compute_frame_indices(self):
        """
        For each frame, find the start and end indices of the
        time synchronized events
        """
        frame_indices = []
        start_idx = 0
        for ts in self.frame_ts:
            end_index = self.find_ts_index(ts)
            frame_indices.append([start_idx, end_index])
            start_idx = end_index
        return frame_indices

    def compute_timeblock_indices(self):
        """
        For each block of time (using t_events), find the start and
        end indices of the corresponding events
        """
        timeblock_indices = []
        start_idx = 0
        for i in range(self.__len__()):
            start_time = ((self.voxel_method['t'] - self.voxel_method['sliding_window_t']) * i) + self.t0
            end_time = start_time + self.voxel_method['t']
            end_idx = self.find_ts_index(end_time)
            timeblock_indices.append([start_idx, end_idx])
            start_idx = end_idx
        return timeblock_indices

    def compute_k_indices(self):
        """
        For each block of k events, find the start and
        end indices of the corresponding events
        """
        k_indices = []
        start_idx = 0
        for i in range(self.__len__()):
            idx0 = (self.voxel_method['k'] - self.voxel_method['sliding_window_w']) * i
            idx1 = idx0 + self.voxel_method['k']
            k_indices.append([idx0, idx1])
        return k_indices

    def set_voxel_method(self, voxel_method):
        """
        Given the desired method of computing voxels,
        compute the event_indices lookup table and dataset length
        """
        self.voxel_method = voxel_method
        if self.voxel_method['method'] == 'k_events':
            self.length = max(int(self.num_events / (voxel_method['k'] - voxel_method['sliding_window_w'])), 0)
            self.event_indices = self.compute_k_indices()
        elif self.voxel_method['method'] == 't_seconds':
            self.length = max(int(self.duration / (voxel_method['t'] - voxel_method['sliding_window_t'])), 0)
            self.event_indices = self.compute_timeblock_indices()
        elif self.voxel_method['method'] == 'between_frames':
            self.length = self.num_frames - 1
            self.event_indices = self.compute_frame_indices()
        else:
            raise Exception("Invalid voxel forming method chosen ({})".format(self.voxel_method))
        if self.length <= 0:
            raise Exception(f"Current voxel generation parameters lead to invalid sequence length: {self.length} "
                          f"(num_frames={self.num_frames}, method={self.voxel_method['method']})")

    def __len__(self):
        return self.length

    def get_event_indices(self, index):
        """
        Get start and end indices of events at index
        """
        idx0, idx1 = self.event_indices[index]
        if not (idx0 >= 0 and idx1 <= self.num_events):
            raise Exception("WARNING: Event indices {},{} out of bounds 0,{}".format(idx0, idx1, self.num_events))
        return idx0, idx1

    def get_empty_voxel_grid(self, combined_voxel_channels=True):
        """Return an empty voxel grid filled with zeros"""
        if combined_voxel_channels:
            size = (self.num_bins, *self.sensor_resolution)
        else:
            size = (2*self.num_bins, *self.sensor_resolution)
        return torch.zeros(size, dtype=torch.float32)

    def get_voxel_grid(self, xs, ys, ts, ps, combined_voxel_channels=True):
        """
        Given events, return voxel grid
        :param xs: tensor containg x coords of events
        :param ys: tensor containg y coords of events
        :param ts: tensor containg t coords of events
        :param ps: tensor containg p coords of events
        :param combined_voxel_channels: if True, create voxel grid merging positive and
            negative events (resulting in NUM_BINS x H x W tensor). Otherwise, create
            voxel grid for positive and negative events separately
            (resulting in 2*NUM_BINS x H x W tensor)
        """
        if combined_voxel_channels:
            # generate voxel grid which has size self.num_bins x H x W
            voxel_grid = events_to_voxel_torch(xs, ys, ts, ps, self.num_bins, sensor_size=self.sensor_resolution)
        else:
            # generate voxel grid which has size 2*self.num_bins x H x W
            
            
            voxel_grid = events_to_neg_pos_voxel_torch(xs, ys, ts, ps, self.num_bins,
                                                       sensor_size=self.sensor_resolution)
            voxel_grid = torch.cat([voxel_grid[0], voxel_grid[1]], 0)
        voxel_grid = voxel_grid*self.hot_events_mask 

        return voxel_grid

    def transform_frame(self, frame, seed):
        """
        Augment frame and turn into tensor
        """
        # FIX: Added .copy() to ensure the array is writable before torch conversion
        frame = torch.from_numpy(np.ascontiguousarray(frame).copy()).float().unsqueeze(0) / 255
        if self.transform:
            random.seed(seed)
            frame = self.transform(frame)
        return frame

    def transform_flow(self, flow, seed):
        """
        Augment flow and turn into tensor
        """
        # FIX: Added .copy() to ensure the array is writable before torch conversion
        flow = torch.from_numpy(np.ascontiguousarray(flow).copy()).float()  # should end up [2 x H x W]
        if self.transform:
            random.seed(seed)
            flow = self.transform(flow, is_flow=True)
        return flow

    def transform_voxel(self, voxel, seed):
        """
        Augment voxel and turn into tensor
        """
        if self.vox_transform:
            random.seed(seed)
            voxel = self.vox_transform(voxel)
        return voxel

   


class DynamicH5Dataset(BaseVoxelDataset):
    """
    Dataloader for events saved in the Monash University HDF5 events format
    (see https://github.com/TimoStoff/event_utils for code to convert datasets)
    """

    def get_frame(self, index):
        return self.h5_file['images']['image{:09d}'.format(index)][:]

    def get_flow(self, index):
        return self.h5_file['flow']['flow{:09d}'.format(index)][:]

    def get_events(self, idx0, idx1):
        xs = self.h5_file['events/xs'][idx0:idx1]
        ys = self.h5_file['events/ys'][idx0:idx1]
        ts = self.h5_file['events/ts'][idx0:idx1]
        ps = self.h5_file['events/ps'][idx0:idx1] * 2.0 - 1.0
        return xs, ys, ts, ps

    def load_data(self, data_path):
        try:
            self.h5_file = h5py.File(data_path, 'r')
        except OSError as err:
            print("Couldn't open {}: {}".format(data_path, err))

        if self.sensor_resolution is None:
            self.sensor_resolution = self.h5_file.attrs['sensor_resolution'][0:2]
        else:
            self.sensor_resolution = self.sensor_resolution[0:2]
        print("sensor resolution = {}".format(self.sensor_resolution))
        self.has_flow = 'flow' in self.h5_file.keys() and len(self.h5_file['flow']) > 0
        self.t0 = self.h5_file['events/ts'][0]
        self.tk = self.h5_file['events/ts'][-1]
        self.num_events = self.h5_file.attrs["num_events"]
        self.num_frames = self.h5_file.attrs["num_imgs"]

        self.frame_ts = []
        for img_name in self.h5_file['images']:
            self.frame_ts.append(self.h5_file['images/{}'.format(img_name)].attrs['timestamp'])

        data_source = self.h5_file.attrs.get('source', 'unknown')
        try:
            self.data_source_idx = data_sources.index(data_source)
        except ValueError:
            self.data_source_idx = -1

    def find_ts_index(self, timestamp):
        idx = binary_search_h5_dset(self.h5_file['events/ts'], timestamp)
        return idx

    def compute_frame_indices(self):
        frame_indices = []
        start_idx = 0
        for img_name in self.h5_file['images']:
            end_idx = self.h5_file['images/{}'.format(img_name)].attrs['event_idx']
            frame_indices.append([start_idx, end_idx])
            start_idx = end_idx
        return frame_indices


class MemMapDataset(BaseVoxelDataset):
    """
    Dataloader for events saved in the MemMap events format used at RPG.
    (see https://github.com/TimoStoff/event_utils for code to convert datasets)
    """

    def get_frame(self, index):
        if 'images' not in self.filehandle:
            H, W = self.sensor_resolution
            return np.zeros((H, W), dtype=np.uint8)
        frame = self.filehandle['images'][index][:, :, 0]
        return frame

    def get_flow(self, index):
        flow = self.filehandle['optic_flow'][index]
        return flow

    def get_events(self, idx0, idx1):
        xy = self.filehandle["xy"][idx0:idx1]
        xs = xy[:, 0].astype(np.float32)
        ys = xy[:, 1].astype(np.float32)
        ts = self.filehandle["t"][idx0:idx1]
        ps = self.filehandle["p"][idx0:idx1] * 2.0 - 1.0
        return xs, ys, ts, ps

    def load_data(self, data_path, timestamp_fname="timestamps.npy", image_fname="images.npy",
                  optic_flow_fname="optic_flow.npy", optic_flow_stamps_fname="optic_flow_stamps.npy",
                  t_fname="t.npy", xy_fname="xy.npy", p_fname="p.npy"):

        assert os.path.isdir(data_path), '%s is not a valid data_pathectory' % data_path

        data = {}
        self.has_flow = False
        for subroot, _, fnames in sorted(os.walk(data_path)):
            for fname in sorted(fnames):
                path = os.path.join(subroot, fname)
                if not fname.endswith(".npy"):
                    continue
                try:
                    if fname.endswith(timestamp_fname):
                        data["frame_stamps"] = np.load(path)
                    elif fname.endswith(image_fname):
                        data["images"] = np.load(path, mmap_mode="r")
                    elif fname.endswith(optic_flow_fname):
                        data["optic_flow"] = np.load(path, mmap_mode="r")
                        self.has_flow = True
                    elif fname.endswith(optic_flow_stamps_fname):
                        data["optic_flow_stamps"] = np.load(path)
                    elif fname.endswith(t_fname):
                        handle = np.load(path, mmap_mode="r")
                        data["t"] = handle.reshape(-1)
                    elif fname.endswith(xy_fname):
                        handle = np.load(path, mmap_mode="r")
                        data["xy"] = handle.reshape(-1, 2)
                    elif fname.endswith(p_fname):
                        handle = np.load(path, mmap_mode="r")
                        data["p"] = handle.reshape(-1)
                except Exception as err:
                    print("Couldn't load {}:".format(path))
                    raise err
            if len(data) > 0:
                data['path'] = subroot
                if "t" not in data:
                    print("Ignoring root {} since no events".format(subroot))
                    continue
                assert (len(data['p']) == len(data['xy']) and len(data['p']) == len(data['t']))

                self.t0, self.tk = data['t'][0], data['t'][-1]
                self.num_events = len(data['p'])
                if "images" in data:
                    self.num_frames = len(data['images'])
                elif "frame_stamps" in data:
                    self.num_frames = len(data["frame_stamps"])
                else:
                    self.num_frames = 0
                    print(f"WARNING: no images.npy or timestamps.npy in {subroot}; num_frames=0")

                self.frame_ts = []
                for ts in data.get("frame_stamps", []):
                    self.frame_ts.append(ts)
                data["index"] = self.frame_ts

        self.filehandle = data
        self.find_config(data_path)

    def find_ts_index(self, timestamp):
        index = np.searchsorted(self.filehandle["t"], timestamp)
        return index

    def infer_resolution(self):
        if "images" in self.filehandle and len(self.filehandle["images"]) > 0:
            return self.filehandle["images"][0].shape[:2]
        else:
            print('WARNING: sensor resolution inferred from maximum event coordinates - highly not recommended')
            return (int(np.max(self.filehandle["xy"][:, 1])) + 1, int(np.max(self.filehandle["xy"][:, 0])) + 1)

    def find_config(self, data_path):
        if self.sensor_resolution is None:
            config = os.path.join(data_path, "dataset_config.json")
            if os.path.exists(config):
                self.config = read_json(config)
                self.data_source = self.config['data_source']
                self.sensor_resolution = self.config["sensor_resolution"]
            else:
                data_source = 'unknown'
                self.sensor_resolution = self.infer_resolution()



class LFMemMapDataset(BaseVoxelDataset):
    """
    Dataloader for events saved in the MemMap events format used at RPG.
    (see https://github.com/TimoStoff/event_utils for code to convert datasets)

    Args:
        random_drop_views: Enable random view dropping (only effective when use_lf=True)
        drop_prob: Probability of dropping each non-center view (default: 0.5)
            Ignored if drop_num_views is specified.
        drop_num_views: Number of views to drop. Can be:
            - int: exact number of views to drop
            - list/tuple [min, max]: randomly drop between min and max views
            If None, uses drop_prob instead.
        min_views: Minimum number of views to keep (default: 1, the center view)
        random_shuffle_views: Enable random shuffling of view order (only effective when use_lf=True)
    """

    def __init__(self, data_path, use_lf=True, random_drop_views=False,
                 drop_prob=0.5, drop_num_views=None, min_views=1, use_num_views = 1,
                 random_shuffle_views=False, flow_stride=1, jitter_amount=0,
                 view_translation_max=0, cv_view_name="view_04", num_accumulated_frames=1,
                 slowing_factor=1, max_views=9, **kwargs):
        self.use_lf = use_lf
        self.num_accumulated_frames = num_accumulated_frames
        self.slowing_factor = slowing_factor
        self.use_num_views = use_num_views
        self.max_views = max_views
        self.random_drop_views = random_drop_views and use_lf  # Only effective when use_lf=True
        self.drop_prob = drop_prob
        self.drop_num_views = drop_num_views
        self.min_views = min_views
        self.random_shuffle_views = random_shuffle_views and use_lf  # Only effective when use_lf=True
        self.flow_stride = flow_stride
        self.jitter_amount = jitter_amount
        self.view_translation_max = view_translation_max
        self.cv_view_name = cv_view_name
        super().__init__(data_path, **kwargs)
        # Adjust dataset length: each item now spans slowing_factor frame periods
        if self.voxel_method['method'] == 'between_frames':
            self.length = (self.num_frames - 1) // self.slowing_factor

    def get_frame(self, index, view_id=0):
        if 'images' not in self.views[view_id]:
            H, W = self.sensor_resolution
            return np.zeros((H, W), dtype=np.uint8)
        frame = self.views[view_id]['images'][index]
        if len(frame.shape) == 3:
            frame = frame[:, :, 0]
        elif len(frame.shape) == 2:
            frame = frame
        else:
            raise Exception("Unexpected frame shape: {}".format(frame.shape))
        return frame

    def get_flow(self, index, view_id=0):
        if self.flow_stride > 1:
            if index >= self.flow_stride:
                flow_index = index - self.flow_stride
                return self.views[view_id]['optic_flow'][flow_index]
            else:
                return np.zeros((2, *self.sensor_resolution), dtype=np.float32)
        return self.views[view_id]['optic_flow'][index]

    def get_events(self, idx0, idx1, view_id=0):
        view = self.views[view_id]
        
        xy = view["xy"][idx0:idx1].astype(np.float32)
        ts = view["t"][idx0:idx1]
        ps = view["p"][idx0:idx1] * 2.0 - 1.0  # This is actually fine for small arrays
        
        return xy[:, 0], xy[:, 1], ts, ps
    
    def load_data(self, data_path, timestamp_fname="timestamps.npy", image_fname="images.npy",
                  optic_flow_fname="optic_flow.npy", optic_flow_stamps_fname="optic_flow_stamps.npy",
                  t_fname="t.npy", xy_fname="xy.npy", p_fname="p.npy",
                  image_event_indices_fname="image_event_indices.npy"):

        assert os.path.isdir(data_path), '%s is not a valid data_pathectory' % data_path

        alt_timestamp_fnames = {timestamp_fname, "images_ts.npy"}
        alt_t_fnames = {t_fname, "events_ts.npy"}
        alt_xy_fnames = {xy_fname, "events_xy.npy"}
        alt_p_fnames = {p_fname, "events_p.npy"}
        alt_image_indices_fnames = {image_event_indices_fname, "image_event_indices.npy", "index.npy"}

        # The pattern matches data_path/view_ followed by two digits
        pattern = os.path.join(data_path, "view_[0-9][0-9]")

        view_dirs = sorted([
            d for d in glob.glob(pattern) 
            if os.path.isdir(d)
        ])
        if not view_dirs:
            view_dirs = [data_path]

        self.views = []
        self.view_event_indices = []
        self.has_flow = True

        def _load_view(view_root):
            data = {}
            for subroot, _, fnames in sorted(os.walk(view_root)):
                for fname in sorted(fnames):
                    path = os.path.join(subroot, fname)
                    view_dir = os.path.basename(subroot)

                    if self.use_lf and view_dir not in ["view_{:02d}".format(i) for i in range(self.max_views)]:
                        continue
                    if not fname.endswith(".npy"):
                        continue
                    try:
                        if fname in alt_timestamp_fnames:
                            data["frame_stamps"] = np.load(path)
                        elif fname in alt_image_indices_fnames:
                            data["image_event_indices"] = np.load(path)
                        elif fname.endswith(image_fname):
                            data["images"] = np.load(path, mmap_mode="r")
                        elif fname.endswith(optic_flow_fname):
                            data["optic_flow"] = np.load(path, mmap_mode="r")
                        elif fname.endswith(optic_flow_stamps_fname):
                            data["optic_flow_stamps"] = np.load(path)
                        elif fname in alt_t_fnames:
                            handle = np.load(path, mmap_mode="r")
                            data["t"] = handle if handle.ndim == 1 else handle.reshape(-1)
                        elif fname in alt_xy_fnames:
                            handle = np.load(path, mmap_mode="r")
                            data["xy"] = handle if handle.ndim == 2 else handle.reshape(-1, 2)
                        elif fname in alt_p_fnames:
                            handle = np.load(path, mmap_mode="r")
                            data["p"] = handle if handle.ndim == 1 else handle.reshape(-1)
                    except Exception as err:
                        print("Couldn't load {}:".format(path))
                        raise err

            # If shared files not found in view dir, check parent (clip) dir
            parent_dir = os.path.dirname(view_root)
            if "optic_flow" not in data:
                parent_flow = os.path.join(parent_dir, optic_flow_fname)
                if os.path.exists(parent_flow):
                    data["optic_flow"] = np.load(parent_flow, mmap_mode="r")
            if "images" not in data:
                parent_images = os.path.join(parent_dir, image_fname)
                if os.path.exists(parent_images):
                    data["images"] = np.load(parent_images, mmap_mode="r")
            if "frame_stamps" not in data:
                for ts_fname in alt_timestamp_fnames:
                    parent_ts = os.path.join(parent_dir, ts_fname)
                    if os.path.exists(parent_ts):
                        data["frame_stamps"] = np.load(parent_ts)
                        break

            if len(data) == 0:
                return None
            data['path'] = view_root
            if "t" not in data:
                raise Exception("Missing event timestamps in {}".format(view_root))
            assert (len(data['p']) == len(data['xy']) and len(data['p']) == len(data['t']))

            frame_event_indices = None
            if "image_event_indices" in data:
                indices = np.asarray(data["image_event_indices"]).squeeze()
                if indices.ndim == 2 and indices.shape[1] == 2:
                    frame_event_indices = indices.astype(np.int64)
                elif indices.ndim == 2 and indices.shape[0] == 2:
                    frame_event_indices = indices.T.astype(np.int64)
                else:
                    end_indices = indices.astype(np.int64).reshape(-1)
                    start_indices = np.concatenate(([0], end_indices[:-1]))
                    frame_event_indices = np.stack([start_indices, end_indices], axis=1)

            if "frame_stamps" in data:
                frame_ts = [ts for ts in data["frame_stamps"]]
            elif frame_event_indices is not None:
                end_idx = frame_event_indices[:, 1]
                end_idx = np.clip(end_idx, 0, len(data["t"]) - 1)
                frame_ts = [data["t"][i] for i in end_idx]
            else:
                raise Exception(
                    "LFMemMapDataset requires either timestamps.npy or image_event_indices.npy "
                    "to derive frame timestamps."
                )

            data["frame_ts"] = frame_ts
            data["frame_event_indices"] = frame_event_indices
            
           
            
            return data

        if self.use_lf and self.use_num_views > 1 and self.use_num_views in VIEW_PATTERNS:
            # Load specific number of views based on VIEW_PATTERNS
            indices = VIEW_PATTERNS[self.use_num_views]
            sub_view_dirs = [view_dirs[i] for i in indices]
            for view_root in sub_view_dirs:
                data = _load_view(view_root)
                if data is None:
                    continue
                self.views.append(data)
                self.view_event_indices.append(data["frame_event_indices"])
                self.has_flow = self.has_flow and ("optic_flow" in data)
        elif self.use_lf:
            # Load all views
            for view_root in view_dirs:
                data = _load_view(view_root)
                if data is None:
                    print(f"Failed to load view: {view_root}")
                    continue
                self.views.append(data)
                self.view_event_indices.append(data["frame_event_indices"])
                self.has_flow = self.has_flow and ("optic_flow" in data)
        else:
            center_dir = os.path.join(data_path, self.cv_view_name)
            if os.path.isdir(center_dir):
                view_root = center_dir
            elif view_dirs:
                view_root = view_dirs[0]
            else:
                view_root = data_path
            data = _load_view(view_root)
            if data is not None:
                self.views.append(data)
                self.view_event_indices.append(data["frame_event_indices"])
                self.has_flow = self.has_flow and ("optic_flow" in data)
            
        if len(self.views) == 0:
            raise Exception("No valid view data found in {}".format(data_path))

        master = self.views[0]
        self.t0, self.tk = master['t'][0], master['t'][-1]
        self.num_events = len(master['p'])
        self.frame_event_indices = master.get("frame_event_indices")
        self.frame_ts = master.get("frame_ts", [])
        
        # Determine num_frames from images, frame_ts, or frame_event_indices
        if "images" in master:
            self.num_frames = len(master['images'])
            print(f"  -> num_frames from images: {self.num_frames}")
        elif self.frame_ts:
            self.num_frames = len(self.frame_ts)
            print(f"  -> num_frames from frame_ts: {self.num_frames}")
        elif self.frame_event_indices is not None:
            # frame_event_indices is (N, 2) for single view
            self.num_frames = len(self.frame_event_indices)
            print(f"  -> num_frames from frame_event_indices: {self.num_frames}")
        else:
            self.num_frames = 0
            print(f"WARNING: Could not determine num_frames for {data_path}. "
                  f"images={'present' if 'images' in master else 'missing'}, "
                  f"frame_ts={len(self.frame_ts) if self.frame_ts else 'None'}, "
                  f"frame_event_indices={'present' if self.frame_event_indices is not None else 'None'}")
        
        print(f"  -> Final num_frames: {self.num_frames}, num_events: {self.num_events}")
        
            
        self.filehandle = master
        self.find_config(data_path)
        
        print(f"total views loaded: {len(self.views)}, has_flow: {self.has_flow}, sensor_resolution: {self.sensor_resolution}") # len = 1

    def find_ts_index(self, timestamp):
        index = np.searchsorted(self.filehandle["t"], timestamp)
        return index

    def compute_frame_indices(self):
        if self.frame_event_indices is not None:
            return self.frame_event_indices.tolist()
        return super().compute_frame_indices()

    @staticmethod
    def _translate_voxel(voxel, dx, dy):
        """Translate voxel grid by (dx, dy) pixels with zero-fill."""
        C, H, W = voxel.shape
        result = torch.zeros_like(voxel)
        src_y = slice(max(0, -dy), min(H, H - dy))
        src_x = slice(max(0, -dx), min(W, W - dx))
        dst_y = slice(max(0, dy), min(H, H + dy))
        dst_x = slice(max(0, dx), min(W, W + dx))
        result[:, dst_y, dst_x] = voxel[:, src_y, src_x]
        return result

    def __getitem__(self, index, seed=None):
        assert 0 <= index < self.__len__(), "index {} out of bounds (0 <= x < {})".format(index, self.__len__())
        seed = random.randint(0, 2 ** 32) if seed is None else seed

        # Map item index to frame space: each item spans slowing_factor frame periods
        frame_idx = (index + 1) * self.slowing_factor - 1

        voxels = []
        frame = None
        flow = None
        dt_master = 0.0
        for view_id, _view in enumerate(self.views):
            start_frame = max(0, index - self.num_accumulated_frames + 1) * self.slowing_factor
            idx0, _ = self.view_event_indices[view_id][start_frame]
            _, idx1 = self.view_event_indices[view_id][frame_idx]

            if not (idx0 >= 0 and idx1 <= len(_view["t"])):
                raise Exception("WARNING: Event indices {},{} out of bounds 0,{}".format(idx0, idx1, len(_view["t"])))

            xs, ys, ts, ps = self.get_events(idx0, idx1, view_id=view_id)

            # Apply temporal jitter (dithering) to event timestamps
            if self.jitter_amount > 0 and len(ts) > 0:
                noise = np.random.uniform(-self.jitter_amount, self.jitter_amount, size=ts.shape)
                ts = ts.astype(np.float64) + noise
                sort_idx = np.argsort(ts)
                xs, ys, ts, ps = xs[sort_idx], ys[sort_idx], ts[sort_idx], ps[sort_idx]
                print(f"Applied jitter of +/- {self.jitter_amount} to event timestamps for view {view_id}, index {index}")

            # Apply spatiotemporal denoising filter if enabled
            if self.denoise_filter and len(xs) > 0:
                xs, ys, ts, ps = spatiotemporal_denoise_filter(
                    xs, ys, ts, ps,
                    time_window_ms=self.denoise_time_ms,
                    spatial_radius=self.denoise_xy_pixels
                )

            if len(ts) > 0:
                ts_0, ts_k = ts[0], ts[-1]
            else:
                ts_0, ts_k = 0, 0
            dt_view = ts_k - ts_0
            if view_id == 0:
                dt_master = dt_view

            if len(xs) < 3:
                voxel = self.get_empty_voxel_grid(self.combined_voxel_channels)
            else:
                event_data = np.stack([xs, ys, ts - ts_0, ps], axis=0).astype(np.float32)
                event_tensor = torch.from_numpy(event_data)
                xs_t, ys_t, ts_t, ps_t = event_tensor

                H, W = self.sensor_resolution
                xs_t = xs_t.clamp(0, W - 1)
                ys_t = ys_t.clamp(0, H - 1)

                if ts_t[-1] == ts_t[0]:
                    # add a small delta to the last timestamp
                    ts_t[-1] += 1e-6
                voxel = self.get_voxel_grid(xs_t, ys_t, ts_t, ps_t, combined_voxel_channels=self.combined_voxel_channels)

            voxel = self.transform_voxel(voxel, seed).float()
            voxels.append(voxel)

            if self.voxel_method['method'] == 'between_frames':
                if view_id == 0:
                    frame = self.get_frame(frame_idx, view_id=view_id)
                    frame = self.transform_frame(frame, seed)

                    if self.has_flow:
                        flow = self.get_flow(frame_idx, view_id=view_id)
                        # flow = flow * dt_view
                        flow = self.transform_flow(flow, seed)

        # Random view augmentations (only when use_lf=True)
        num_views = len(voxels)

        # Random per-view translation (simulates disparity for spatial transformer training)
        if self.view_translation_max > 0 and num_views > 1:
            for v_idx in range(1, num_views):  # skip index 0 = center view
                dx = random.randint(-self.view_translation_max, self.view_translation_max)
                dy = random.randint(-self.view_translation_max, self.view_translation_max)
                if dx != 0 or dy != 0:
                    voxels[v_idx] = self._translate_voxel(voxels[v_idx], dx, dy)

        # Random view dropping
        if self.random_drop_views and num_views > 1:
            # Center view index (for 9 views: 4, for other counts: middle index)
            center_idx = num_views // 2
            # Determine which views to potentially drop (exclude center)
            droppable_indices = [i for i in range(num_views) if i != center_idx]
            # Maximum number of views we can drop while keeping min_views
            max_drops = min(len(droppable_indices), num_views - self.min_views)

            if self.drop_num_views is not None:
                # Use specified number of views to drop
                if isinstance(self.drop_num_views, (list, tuple)):
                    drop_min, drop_max = self.drop_num_views
                    num_to_drop = random.randint(drop_min, min(drop_max, max_drops))
                else:
                    num_to_drop = min(self.drop_num_views, max_drops)
                views_to_drop = random.sample(droppable_indices, num_to_drop) if num_to_drop > 0 else []
            else:
                # Use probability-based dropping
                views_to_drop = [i for i in droppable_indices if random.random() < self.drop_prob]
                if len(views_to_drop) > max_drops:
                    views_to_drop = random.sample(views_to_drop, max_drops)

            # Replace dropped views with zero tensors
            for drop_idx in views_to_drop:
                voxels[drop_idx] = torch.zeros_like(voxels[drop_idx])

        # Random view shuffling (only when use_lf=True and random_shuffle_views=True)
        if self.random_shuffle_views and num_views > 1:
            shuffle_indices = list(range(num_views))
            random.shuffle(shuffle_indices)
            voxels = [voxels[i] for i in shuffle_indices]

        events = torch.stack(voxels, dim=0)
        
        
        # ! for 2D Unet, reshape events to (T, H, W) from (V, T, H, W)
        events = events.reshape(-1, events.shape[-2], events.shape[-1])
        if self.voxel_method['method'] == 'between_frames':
            if frame is None:
                raise Exception("LFMemMapDataset expected frames but none were loaded")
            if self.has_flow:
                if flow is None:
                    flow = torch.zeros((2, frame.shape[-2], frame.shape[-1]),
                                       dtype=frame.dtype, device=frame.device)
            else:
                flow = torch.zeros((2, frame.shape[-2], frame.shape[-1]),
                                   dtype=frame.dtype, device=frame.device)

            timestamp = torch.tensor(self.frame_ts[frame_idx], dtype=torch.float64)
            item = {'frame': frame, # (C, H, W), dtype: float32, range: [0,1]
                    'flow': flow,
                    'events': events, # (views, T, H, W) -> (views * T, H, W), float32, range: [-1, 1]
                    'timestamp': timestamp,
                    'data_source_idx': self.data_source_idx,
                    'dt': torch.tensor(dt_master, dtype=torch.float64),
                    'num_views': len(self.views),
                    'use_lf': self.use_lf}
        else:
            item = {'events': events,
                    'timestamp': torch.tensor(self.frame_ts[frame_idx], dtype=torch.float64),
                    'data_source_idx': self.data_source_idx,
                    'dt': torch.tensor(dt_master, dtype=torch.float64),
                    'num_views': len(self.views),
                    'use_lf': self.use_lf}
            
       
        return item

    def infer_resolution(self):
        if "images" in self.filehandle and len(self.filehandle["images"]) > 0:
            return self.filehandle["images"][0].shape[:2]
        else:
            print('WARNING: sensor resolution inferred from maximum event coordinates - highly not recommended')
            return (int(np.max(self.filehandle["xy"][:, 1])) + 1, int(np.max(self.filehandle["xy"][:, 0])) + 1)

    def find_config(self, data_path):
        if self.sensor_resolution is not None:
            return
        # Merge the clip-level config with the loaded master view's own config
        # (view wins), so a clip can mix resolutions across views -- e.g. the
        # 768x768 view_cv (read for the center-view model) alongside the
        # 256x256 light-field views. The clip-level config supplies shared
        # fields like data_source.
        cfg = {}
        clip_config = os.path.join(data_path, "dataset_config.json")
        if os.path.exists(clip_config):
            cfg.update(read_json(clip_config))
        view_path = self.views[0].get("path") if self.views else None
        if view_path:
            view_config = os.path.join(view_path, "dataset_config.json")
            if os.path.exists(view_config):
                cfg.update(read_json(view_config))
        self.config = cfg
        self.data_source = cfg.get('data_source', 'unknown')
        if "sensor_resolution" in cfg:
            self.sensor_resolution = tuple(cfg["sensor_resolution"])
            print("Sensor resolution from config (view-aware): {}".format(self.sensor_resolution))
        else:
            self.sensor_resolution = self.infer_resolution()
            print("Inferred sensor resolution: {}".format(self.sensor_resolution))




class LFDynamicH5Dataset(BaseVoxelDataset):
    """
    Dataloader for light field events saved in the Monash University HDF5 events format.
    Supports multiple views for light field data.
    (see https://github.com/TimoStoff/event_utils for code to convert datasets)

    Args:
        use_lf: Enable light field mode with multiple views
        use_num_views: Number of views to use (uses VIEW_PATTERNS for selection)
        random_drop_views: Enable random view dropping (only effective when use_lf=True)
        drop_prob: Probability of dropping each non-center view (default: 0.5)
        drop_num_views: Number of views to drop. Can be int or [min, max] range.
        min_views: Minimum number of views to keep (default: 1, the center view)
        random_shuffle_views: Enable random shuffling of view order
    """

    def __init__(self, data_path, use_lf=True, random_drop_views=False,
                 drop_prob=0.5, drop_num_views=None, min_views=1, use_num_views=1,
                 random_shuffle_views=False, max_views=9, **kwargs):
        self.use_lf = use_lf
        self.use_num_views = use_num_views
        self.max_views = max_views
        self.random_drop_views = random_drop_views and use_lf
        self.drop_prob = drop_prob
        self.drop_num_views = drop_num_views
        self.min_views = min_views
        self.random_shuffle_views = random_shuffle_views and use_lf
        super().__init__(data_path, **kwargs)

    def get_frame(self, index, view_id=0):
        return self.h5_files[view_id]['images']['image{:09d}'.format(index)][:]

    def get_flow(self, index, view_id=0):
        return self.h5_files[view_id]['flow']['flow{:09d}'.format(index)][:]

    def get_events(self, idx0, idx1, view_id=0):
        h5_file = self.h5_files[view_id]
        xs = h5_file['events/xs'][idx0:idx1]
        ys = h5_file['events/ys'][idx0:idx1]
        ts = h5_file['events/ts'][idx0:idx1]
        ps = h5_file['events/ps'][idx0:idx1] * 2.0 - 1.0
        return xs, ys, ts, ps

    def load_data(self, data_path):
        # Find view directories or H5 files
        # if os.path.isfile(data_path) and data_path.endswith('.h5'):
        #     # Single H5 file case
        #     h5_paths = [data_path]
        if os.path.isdir(data_path):
            # Directory case - look for view_XX subdirs with H5 files or H5 files directly
            view_dirs = sorted([
                os.path.join(data_path, d)
                for d in os.listdir(data_path)
                if d.startswith("view_") and os.path.isdir(os.path.join(data_path, d))
            ])
            if view_dirs:
                # Find H5 files in view directories
                h5_paths = []
                for view_dir in view_dirs:
                    h5_files_in_dir = [
                        os.path.join(view_dir, f)
                        for f in os.listdir(view_dir)
                        if f.endswith('.h5')
                    ]
                    if h5_files_in_dir:
                        h5_paths.append(sorted(h5_files_in_dir)[0])
            else:
                # Look for H5 files directly in data_path
                h5_paths = sorted([
                    os.path.join(data_path, f)
                    for f in os.listdir(data_path)
                    if f.endswith('.h5')
                ])
        else:
            raise Exception(f"Invalid data_path: {data_path}")

        if not h5_paths:
            raise Exception(f"No H5 files found in {data_path}")

        # Select views based on use_lf and use_num_views
        if self.use_lf and self.use_num_views > 1 and self.use_num_views in VIEW_PATTERNS:
            indices = VIEW_PATTERNS[self.use_num_views]
            h5_paths = [h5_paths[i] for i in indices if i < len(h5_paths)]
        elif not self.use_lf:
            # Use only center view (index max_views//2: 4 for 9 views, 12 for 25 views)
            center_idx = self.max_views // 2
            if len(h5_paths) > center_idx:
                h5_paths = [h5_paths[center_idx]]
            else:
                h5_paths = [h5_paths[0]]

        # Load H5 files
        self.h5_files = []
        self.view_frame_indices = []
        self.has_flow = True

        for h5_path in h5_paths:
            try:
                h5_file = h5py.File(h5_path, 'r')
                self.h5_files.append(h5_file)

                # Compute frame indices for this view
                frame_indices = []
                start_idx = 0
                for img_name in sorted(h5_file['images'].keys()):
                    end_idx = h5_file['images/{}'.format(img_name)].attrs['event_idx']
                    frame_indices.append([start_idx, end_idx])
                    start_idx = end_idx
                self.view_frame_indices.append(frame_indices)

                # Check if this view has flow
                self.has_flow = self.has_flow and ('flow' in h5_file.keys() and len(h5_file['flow']) > 0)
            except OSError as err:
                print("Couldn't open {}: {}".format(h5_path, err))
                raise err

        if len(self.h5_files) == 0:
            raise Exception(f"No valid H5 files loaded from {data_path}")

        # Use first view as master for metadata
        master = self.h5_files[0]

        if self.sensor_resolution is None:
            self.sensor_resolution = master.attrs['sensor_resolution'][0:2]
        else:
            self.sensor_resolution = self.sensor_resolution[0:2]
        print("sensor resolution = {}".format(self.sensor_resolution))

        self.t0 = master['events/ts'][0]
        self.tk = master['events/ts'][-1]
        self.num_events = master.attrs["num_events"]
        self.num_frames = master.attrs["num_imgs"]

        self.frame_ts = []
        for img_name in sorted(master['images'].keys()):
            self.frame_ts.append(master['images/{}'.format(img_name)].attrs['timestamp'])

        data_source = master.attrs.get('source', 'unknown')
        try:
            self.data_source_idx = data_sources.index(data_source)
        except ValueError:
            self.data_source_idx = -1

    def find_ts_index(self, timestamp):
        idx = binary_search_h5_dset(self.h5_files[0]['events/ts'], timestamp)
        return idx

    def compute_frame_indices(self):
        # Return frame indices for master view
        return self.view_frame_indices[0]

    def __getitem__(self, index, seed=None):
        assert 0 <= index < self.__len__(), "index {} out of bounds (0 <= x < {})".format(index, self.__len__())
        seed = random.randint(0, 2 ** 32) if seed is None else seed

        voxels = []
        frame = None
        flow = None
        dt_master = 0.0

        for view_id in range(len(self.h5_files)):
            idx0, idx1 = self.view_frame_indices[view_id][index]

            xs, ys, ts, ps = self.get_events(idx0, idx1, view_id=view_id)

            # Apply spatiotemporal denoising filter if enabled
            if self.denoise_filter and len(xs) > 0:
                xs, ys, ts, ps = spatiotemporal_denoise_filter(
                    xs, ys, ts, ps,
                    time_window_ms=self.denoise_time_ms,
                    spatial_radius=self.denoise_xy_pixels
                )

            if len(ts) > 0:
                ts_0, ts_k = ts[0], ts[-1]
            else:
                ts_0, ts_k = 0, 0
            dt_view = ts_k - ts_0
            if view_id == 0:
                dt_master = dt_view

            if len(xs) < 3:
                voxel = self.get_empty_voxel_grid(self.combined_voxel_channels)
            else:
                xs = torch.from_numpy(xs.astype(np.float32))
                ys = torch.from_numpy(ys.astype(np.float32))
                ts_t = torch.from_numpy((ts - ts_0).astype(np.float32))
                ps = torch.from_numpy(ps.astype(np.float32))

                if len(ts_t) > 1 and ts_t[-1] == ts_t[0]:
                    ts_t[-1] += 1e-6
                voxel = self.get_voxel_grid(xs, ys, ts_t, ps, combined_voxel_channels=self.combined_voxel_channels)

            voxel = self.transform_voxel(voxel, seed).float()
            voxels.append(voxel)

            if self.voxel_method['method'] == 'between_frames':
                if view_id == 0:
                    frame = self.get_frame(index, view_id=view_id)
                    frame = self.transform_frame(frame, seed)

                    if self.has_flow:
                        flow = self.get_flow(index, view_id=view_id)
                        flow = self.transform_flow(flow, seed)

        # Random view augmentations
        num_views = len(voxels)

        # Random view dropping
        if self.random_drop_views and num_views > 1:
            center_idx = num_views // 2
            droppable_indices = [i for i in range(num_views) if i != center_idx]
            max_drops = min(len(droppable_indices), num_views - self.min_views)

            if self.drop_num_views is not None:
                if isinstance(self.drop_num_views, (list, tuple)):
                    drop_min, drop_max = self.drop_num_views
                    num_to_drop = random.randint(drop_min, min(drop_max, max_drops))
                else:
                    num_to_drop = min(self.drop_num_views, max_drops)
                views_to_drop = random.sample(droppable_indices, num_to_drop) if num_to_drop > 0 else []
            else:
                views_to_drop = [i for i in droppable_indices if random.random() < self.drop_prob]
                if len(views_to_drop) > max_drops:
                    views_to_drop = random.sample(views_to_drop, max_drops)

            for drop_idx in views_to_drop:
                voxels[drop_idx] = torch.zeros_like(voxels[drop_idx])

        # Random view shuffling
        if self.random_shuffle_views and num_views > 1:
            shuffle_indices = list(range(num_views))
            random.shuffle(shuffle_indices)
            voxels = [voxels[i] for i in shuffle_indices]

        events = torch.stack(voxels, dim=0)

        # Reshape events from (V, T, H, W) to (V*T, H, W) for 2D UNet
        events = events.reshape(-1, events.shape[-2], events.shape[-1])

        if self.voxel_method['method'] == 'between_frames':
            if frame is None:
                raise Exception("LFDynamicH5Dataset expected frames but none were loaded")
            if not self.has_flow or flow is None:
                flow = torch.zeros((2, frame.shape[-2], frame.shape[-1]),
                                   dtype=frame.dtype, device=frame.device)

            timestamp = torch.tensor(self.frame_ts[index], dtype=torch.float64)
            item = {'frame': frame,
                    'flow': flow,
                    'events': events,
                    'timestamp': timestamp,
                    'data_source_idx': self.data_source_idx,
                    'dt': torch.tensor(dt_master, dtype=torch.float64),
                    'num_views': len(self.h5_files),
                    'use_lf': self.use_lf}
        else:
            item = {'events': events,
                    'timestamp': torch.tensor(self.frame_ts[index], dtype=torch.float64),
                    'data_source_idx': self.data_source_idx,
                    'dt': torch.tensor(dt_master, dtype=torch.float64),
                    'num_views': len(self.h5_files),
                    'use_lf': self.use_lf}

        return item


class SequenceDataset(Dataset):
    """Load sequences of time-synchronized {event tensors + frames} from a folder."""
    def __init__(self, data_root, sequence_length, dataset_type='MemMapDataset',
            step_size=None, proba_pause_when_running=0.0,
            proba_pause_when_paused=0.0, normalize_image=False,
            noise_kwargs={}, hot_pixel_kwargs={}, dataset_kwargs={}):
        self.L = sequence_length
        self.step_size = step_size if step_size is not None else self.L
        self.proba_pause_when_running = proba_pause_when_running
        self.proba_pause_when_paused = proba_pause_when_paused
        self.normalize_image = normalize_image
        self.noise_kwargs = noise_kwargs
        self.hot_pixel_kwargs = hot_pixel_kwargs

        assert(self.L > 0)
        assert(self.step_size > 0)

        self.dataset = eval(dataset_type)(data_root, **dataset_kwargs)
        if self.L >= self.dataset.length:
            self.length = 0
        else:
            self.length = (self.dataset.length - self.L) // self.step_size + 1

    def __len__(self):
        return self.length

    # def __getitem__(self, i):
    #     """ Returns a list containing synchronized events <-> frame pairs
    #         [e_{i-L} <-> I_{i-L},
    #          e_{i-L+1} <-> I_{i-L+1},
    #         ...,
    #         e_{i-1} <-> I_{i-1},
    #         e_i <-> I_i]
    #     """
    #     assert(i >= 0)
    #     assert(i < self.length)

    #     # generate a random seed here, that we will pass to the transform function
    #     # of each item, to make sure all the items in the sequence are transformed
    #     # in the same way
    #     seed = random.randint(0, 2**32)

    #     # data augmentation: add random, virtual "pauses",
    #     # i.e. zero out random event tensors and repeat the last frame
    #     sequence = []

    #     # add the first element (i.e. do not start with a pause)
    #     k = 0
    #     j = i * self.step_size
    #     item = self.dataset.__getitem__(j, seed)
    #     sequence.append(item)

    #     paused = False
    #     for n in range(self.L - 1):

    #         # decide whether we should make a "pause" at this step
    #         # the probability of "pause" is conditioned on the previous state (to encourage long sequences)
    #         u = np.random.rand()
    #         if paused:
    #             probability_pause = self.proba_pause_when_paused
    #         else:
    #             probability_pause = self.proba_pause_when_running
    #         paused = (u < probability_pause)

    #         if paused:
    #             # add a tensor filled with zeros, paired with the last frame
    #             # do not increase the counter
    #             item = self.dataset.__getitem__(j + k, seed)
    #             item['events'].fill_(0.0)
    #             if 'flow' in item:
    #                 item['flow'].fill_(0.0)
    #             sequence.append(item)
    #         else:
    #             # normal case: append the next item to the list
    #             k += 1
    #             item = self.dataset.__getitem__(j + k, seed)
    #             sequence.append(item)
    #         # add noise
    #         if self.noise_kwargs:
    #             item['events'] = add_noise_to_voxel(item['events'], **self.noise_kwargs)

    #     # add hot pixels
    #     if self.hot_pixel_kwargs:
    #         add_hot_pixels_to_sequence_(sequence, **self.hot_pixel_kwargs)

    #     # normalize image
    #     if self.normalize_image:
    #         normalize_image_sequence_(sequence, key='frame')
    #     return sequence


    def __getitem__(self, i):
        """
        Returns a dictionary containing time-synchronized {event tensors + frames}
        stacked along the first dimension (sequence length).
        
        Output shapes (approximate):
        - events: [L, Num_Views, C, H, W]
        - frame:  [L, C, H, W]
        - flow:   [L, 2, H, W]
        """
        assert(i >= 0)
        assert(i < self.length)

        # Generate a random seed to ensure consistent transformation across the sequence
        seed = random.randint(0, 2**32)

        # 1. Build the sequence as a list first (Standard logic)
        sequence = []

        # Initialize indices
        k = 0
        j = i * self.step_size
        
        # Load the first element
        item = self.dataset.__getitem__(j, seed)
        sequence.append(item)

        paused = False
        for n in range(self.L - 1):
            # Decide whether to "pause" (virtual pause augmentation)
            u = np.random.rand()
            if paused:
                probability_pause = self.proba_pause_when_paused
            else:
                probability_pause = self.proba_pause_when_running
            paused = (u < probability_pause)

            if paused:
                # Pause: Add a zero-filled event tensor paired with the LAST frame
                # Note: We re-fetch the previous item index to get dimensions, then zero it
                item = self.dataset.__getitem__(j + k, seed)
                item['events'].fill_(0.0)
                
                # Copy frame/flow from the previous step in the sequence to simulate pause
                # (The sensor didn't move, so image is same, flow is zero)
                prev_item = sequence[-1]
                if 'frame' in prev_item:
                    item['frame'] = prev_item['frame'].clone()
                if 'flow' in item:
                    item['flow'].fill_(0.0)
                
                sequence.append(item)
            else:
                # Normal: Append the next item
                k += 1
                item = self.dataset.__getitem__(j + k, seed)
                sequence.append(item)

            # Add noise (applied per item)
            if self.noise_kwargs:
                item['events'] = add_noise_to_voxel(item['events'], **self.noise_kwargs) # (V*T, H, W)

        # 2. Apply Sequence-level Augmentations (In-place on list)
        if self.hot_pixel_kwargs:
            add_hot_pixels_to_sequence_(sequence, **self.hot_pixel_kwargs)

        if self.normalize_image:
            normalize_image_sequence_(sequence, key='frame')

        # 3. STACKING OPTIMIZATION
        # Instead of returning a List of Dicts, we stack them into a Dict of Tensors.
        # This drastically reduces shared memory overhead in the DataLoader.
        
        stacked_item = {}
        first_item = sequence[0]

        # Stack the heavy tensors
        # Resulting Shape: (Sequence_Length, ...)
        tensor_keys = ['events', 'frame', 'flow']
        for key in tensor_keys:
            if key in first_item and first_item[key] is not None:
                stacked_item[key] = torch.stack([it[key] for it in sequence], dim=0)

        # Stack timestamps
        if 'timestamp' in first_item:
            # Check if timestamp is a tensor or float
            if torch.is_tensor(first_item['timestamp']):
                stacked_item['timestamp'] = torch.stack([it['timestamp'] for it in sequence])
            else:
                stacked_item['timestamp'] = torch.tensor([it['timestamp'] for it in sequence], dtype=torch.float64)

        # Copy metadata (Scalar values) from the first item (assuming constant across sequence)
        metadata_keys = ['data_source_idx', 'dt', 'num_views', 'use_lf']
        for key in metadata_keys:
            if key in first_item:
                stacked_item[key] = first_item[key]

        return stacked_item