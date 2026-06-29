import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.nn import init
from torchvision.ops import DeformConv2d
import numpy as np
from torch.nn.utils.parametrizations import spectral_norm

class BlurPool(nn.Module):
    """
    Anti-aliasing blur pooling layer.
    Applies a low-pass filter before subsampling to reduce aliasing artifacts.
    Based on "Making Convolutional Networks Shift-Invariant Again" (Zhang, 2019).
    """
    def __init__(self, channels, kernel_size=4, stride=2):
        super().__init__()
        self.channels = channels
        self.stride = stride

        # Create binomial filter kernel
        if kernel_size == 1:
            kernel = np.array([1.0])
        elif kernel_size == 2:
            kernel = np.array([1.0, 1.0])
        elif kernel_size == 3:
            kernel = np.array([1.0, 2.0, 1.0])
        elif kernel_size == 4:
            kernel = np.array([1.0, 3.0, 3.0, 1.0])
        elif kernel_size == 5:
            kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
        elif kernel_size == 6:
            kernel = np.array([1.0, 5.0, 10.0, 10.0, 5.0, 1.0])
        elif kernel_size == 7:
            kernel = np.array([1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0])
        else:
            raise ValueError(f"BlurPool kernel_size must be 1-7, got {kernel_size}")

        # Create 2D kernel from 1D kernel
        kernel = kernel[:, None] * kernel[None, :]
        kernel = kernel / kernel.sum()
        kernel = torch.from_numpy(kernel).float()

        # Expand for depthwise conv: (out_channels, in_channels/groups, kH, kW)
        kernel = kernel.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
        self.register_buffer('kernel', kernel)

        self.pad = (kernel_size - 1) // 2

    def forward(self, x):
        # Depthwise convolution with blur kernel
        x = f.pad(x, (self.pad, self.pad, self.pad, self.pad), mode='reflect')
        x = f.conv2d(x, self.kernel, stride=self.stride, groups=self.channels)
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, activation='relu', norm=None, dropout_prob=None,
                 BN_momentum=0.1):
        super(ConvLayer, self).__init__()

        bias = False if norm == 'BN' else True
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        if activation is not None:
            self.activation = getattr(torch, activation)
        else:
            self.activation = None

        self.norm = norm
        
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob is not None else None
        
        if norm == 'BN':
            self.norm_layer = nn.BatchNorm2d(out_channels, momentum=BN_momentum)
        elif norm == 'IN':
            self.norm_layer = nn.InstanceNorm2d(out_channels, track_running_stats=True)

    def forward(self, x):
        out = self.conv2d(x)

        if self.norm in ['BN', 'IN']:
            out = self.norm_layer(out)
            
        if self.dropout is not None:
            out = self.dropout(out)

        if self.activation is not None:
            out = self.activation(out)

        return out


class TransposedConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, activation='relu', norm=None):
        super(TransposedConvLayer, self).__init__()

        bias = False if norm == 'BN' else True
        self.transposed_conv2d = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=2, padding=padding, output_padding=1, bias=bias)

        if activation is not None:
            self.activation = getattr(torch, activation)
        else:
            self.activation = None

        self.norm = norm
        if norm == 'BN':
            self.norm_layer = nn.BatchNorm2d(out_channels)
        elif norm == 'IN':
            self.norm_layer = nn.InstanceNorm2d(out_channels, track_running_stats=True)

    def forward(self, x):
        out = self.transposed_conv2d(x)

        if self.norm in ['BN', 'IN']:
            out = self.norm_layer(out)

        if self.activation is not None:
            out = self.activation(out)

        return out


class UpsampleConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, activation='relu', norm=None):
        super(UpsampleConvLayer, self).__init__()

        bias = False if norm == 'BN' else True
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

        if activation is not None:
            self.activation = getattr(torch, activation)
        else:
            self.activation = None

        self.norm = norm
        if norm == 'BN':
            self.norm_layer = nn.BatchNorm2d(out_channels)
        elif norm == 'IN':
            self.norm_layer = nn.InstanceNorm2d(out_channels, track_running_stats=True)

    def forward(self, x):
        x_upsampled = f.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.conv2d(x_upsampled)

        if self.norm in ['BN', 'IN']:
            out = self.norm_layer(out)

        if self.activation is not None:
            out = self.activation(out)

        return out


class RecurrentConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0,
                 recurrent_block_type='convlstm', activation='relu', norm=None, BN_momentum=0.1, dropout_prob=None,
                 use_blur=False, blur_kernel_size=4, use_spectral_norm=False):
        super(RecurrentConvLayer, self).__init__()

        assert(recurrent_block_type in ['convlstm', 'convgru'])
        self.recurrent_block_type = recurrent_block_type
        self.use_blur = use_blur and stride > 1

        if self.recurrent_block_type == 'convlstm':
            RecurrentBlock = ConvLSTM
        else:
            RecurrentBlock = ConvGRU

        if self.use_blur:
            # Use stride=1 conv followed by BlurPool for anti-aliased downsampling
            self.conv = ConvLayer(in_channels, out_channels, kernel_size, stride=1, padding=padding,
                                  activation=activation, norm=norm, BN_momentum=BN_momentum, dropout_prob=dropout_prob)
            self.blur_pool = BlurPool(out_channels, kernel_size=blur_kernel_size, stride=stride)
            print(f"Using BlurPool with kernel_size={blur_kernel_size} for anti-aliased downsampling")
        else:
            self.conv = ConvLayer(in_channels, out_channels, kernel_size, stride, padding, activation, norm,
                                  BN_momentum=BN_momentum, dropout_prob=dropout_prob)
            self.blur_pool = None

        self.recurrent_block = RecurrentBlock(input_size=out_channels, hidden_size=out_channels, kernel_size=3)
        
        # Apply Spectral Normalization to the recurrent block's internal convolution
        if use_spectral_norm:
            self._apply_spectral_norm()

    def _apply_spectral_norm(self):
        """
        Navigates into the recurrent block to wrap its convolutional weights.
        This assumes ConvLSTM/ConvGRU has a submodule named 'conv' or 'weight_ih'/'weight_hh'.
        """
        for name, module in self.recurrent_block.named_modules():
            if isinstance(module, nn.Conv2d):
                # Standard PyTorch SN wrapper
                spectral_norm(module)
                print(f"Applied Spectral Norm to {self.recurrent_block_type} submodule: {name}")

    def forward(self, x, prev_state):
        x = self.conv(x)
        if self.blur_pool is not None:
            x = self.blur_pool(x)
        state = self.recurrent_block(x, prev_state)
        x = state[0] if self.recurrent_block_type == 'convlstm' else state
        return x, state


class DownsampleRecurrentConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, recurrent_block_type='convlstm', padding=0, activation='relu'):
        super(DownsampleRecurrentConvLayer, self).__init__()

        self.activation = getattr(torch, activation)

        assert(recurrent_block_type in ['convlstm', 'convgru'])
        self.recurrent_block_type = recurrent_block_type
        if self.recurrent_block_type == 'convlstm':
            RecurrentBlock = ConvLSTM
        else:
            RecurrentBlock = ConvGRU
        self.recurrent_block = RecurrentBlock(input_size=in_channels, hidden_size=out_channels, kernel_size=kernel_size)

    def forward(self, x, prev_state):
        state = self.recurrent_block(x, prev_state)
        x = state[0] if self.recurrent_block_type == 'convlstm' else state
        x = f.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
        return self.activation(x), state


# Residual block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, norm=None,
                 BN_momentum=0.1, dropout_prob=None):
        super(ResidualBlock, self).__init__()
        bias = False if norm == 'BN' else True
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=bias)
        self.norm = norm
        self.dropout = nn.Dropout2d(p=dropout_prob) if dropout_prob is not None else None
        if norm == 'BN':
            self.bn1 = nn.BatchNorm2d(out_channels, momentum=BN_momentum)
            self.bn2 = nn.BatchNorm2d(out_channels, momentum=BN_momentum)
        elif norm == 'IN':
            self.bn1 = nn.InstanceNorm2d(out_channels)
            self.bn2 = nn.InstanceNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        if self.norm in ['BN', 'IN']:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.norm in ['BN', 'IN']:
            out = self.bn2(out)

        if self.downsample:
            residual = self.downsample(x)
            
        if self.dropout is not None:
            out = self.dropout(out)

        out += residual
        
        
        out = self.relu(out)
        return out


class ConvLSTM(nn.Module):
    """Adapted from: https://github.com/Atcold/pytorch-CortexNet/blob/master/model/ConvLSTMCell.py """

    def __init__(self, input_size, hidden_size, kernel_size):
        super(ConvLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        pad = kernel_size // 2

        # cache a tensor filled with zeros to avoid reallocating memory at each inference step if --no-recurrent is enabled
        self.zero_tensors = {}

        self.Gates = nn.Conv2d(input_size + hidden_size, 4 * hidden_size, kernel_size, padding=pad)

    def forward(self, input_, prev_state=None):

        # get batch and spatial sizes
        batch_size = input_.data.size()[0]
        spatial_size = input_.data.size()[2:]

        # generate empty prev_state, if None is provided
        if prev_state is None:

            # create the zero tensor if it has not been created already
            state_size = tuple([batch_size, self.hidden_size] + list(spatial_size))
            if state_size not in self.zero_tensors:
                # allocate a tensor with size `spatial_size`, filled with zero (if it has not been allocated already)
                self.zero_tensors[state_size] = (
                    torch.zeros(state_size, dtype=input_.dtype).to(input_.device),
                    torch.zeros(state_size, dtype=input_.dtype).to(input_.device)
                )

            prev_state = self.zero_tensors[tuple(state_size)]

        prev_hidden, prev_cell = prev_state

        # data size is [batch, channel, height, width]
        stacked_inputs = torch.cat((input_, prev_hidden), 1)
        gates = self.Gates(stacked_inputs)

        # chunk across channel dimension
        in_gate, remember_gate, out_gate, cell_gate = gates.chunk(4, 1)

        # apply sigmoid non linearity
        in_gate = torch.sigmoid(in_gate)
        remember_gate = torch.sigmoid(remember_gate)
        out_gate = torch.sigmoid(out_gate)

        # apply tanh non linearity
        cell_gate = torch.tanh(cell_gate)

        # compute current cell and hidden state
        cell = (remember_gate * prev_cell) + (in_gate * cell_gate)
        hidden = out_gate * torch.tanh(cell)

        return hidden, cell


class ConvGRU(nn.Module):
    """
    Generate a convolutional GRU cell
    Adapted from: https://github.com/jacobkimmel/pytorch_convgru/blob/master/convgru.py
    """

    def __init__(self, input_size, hidden_size, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.reset_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=padding)
        self.update_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=padding)
        self.out_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=padding)

        init.orthogonal_(self.reset_gate.weight)
        init.orthogonal_(self.update_gate.weight)
        init.orthogonal_(self.out_gate.weight)
        init.constant_(self.reset_gate.bias, 0.)
        init.constant_(self.update_gate.bias, 0.)
        init.constant_(self.out_gate.bias, 0.)

    def forward(self, input_, prev_state):

        # get batch and spatial sizes
        batch_size = input_.data.size()[0]
        spatial_size = input_.data.size()[2:]

        # generate empty prev_state, if None is provided
        if prev_state is None:
            state_size = [batch_size, self.hidden_size] + list(spatial_size)
            prev_state = torch.zeros(state_size, dtype=input_.dtype).to(input_.device)

        # data size is [batch, channel, height, width]
        stacked_inputs = torch.cat([input_, prev_state], dim=1)
        update = torch.sigmoid(self.update_gate(stacked_inputs))
        reset = torch.sigmoid(self.reset_gate(stacked_inputs))
        out_inputs = torch.tanh(self.out_gate(torch.cat([input_, prev_state * reset], dim=1)))
        new_state = prev_state * (1 - update) + out_inputs * update

        return new_state


class RecurrentResidualLayer(nn.Module):
    def __init__(self, in_channels, out_channels,
                 recurrent_block_type='convlstm', norm=None, BN_momentum=0.1):
        super(RecurrentResidualLayer, self).__init__()

        assert(recurrent_block_type in ['convlstm', 'convgru'])
        self.recurrent_block_type = recurrent_block_type
        if self.recurrent_block_type == 'convlstm':
            RecurrentBlock = ConvLSTM
        else:
            RecurrentBlock = ConvGRU
        self.conv = ResidualBlock(in_channels=in_channels,
                                  out_channels=out_channels,
                                  norm=norm,
                                  BN_momentum=BN_momentum)
        self.recurrent_block = RecurrentBlock(input_size=out_channels,
                                              hidden_size=out_channels,
                                              kernel_size=3)

    def forward(self, x, prev_state):
        x = self.conv(x)
        state = self.recurrent_block(x, prev_state)
        x = state[0] if self.recurrent_block_type == 'convlstm' else state
        return x, state


class MultiViewAttentionHead(nn.Module):
    """
    Multi-view attention fusion head for light field data.

    Processes each view with a shared encoder, then fuses them using learned
    spatial attention weights.

    Args:
        num_views: Number of light field views (default: 9)
        bins_per_view: Number of time bins per view
        out_channels: Output feature channels
        kernel_size: Kernel size for convolutions
        attention_hidden: Hidden channels for attention network
    """
    def __init__(self, num_views, bins_per_view, out_channels, kernel_size=5,
                 attention_hidden=None):
        super().__init__()
        self.num_views = num_views
        self.bins_per_view = bins_per_view
        self.out_channels = out_channels

        if attention_hidden is None:
            attention_hidden = out_channels

        padding = kernel_size // 2

        # Shared encoder for all views (matches head architecture in UNet)
        self.shared_encoder = ConvLayer(bins_per_view, out_channels,
                                        kernel_size=kernel_size, stride=1,
                                        padding=padding)

        # Attention network: takes encoded features from all views and produces
        # per-view, spatially-varying attention weights
        self.attention_net = nn.Sequential(
            nn.Conv2d(num_views * out_channels, attention_hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(attention_hidden, num_views, kernel_size=1)
        )

    def forward(self, x):
        """
        Args:
            x: (N, num_views * bins_per_view, H, W)
        Returns:
            fused: (N, out_channels, H, W)
        """
        N, C, H, W = x.shape

        # Split into views: (N, num_views, bins_per_view, H, W)
        views = x.view(N, self.num_views, self.bins_per_view, H, W)

        # Encode each view with shared weights
        encoded_list = []
        for i in range(self.num_views):
            view_i = views[:, i]  # (N, bins_per_view, H, W)
            encoded_i = self.shared_encoder(view_i)  # (N, out_channels, H, W)
            encoded_list.append(encoded_i)

        # Stack encoded views: (N, num_views, out_channels, H, W)
        encoded = torch.stack(encoded_list, dim=1)

        # Concatenate for attention computation: (N, num_views * out_channels, H, W)
        encoded_concat = encoded.view(N, self.num_views * self.out_channels, H, W)

        # Compute attention weights: (N, num_views, H, W)
        attn_logits = self.attention_net(encoded_concat)
        attn_weights = f.softmax(attn_logits, dim=1)  # Softmax over views

        # Expand for broadcasting: (N, num_views, 1, H, W)
        attn_weights = attn_weights.unsqueeze(2)

        # Weighted sum: (N, out_channels, H, W)
        fused = (encoded * attn_weights).sum(dim=1)

        return fused


class SpatialTransformerHead(nn.Module):
    """
    Spatial Transformer fusion head for light field data.

    Picks the middle view as reference. For each other view, a localization
    network estimates a 2x3 affine transform directly from the raw event bins,
    warps the source view in frame space, then all aligned views are stacked
    and fused with a ConvLayer.

    Args:
        num_views: Number of light field views
        bins_per_view: Number of time bins per view
        out_channels: Output feature channels
        kernel_size: Kernel size for the fusion conv
    """
    def __init__(self, num_views, bins_per_view, out_channels, kernel_size=5):
        super().__init__()
        self.num_views = num_views
        self.bins_per_view = bins_per_view
        self.ref_idx = num_views // 2  # middle view as reference

        # Localization network: operates on raw (ref, src) bins
        # Input: (N, 2 * bins_per_view, H, W) -> 6 affine params
        # Uses strided convolutions + AdaptiveAvgPool2d(4) to preserve spatial info
        self.loc_conv = nn.Sequential(
            nn.Conv2d(2 * bins_per_view, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.loc_fc = nn.Sequential(
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 6),
        )

        # Initialize to identity transform
        self.loc_fc[-1].weight.data.zero_()
        self.loc_fc[-1].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

        # Fusion conv: (N, num_views * bins_per_view, H, W) -> (N, out_channels, H, W)
        padding = kernel_size // 2
        self.fusion = ConvLayer(num_views * bins_per_view, out_channels,
                                kernel_size=kernel_size, stride=1,
                                padding=padding)

    def forward(self, x):
        """
        Args:
            x: (N, num_views * bins_per_view, H, W)
        Returns:
            fused: (N, out_channels, H, W)
        """
        N, C, H, W = x.shape
        views = x.view(N, self.num_views, self.bins_per_view, H, W)

        ref = views[:, self.ref_idx]  # (N, bins_per_view, H, W)

        aligned = []
        for i in range(self.num_views):
            if i == self.ref_idx:
                aligned.append(ref)
            else:
                src = views[:, i]  # (N, bins_per_view, H, W)
                pair = torch.cat([ref, src], dim=1)  # (N, 2*bins_per_view, H, W)
                xs = self.loc_conv(pair)
                theta = self.loc_fc(xs.view(N, -1)).view(N, 2, 3)
                grid = f.affine_grid(theta, src.size(), align_corners=False)
                warped = f.grid_sample(src, grid, align_corners=False)
                aligned.append(warped)

        # Stack aligned views: (N, num_views * bins_per_view, H, W)
        fused_input = torch.cat(aligned, dim=1)
        return self.fusion(fused_input)


class DeformableConvLayer(nn.Module):
    """
    Deformable Convolution Layer with optional modulation (DCNv2).

    Args:
        use_modulation: If False (default), uses DCNv1 (offsets only).
                        If True, uses DCNv2 (offsets + modulation mask).
        deformable_groups: Number of offset groups. Channels are split into this
                           many groups, each sharing the same spatial offsets.
                           For light field data (V, T, H, W) -> (V*T, H, W),
                           set to V to share offsets within each view.
        conv_groups: Number of convolution weight groups (standard grouped conv).
                     Set to 1 for full channel mixing, or same as deformable_groups
                     to also separate weight filters per group. Default: 1.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, activation='relu', norm=None, deformable_groups=1,
                 conv_groups=1, use_modulation=False):
        super().__init__()
        self.use_modulation = use_modulation

        # Offset channels: 2 (x,y) per kernel position per group
        offset_channels = 2 * kernel_size * kernel_size * deformable_groups

        if use_modulation:
            # DCNv2: also predict modulation mask (1 per kernel position per group)
            mask_channels = kernel_size * kernel_size * deformable_groups
            total_channels = offset_channels + mask_channels
        else:
            total_channels = offset_channels

        self.offset_conv = nn.Conv2d(in_channels, total_channels,
                                      kernel_size=kernel_size, stride=stride,
                                      padding=padding)
        # Zero-init for stable training start
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        bias = False if norm == 'BN' else True
        # conv_groups: controls weight grouping (standard grouped conv)
        # deformable_groups: controls offset sharing (via offset tensor shape)
        self.deform_conv = DeformConv2d(in_channels, out_channels, kernel_size,
                                         stride=stride, padding=padding,
                                         groups=conv_groups, bias=bias)

        self.activation = getattr(torch, activation) if activation else None
        self.norm = norm
        if norm == 'BN':
            self.norm_layer = nn.BatchNorm2d(out_channels)
        elif norm == 'IN':
            self.norm_layer = nn.InstanceNorm2d(out_channels, track_running_stats=True)

        self.offset_channels = offset_channels

    def forward(self, x):
        out = self.offset_conv(x)

        if self.use_modulation:
            offset = out[:, :self.offset_channels, :, :]
            mask = torch.sigmoid(out[:, self.offset_channels:, :, :])
            out = self.deform_conv(x, offset, mask)
        else:
            out = self.deform_conv(x, out)

        if self.norm in ['BN', 'IN']:
            out = self.norm_layer(out)
        if self.activation is not None:
            out = self.activation(out)
        return out


class MultiTimeBinAttentionHead(nn.Module):
    """
    Multi-time-bin attention fusion head for light field data.

    Processes each time bin across all views with a shared encoder, then fuses
    time bins using learned temporal attention.

    This is the inverse of MultiViewAttentionHead:
    - MultiViewAttentionHead: process all time bins per view, then fuse views
    - MultiTimeBinAttentionHead: process all views per time bin, then fuse time bins

    Architecture:
        Input: (N, num_views * T_bins, H, W)
        -> Reshape: (N, T_bins, num_views, H, W)
        -> For each time bin t:
            - Encode all views with shared_encoder: (N, num_views, H, W) -> (N, C, H, W)
        -> Stack all T_bin features: (N, T_bins, C, H, W)
        -> Temporal attention: softmax over time bins -> (N, C, H, W)

    Args:
        num_views: Number of light field views (default: 9)
        T_bins: Number of time bins per view (default: 5)
        out_channels: Output feature channels
        kernel_size: Kernel size for convolutions
        attention_hidden: Hidden channels for attention network
    """
    def __init__(self, num_views, T_bins, out_channels, kernel_size=5,
                 attention_hidden=None):
        super().__init__()
        self.num_views = num_views
        self.T_bins = T_bins
        self.out_channels = out_channels

        if attention_hidden is None:
            attention_hidden = out_channels

        padding = kernel_size // 2

        # Shared encoder for all views at each time bin
        # Takes all views as input channels (num_views, H, W) -> (out_channels, H, W)
        self.shared_view_encoder = ConvLayer(num_views, out_channels,
                                              kernel_size=kernel_size, stride=1,
                                              padding=padding)

        # Time attention network: takes fused features from all time bins
        # and produces per-timebin, spatially-varying attention weights
        self.time_attention_net = nn.Sequential(
            nn.Conv2d(T_bins * out_channels, attention_hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(attention_hidden, T_bins, kernel_size=1)
        )

    def forward(self, x):
        """
        Args:
            x: (N, num_views * T_bins, H, W) - input with views interleaved with time bins
        Returns:
            fused: (N, out_channels, H, W)
        """
        N, C, H, W = x.shape

        # Reshape: (N, num_views, T_bins, H, W)
        # Input is organized as [view0_t0, view0_t1, ..., view0_tT, view1_t0, ...]
        views_timebins = x.view(N, self.num_views, self.T_bins, H, W)

        # Permute to (N, T_bins, num_views, H, W) for time-bin-first processing
        timebins_views = views_timebins.permute(0, 2, 1, 3, 4)

        # Process each time bin
        timebin_features = []
        for t in range(self.T_bins):
            # Extract views at time bin t: (N, num_views, H, W)
            views_at_t = timebins_views[:, t]  # (N, num_views, H, W)

            # Encode all views together with shared encoder: (N, num_views, H, W) -> (N, out_channels, H, W)
            encoded_t = self.shared_view_encoder(views_at_t)
            timebin_features.append(encoded_t)

        # Stack time bin features: (N, T_bins, out_channels, H, W)
        stacked = torch.stack(timebin_features, dim=1)

        # Concatenate for time attention computation: (N, T_bins * out_channels, H, W)
        stacked_concat = stacked.view(N, self.T_bins * self.out_channels, H, W)

        # Compute time attention weights: (N, T_bins, H, W)
        time_attn_logits = self.time_attention_net(stacked_concat)
        time_attn_weights = f.softmax(time_attn_logits, dim=1)  # Softmax over time bins

        # Expand for broadcasting: (N, T_bins, 1, H, W)
        time_attn_weights = time_attn_weights.unsqueeze(2)

        # Weighted sum over time bins: (N, out_channels, H, W)
        output = (stacked * time_attn_weights).sum(dim=1)

        return output
