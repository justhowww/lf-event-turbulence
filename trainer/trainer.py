import collections
import numpy as np
import torch
import gc
import os as _os
import resource as _resource
import matplotlib


def _log_mem(tag):
    """Print RSS + CUDA memory. Called at OOM-suspect transitions."""
    rss_kb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss_kb / (1024 * 1024)
    try:
        with open(f"/proc/{_os.getpid()}/status") as f:
            cur_rss = next((l for l in f if l.startswith("VmRSS:")), "VmRSS: ?")
    except Exception:
        cur_rss = "VmRSS: ?"
    cuda_str = ""
    if torch.cuda.is_available():
        cuda_str = f" | CUDA alloc={torch.cuda.memory_allocated()/1e9:.2f}GB reserved={torch.cuda.memory_reserved()/1e9:.2f}GB"
    print(f"[MEM:{tag}] peak_RSS={rss_gb:.2f}GB | {cur_rss.strip()}{cuda_str}", flush=True)
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import mean_squared_error as compare_mse

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt

# local modules
from base import BaseTrainer
from utils import inf_loop, MetricTracker
from utils.myutil import mean
from utils.training_utils import select_evenly_spaced_elements
from utils.data import data_sources
from tqdm import tqdm
import wandb
import imageio
import os


class Trainer(BaseTrainer):
    """
    Trainer class
    """

    def __init__(
        self,
        model,
        loss_ftns,
        optimizer,
        config,
        data_loader,
        valid_data_loader=None,
        valid_real_data_loader=None,
        lr_scheduler=None,
        len_epoch=None,
        accelerator=None,
    ):
        super().__init__(model, loss_ftns, optimizer, config, accelerator=accelerator)
        self.config = config
        self.data_loader = data_loader
        if len_epoch is None:
            # epoch-based training
            self.len_epoch = len(self.data_loader)
        else:
            # iteration-based training
            self.data_loader = inf_loop(data_loader)
            self.len_epoch = len_epoch
        self.valid_data_loader = valid_data_loader
        if self.valid_data_loader is None:
            print(f"[Warning] valid_data_loader is None. Validation will be disabled.")
        print(
            f"length of valid_data_loader: {len(self.valid_data_loader) if self.valid_data_loader is not None else 'N/A'}"
        )
        self.valid_real_data_loader = valid_real_data_loader
        self.do_validation = (
            self.valid_data_loader is not None
            or self.valid_real_data_loader is not None
        )
        print(f"do_validation: {self.do_validation}")
        self.lr_scheduler = lr_scheduler
        self.log_step = max(len(data_loader) // 100, 1)

        # in Trainer.__init__
        mt_keys = ["loss"]
        for l in self.loss_ftns:
            mt_keys.append(l.__class__.__name__)
        self.train_metrics = MetricTracker(*mt_keys)
        val_mt_keys = mt_keys + ["psnr", "ssim"]
        self.valid_metrics = MetricTracker(*val_mt_keys)
        self.valid_real_metrics = MetricTracker(*val_mt_keys)

        self.num_previews = config["trainer"]["num_previews"]
        self.val_num_previews = config["trainer"].get(
            "val_num_previews", self.num_previews
        )
        self.val_preview_indices = (
            select_evenly_spaced_elements(
                self.val_num_previews, len(self.valid_data_loader)
            )
            if self.valid_data_loader is not None
            else []
        )
        self.val_real_preview_indices = (
            select_evenly_spaced_elements(
                self.val_num_previews, len(self.valid_real_data_loader)
            )
            if self.valid_real_data_loader is not None
            else []
        )
        self.valid_only = config["trainer"].get("valid_only", False)
        self.true_once = True  # True at init, turns False at end of _train_epoch
        self.batch_step = 0

        # W&B metrics: keep batch and epoch timelines separate (only on main process)
        if self.is_main_process and self.run is not None:
            self.run.define_metric("batch_step")
            self.run.define_metric("train/*", step_metric="batch_step")
            self.run.define_metric("epoch")
            self.run.define_metric("epoch/*", step_metric="epoch")
            self.run.define_metric("preview/*", step_metric="epoch")
            self.run.define_metric("warp_vis/*", step_metric="epoch")
            self.run.define_metric("warp_vox/*", step_metric="epoch")

    def to_device(self, item):
        events = item["events"].float().to(self.device)
        image = item["frame"].float().to(self.device)
        flow = None if item["flow"] is None else item["flow"].float().to(self.device)
        return events, image, flow

    def unwrap_model(self):
        """Get the underlying model (unwrap from DDP/accelerator if needed)."""
        if self.accelerator:
            return self.accelerator.unwrap_model(self.model)
        return self.model

    def forward_sequence(self, sequence, all_losses=False, return_debug_output=False, return_images=False):
        losses = collections.defaultdict(list)
        debug_outputs = []
        image_pairs = []  # list of (pred_np (B,H,W), gt_np (B,H,W)) per timestep
        self.unwrap_model().reset_states()
        for loss_ftn in self.loss_ftns:
            if hasattr(loss_ftn, 'reset'):
                loss_ftn.reset()
        # for i, item in enumerate(sequence):
        #     events, image, flow = self.to_device(item)
        sequence_len = sequence["events"].shape[
            1
        ]  # Dimension 1 is time (Dim 0 is Batch)
        for i in range(sequence_len):
            # Slice the batch at time step i
            item_t = {
                "events": sequence["events"][:, i],
                "frame": sequence["frame"][:, i],
                "flow": sequence["flow"][:, i] if "flow" in sequence else None,
            }
            events, image, flow = self.to_device(item_t)
            pred = self.model(events)
            if return_images:
                image_pairs.append((
                    pred["image"][:, 0].detach().cpu().numpy(),  # (B, H, W)
                    image[:, 0].detach().cpu().numpy(),          # (B, H, W)
                ))
            for loss_ftn in self.loss_ftns:
                loss_name = loss_ftn.__class__.__name__
                tmp_weight = loss_ftn.weight
                if all_losses:
                    loss_ftn.weight = 1.0
                if loss_name == "perceptual_loss":

                    losses[loss_name].append(
                        loss_ftn(pred["image"], image, normalize=True)
                    )
                if loss_name == "l2_loss":
                    losses[loss_name].append(loss_ftn(pred["image"], image))
                if loss_name == "temporal_consistency_loss":
                    result = loss_ftn(i, image, pred["image"], flow, output_images=True)
                    if result is not None:
                        l, additional_output = result
                        losses[loss_name].append(l)
                        if return_debug_output:
                            debug_outputs.append(additional_output)
                            
                if loss_name == "maximize_variance_loss":
                    losses[loss_name].append(loss_ftn(pred["image"]))
                if loss_name in ["flow_loss", "flow_l1_loss"] and flow is not None:
                    losses[loss_name].append(loss_ftn(pred["flow"], flow))
                if loss_name == "warping_flow_loss":
                    l = loss_ftn(i, image, pred["flow"])
                    if l is not None:
                        losses[loss_name].append(l)
                if loss_name == "voxel_warp_flow_loss" and flow is not None:
                    losses[loss_name].append(loss_ftn(events, pred["flow"]))
                if loss_name == "flow_perceptual_loss":
                    losses[loss_name].append(loss_ftn(pred["flow"], flow))
                if loss_name == "combined_perceptual_loss":
                    losses[loss_name].append(
                        loss_ftn(pred["image"], pred["flow"], image, flow)
                    )
                loss_ftn.weight = tmp_weight
        # idx = int(item['data_source_idx'].mode().values.item())
        losses = {f"{k}": mean(v) for k, v in losses.items()}
        losses["loss"] = sum(losses.values())

        if return_debug_output and return_images:
            return losses, debug_outputs, image_pairs
        if return_debug_output:
            return losses, debug_outputs
        if return_images:
            return losses, image_pairs
        return losses

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch

        :param epoch: Integer, current training epoch.
        :return: A log that contains average loss and metric in this epoch.
        """
        if self.valid_only:
            with torch.no_grad():
                val_log = self._valid_epoch(epoch)
                return {"val_" + k: v for k, v in val_log.items()}
        self.model.train()
        self.train_metrics.reset()
        pbar = tqdm(
            self.data_loader,
            desc=f"Training epoch {epoch}",
            disable=not self.is_main_process,
        )
        for batch_idx, sequence in enumerate(pbar):
            if batch_idx == 0 or batch_idx % 50 == 0:
                _log_mem(f"train_ep{epoch}_batch{batch_idx}")
            self.optimizer.zero_grad()
            losses = self.forward_sequence(sequence)
            loss = losses["loss"]
            self.accelerator.backward(loss)

            self.optimizer.step()

            for k, v in losses.items():
                self.train_metrics.update(k, v.item())
            self.batch_step += 1
            if self.is_main_process and self.run is not None:
                self.run.log(
                    {f"train/{k}": v.item() for k, v in losses.items()},
                    step=None,
                    commit=False,
                )
                self.run.log({"batch_step": self.batch_step})

            # if batch_idx % self.log_step == 0:
            #     msg = 'Train Epoch: {} {}'.format(epoch, self._progress(batch_idx, self.data_loader))
            #     for k, v in losses.items():
            #         msg += ' {}: {:.4f}'.format(k[:4], v.item())

            if (
                self.is_main_process
                and batch_idx < self.num_previews
                and (epoch - 1) % self.save_period == 0
            ):
                with torch.no_grad():
                    self.preview(sequence, epoch, tag_prefix=f"train_{batch_idx}")
                    # Visualize temporal consistency debug outputs
                    result = self.forward_sequence(sequence, return_debug_output=True)
                    if isinstance(result, tuple):
                        _, debug_outputs = result
                        if debug_outputs:
                            self.visualize_temporal_consistency(
                                debug_outputs, epoch, tag_prefix=f"train_{batch_idx}"
                            )

            if batch_idx == self.len_epoch:
                break
        val_log = {}
        _log_mem(f"end_train_epoch{epoch}")
        if self.do_validation and epoch % 1 == 0:
            if self.is_main_process:
                print(f"Validating epoch {epoch}")
            _log_mem(f"before_valid_epoch{epoch}")
            with torch.no_grad():
                val_result = self._valid_epoch(epoch)
            _log_mem(f"after_valid_epoch{epoch}")
            val_log = {"val_" + k: v for k, v in val_result.items()}
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        self.true_once = False
        if self.is_main_process and self.run is not None:
            self.train_metrics.log(
                self.run, step_key="epoch", step_value=epoch, prefix="epoch/train"
            )
        return {**self.train_metrics.result(), **val_log}

    def _valid_epoch(self, epoch):
        self.model.eval()
        self.valid_metrics.reset()
        self.valid_real_metrics.reset()
        val_preview_count = 0
        val_real_preview_count = 0

        # Validate on synthetic data
        if self.valid_data_loader is not None:
            for batch_idx, sequence in enumerate(self.valid_data_loader):
                # Log size of the loaded sequence — primary OOM suspect
                try:
                    ev = sequence["events"]
                    fr = sequence["frame"]
                    fl = sequence.get("flow", None)
                    ev_gb = ev.element_size() * ev.nelement() / 1e9
                    fr_gb = fr.element_size() * fr.nelement() / 1e9
                    fl_gb = (fl.element_size() * fl.nelement() / 1e9) if (fl is not None and torch.is_tensor(fl)) else 0.0
                    print(f"[VAL_LOAD] batch={batch_idx} events={tuple(ev.shape)} ({ev_gb:.2f}GB) "
                          f"frame={tuple(fr.shape)} ({fr_gb:.2f}GB) flow={fl_gb:.2f}GB total={ev_gb+fr_gb+fl_gb:.2f}GB",
                          flush=True)
                except Exception as _e:
                    print(f"[VAL_LOAD] batch={batch_idx} introspection_error={_e}", flush=True)
                _log_mem(f"val_batch{batch_idx}_loaded")

                needs_preview = (
                    batch_idx in self.val_preview_indices
                    and (epoch - 1) % self.save_period == 0
                )

                # Compute losses and collect image pairs for SSIM/PSNR
                losses, image_pairs = self.forward_sequence(sequence, all_losses=True, return_images=True)
                _log_mem(f"val_batch{batch_idx}_after_forward")

                for k, v in losses.items():
                    self.valid_metrics.update(k, v.item())

                psnrs, ssims = [], []
                for pred_batch, gt_batch in image_pairs:
                    for b in range(pred_batch.shape[0]):
                        pred_f = np.clip(pred_batch[b].astype(np.float32), 0.0, 1.0)
                        gt_f = np.clip(gt_batch[b].astype(np.float32), 0.0, 1.0)
                        mse_val = compare_mse(gt_f, pred_f)
                        psnrs.append(10.0 * np.log10(1.0 / mse_val) if mse_val > 0 else float("inf"))
                        ssims.append(compare_ssim(
                            gt_f, pred_f,
                            data_range=1.0, gaussian_weights=True,
                            sigma=1.5, use_sample_covariance=False,
                        ))
                if psnrs:
                    self.valid_metrics.update("psnr", float(np.mean(psnrs)))
                    self.valid_metrics.update("ssim", float(np.mean(ssims)))

                del losses, image_pairs

                if self.is_main_process and needs_preview:
                    self.preview(sequence, epoch, tag_prefix=f"val_{val_preview_count}")
                    val_preview_count += 1
                    del sequence
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    del sequence

        # Validate on real data (optional)
        if self.valid_real_data_loader is not None:
            for batch_idx, sequence in enumerate(self.valid_real_data_loader):
                needs_preview = (
                    batch_idx in self.val_real_preview_indices
                    and (epoch - 1) % self.save_period == 0
                )

                # Compute losses and collect image pairs for SSIM/PSNR
                losses, image_pairs = self.forward_sequence(sequence, all_losses=True, return_images=True)

                for k, v in losses.items():
                    self.valid_real_metrics.update(k, v.item())

                psnrs, ssims = [], []
                for pred_batch, gt_batch in image_pairs:
                    for b in range(pred_batch.shape[0]):
                        pred_f = np.clip(pred_batch[b].astype(np.float32), 0.0, 1.0)
                        gt_f = np.clip(gt_batch[b].astype(np.float32), 0.0, 1.0)
                        mse_val = compare_mse(gt_f, pred_f)
                        psnrs.append(10.0 * np.log10(1.0 / mse_val) if mse_val > 0 else float("inf"))
                        ssims.append(compare_ssim(
                            gt_f, pred_f,
                            data_range=1.0, gaussian_weights=True,
                            sigma=1.5, use_sample_covariance=False,
                        ))
                if psnrs:
                    self.valid_real_metrics.update("psnr", float(np.mean(psnrs)))
                    self.valid_real_metrics.update("ssim", float(np.mean(ssims)))

                del losses, image_pairs

                if self.is_main_process and needs_preview:
                    self.preview(
                        sequence, epoch, tag_prefix=f"val_real_{val_real_preview_count}"
                    )
                    val_real_preview_count += 1
                    del sequence
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    del sequence

        if self.is_main_process and self.run is not None:
            if self.valid_data_loader is not None:
                self.valid_metrics.log(
                    self.run, step_key="epoch", step_value=epoch, prefix="epoch/val_syn"
                )
            if self.valid_real_data_loader is not None:
                self.valid_real_metrics.log(
                    self.run,
                    step_key="epoch",
                    step_value=epoch,
                    prefix="epoch/val_real",
                )

        # Final cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self.valid_metrics.result()

    def _progress(self, batch_idx, data_loader):
        base = "[{}/{} ({:.0f}%)]"
        if hasattr(data_loader, "n_samples"):
            current = batch_idx * data_loader.batch_size
            total = data_loader.n_samples
        else:
            current = batch_idx
            total = len(data_loader)
        return base.format(current, total, 100.0 * current / total)

    def preview(self, sequence, epoch, tag_prefix=""):
        """
        Memory-Optimized Preview with chunked processing
        """
        print(f"Making preview {tag_prefix}")

        wandb_dir = (
            self.run.dir
            if hasattr(self.run, "dir") and self.run.dir
            else os.environ.get("WANDB_DIR", "/tmp")
        )
        os.makedirs(wandb_dir, exist_ok=True)
        fps = 20

        paths = {
            "events": os.path.join(
                wandb_dir, f"temp_{tag_prefix}_events_ep{epoch}.mp4"
            ),
            "pred": os.path.join(wandb_dir, f"temp_{tag_prefix}_pred_ep{epoch}.mp4"),
            "gt": os.path.join(wandb_dir, f"temp_{tag_prefix}_gt_ep{epoch}.mp4"),
        }

        # Create video writers instead of accumulating frames
        try:
            writers = {
                "events": imageio.get_writer(
                    paths["events"], fps=fps, codec="libx264", quality=8
                ),
                "pred": imageio.get_writer(
                    paths["pred"], fps=fps, codec="libx264", quality=8
                ),
                "gt": imageio.get_writer(
                    paths["gt"], fps=fps, codec="libx264", quality=8
                ),
            }

            self.unwrap_model().reset_states()

            # for item in sequence:

            # item = {k: v[0:1, ...] for k, v in item.items()}
            # events, image, flow = self.to_device(item)

            sequence_len = sequence["events"].shape[
                1
            ]  # Dimension 1 is time (Dim 0 is Batch)
            for i in range(sequence_len):
                # Slice the batch at time step i
                item_t = {
                    "events": sequence["events"][:, i],
                    "frame": sequence["frame"][:, i],
                    "flow": sequence["flow"][:, i] if "flow" in sequence else None,
                }
                events, image, flow = self.to_device(item_t)
                pred = self.model(events)

                # --- Process Events ---
                _, _, h, w = events.shape
                num_views = sequence.get("num_views", 1)
                if torch.is_tensor(num_views):
                    # Take the first element of the batch and convert to standard python number
                    num_views = int(num_views[0].item()) 
                else:
                    num_views = int(num_views)
                view_idx = num_views // 2  # Use center view
                view = (
                    events[0]
                    .view(num_views, -1, h, w)
                    .sum(dim=1)[view_idx if num_views > 1 else 0]
                )

                lf_events = torch.zeros(
                    (3, h, w), device=events.device, dtype=events.dtype
                )
                lf_events[0, :, :] = torch.clamp(view, min=0.0)
                lf_events[2, :, :] = torch.clamp(-view, min=0.0)

                ev_np = lf_events.detach().cpu().numpy().transpose(1, 2, 0)
                ev_np = (np.clip(ev_np, 0.0, 1.0) * 255).astype(np.uint8)

                # --- Process Pred & GT ---
                pred_img = pred["image"][0, 0].detach().cpu().numpy()
                gt_img = image[0, 0].detach().cpu().numpy()

                pred_np = np.repeat(pred_img[:, :, np.newaxis], 3, axis=2)
                pred_np = (np.clip(pred_np, 0.0, 1.0) * 255).astype(np.uint8)

                gt_np = np.repeat(gt_img[:, :, np.newaxis], 3, axis=2)
                gt_np = (np.clip(gt_np, 0.0, 1.0) * 255).astype(np.uint8)

                # Write frames directly to video (no accumulation!)
                writers["events"].append_data(ev_np)
                writers["pred"].append_data(pred_np)
                writers["gt"].append_data(gt_np)

                # Clean up frame data immediately
                del events, image, pred, lf_events, view
                del ev_np, pred_np, gt_np, pred_img, gt_img

            # Close writers
            for writer in writers.values():
                writer.close()

            # Log to wandb
            log_dict = {
                f"preview/{tag_prefix}/events": wandb.Video(
                    paths["events"], format="mp4", fps=fps
                ),
                f"preview/{tag_prefix}/pred": wandb.Video(
                    paths["pred"], format="mp4", fps=fps
                ),
                f"preview/{tag_prefix}/gt": wandb.Video(
                    paths["gt"], format="mp4", fps=fps
                ),
            }
            self.run.log(log_dict)

        except Exception as e:
            print(f"Error creating preview videos: {e}")
        finally:
            # Cleanup files
            for p in paths.values():
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except (IOError, OSError):
                        pass

            # Force cleanup
            gc.collect()

    def visualize_temporal_consistency(self, debug_outputs, epoch, tag_prefix=""):
        """
        Visualize temporal consistency loss debug outputs.
        Creates a comprehensive visualization showing:
        - Original frames (image0, image1)
        - Warped frames (image0_warped_to1, processed0_warped_to1)
        - Visibility mask
        - Error map
        """
        if not debug_outputs:
            return

        print(f"Creating temporal consistency visualization {tag_prefix}")

        # Take the first debug output for visualization
        debug_out = debug_outputs[0]

        # Extract tensors and move to CPU
        image0 = debug_out["image0"][0, 0].detach().cpu().numpy()
        image1 = debug_out["image1"][0, 0].detach().cpu().numpy()
        image0_warped = debug_out["image0_warped_to1"][0, 0].detach().cpu().numpy()
        processed0_warped = (
            debug_out["processed0_warped_to1"][0, 0].detach().cpu().numpy()
        )
        visibility_mask = debug_out["visibility_mask"][0, 0].detach().cpu().numpy()
        error_map = debug_out["error_map"][0, 0].detach().cpu().numpy()

        # Create a comprehensive figure with multiple subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(
            f"Temporal Consistency Visualization - {tag_prefix} - Epoch {epoch}",
            fontsize=16,
        )

        # Plot image0 (first frame)
        im0 = axes[0, 0].imshow(image0, cmap="gray", vmin=0, vmax=1)
        axes[0, 0].set_title("Image 0 (t-1)")
        axes[0, 0].axis("off")
        plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

        # Plot image1 (second frame)
        im1 = axes[0, 1].imshow(image1, cmap="gray", vmin=0, vmax=1)
        axes[0, 1].set_title("Image 1 (t)")
        axes[0, 1].axis("off")
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # Plot image0 warped to image1
        im_warp = axes[0, 2].imshow(image0_warped, cmap="gray", vmin=0, vmax=1)
        axes[0, 2].set_title("Image 0 Warped to t")
        axes[0, 2].axis("off")
        plt.colorbar(im_warp, ax=axes[0, 2], fraction=0.046, pad=0.04)

        # Plot processed0 warped to image1
        im_proc_warp = axes[1, 0].imshow(processed0_warped, cmap="gray", vmin=0, vmax=1)
        axes[1, 0].set_title("Processed 0 Warped to t")
        axes[1, 0].axis("off")
        plt.colorbar(im_proc_warp, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # Plot visibility mask
        im_vis = axes[1, 1].imshow(visibility_mask, cmap="viridis", vmin=0, vmax=1)
        axes[1, 1].set_title("Visibility Mask")
        axes[1, 1].axis("off")
        plt.colorbar(im_vis, ax=axes[1, 1], fraction=0.046, pad=0.04)

        # Plot error map
        im_err = axes[1, 2].imshow(error_map, cmap="hot", vmin=0, vmax=error_map.max())
        axes[1, 2].set_title(f"Error Map (mean: {error_map.mean():.4f})")
        axes[1, 2].axis("off")
        plt.colorbar(im_err, ax=axes[1, 2], fraction=0.046, pad=0.04)

        plt.tight_layout()

        # Save to temporary file and log to wandb
        wandb_dir = (
            self.run.dir
            if hasattr(self.run, "dir") and self.run.dir
            else os.environ.get("WANDB_DIR", "/tmp")
        )
        os.makedirs(wandb_dir, exist_ok=True)
        temp_filename = os.path.join(
            wandb_dir, f"temp_tc_vis_{tag_prefix}_ep{epoch}.png"
        )

        try:
            plt.savefig(temp_filename, dpi=150, bbox_inches="tight")
            self.run.log({f"warp_vis/{tag_prefix}": wandb.Image(temp_filename)})

            # Clean up
            if os.path.exists(temp_filename):
                os.remove(temp_filename)
        except (IOError, OSError) as e:
            print(f"Error saving temporal consistency visualization: {e}")
        finally:
            plt.close(fig)

        # # Also create a video showing temporal evolution if multiple debug outputs
        # if len(debug_outputs) > 1:
        #     self._visualize_temporal_consistency_video(debug_outputs, epoch, tag_prefix)

    def _visualize_temporal_consistency_video(
        self, debug_outputs, epoch, tag_prefix=""
    ):
        """
        Create video showing temporal consistency outputs over time.
        """
        frames = []

        for debug_out in debug_outputs:
            # Create figure for each timestep
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))

            # Extract tensors
            image0 = debug_out["image0"][0, 0].detach().cpu().numpy()
            image1 = debug_out["image1"][0, 0].detach().cpu().numpy()
            image0_warped = debug_out["image0_warped_to1"][0, 0].detach().cpu().numpy()
            processed0_warped = (
                debug_out["processed0_warped_to1"][0, 0].detach().cpu().numpy()
            )
            visibility_mask = debug_out["visibility_mask"][0, 0].detach().cpu().numpy()
            error_map = debug_out["error_map"][0, 0].detach().cpu().numpy()

            # Create visualizations
            axes[0, 0].imshow(image0, cmap="gray", vmin=0, vmax=1)
            axes[0, 0].set_title("Image 0 (t-1)")
            axes[0, 0].axis("off")

            axes[0, 1].imshow(image1, cmap="gray", vmin=0, vmax=1)
            axes[0, 1].set_title("Image 1 (t)")
            axes[0, 1].axis("off")

            axes[0, 2].imshow(image0_warped, cmap="gray", vmin=0, vmax=1)
            axes[0, 2].set_title("Image 0 Warped")
            axes[0, 2].axis("off")

            axes[1, 0].imshow(processed0_warped, cmap="gray", vmin=0, vmax=1)
            axes[1, 0].set_title("Processed 0 Warped")
            axes[1, 0].axis("off")

            axes[1, 1].imshow(visibility_mask, cmap="viridis", vmin=0, vmax=1)
            axes[1, 1].set_title("Visibility Mask")
            axes[1, 1].axis("off")

            axes[1, 2].imshow(error_map, cmap="hot")
            axes[1, 2].set_title(f"Error Map ({error_map.mean():.4f})")
            axes[1, 2].axis("off")

            plt.tight_layout()

            # Convert figure to numpy array
            fig.canvas.draw()
            frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frames.append(frame)
            plt.close(fig)

        # Save as video
        wandb_dir = (
            self.run.dir
            if hasattr(self.run, "dir") and self.run.dir
            else os.environ.get("WANDB_DIR", "/tmp")
        )
        os.makedirs(wandb_dir, exist_ok=True)
        video_filename = os.path.join(
            wandb_dir, f"temp_tc_video_{tag_prefix}_ep{epoch}.mp4"
        )

        try:
            imageio.mimwrite(video_filename, frames, fps=5, codec="libx264", quality=8)
            self.run.log(
                {
                    f"warp_vox/{tag_prefix}": wandb.Video(
                        video_filename, format="mp4", fps=5
                    )
                }
            )

            # Clean up
            if os.path.exists(video_filename):
                os.remove(video_filename)
        except (IOError, OSError, ValueError) as e:
            print(f"Error creating temporal consistency video: {e}")
            if os.path.exists(video_filename):
                try:
                    os.remove(video_filename)
                except (IOError, OSError):
                    pass

    def get_loss_ftn(self, loss_name):
        for loss_ftn in self.loss_ftns:
            if loss_ftn.__class__.__name__ == loss_name:
                return loss_ftn
        return None
