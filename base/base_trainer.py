import torch
from abc import abstractmethod
from numpy import inf
import wandb
import os
import glob

class BaseTrainer:
    """
    Base class for all trainers
    """
    def __init__(self, model, loss_ftns, optimizer, config, accelerator=None):
        self.config = config
        self.accelerator = accelerator
        self.is_main_process = accelerator.is_main_process if accelerator else True

        # Model already prepared by accelerator
        if accelerator:
            self.model = model
            self.device = accelerator.device
        else:
            # Fallback for non-distributed training
            self.device, device_ids = self._prepare_device(config['n_gpu'])
            self.model = model.to(self.device)
            if len(device_ids) > 1:
                self.model = torch.nn.DataParallel(model, device_ids=device_ids)

        self.loss_ftns = loss_ftns
        self.optimizer = optimizer

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        self.monitor = cfg_trainer.get('monitor', 'off')

        # configuration to monitor model performance and save best
        if self.monitor == 'off':
            self.mnt_mode = 'off'
            self.mnt_best = 0
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()
            assert self.mnt_mode in ['min', 'max']

            self.mnt_best = inf if self.mnt_mode == 'min' else -inf
            self.early_stop = cfg_trainer.get('early_stop', inf)

        self.start_epoch = 1

        self.checkpoint_dir = os.path.join(config.save_dir, config['name'])


        if config.resume is not None:
            self._resume_checkpoint(config.resume,
                    reset_monitor_best=cfg_trainer.get('reset_monitor_best', False),
                    finetune=cfg_trainer.get('finetune', False))

        # Only initialize wandb on main process
        if self.is_main_process:
            wandb_dir = os.environ.get('WANDB_DIR', "./wandb")
            
            # Allow control via environment variable (defaults to 'online' if not set)
            # To run offline, set WANDB_MODE=offline in your shell before running
            wandb_mode = os.environ.get('WANDB_MODE', 'online')
            
            print(f"WANDB_DIR: {wandb_dir}")
            print(f"WANDB MODE: {wandb_mode}")

            self.run = wandb.init(
                project="lf-ev-turb-vid",
                config=config,
                name=config['name'],
                dir=wandb_dir,
                mode=wandb_mode  # <--- Added this line
            )
        else:
            self.run = None
            
        # log checkpoint dir to wandb
        if self.is_main_process:
            self.run.config.update({"checkpoint_dir": self.checkpoint_dir})

    @abstractmethod
    def _train_epoch(self, epoch):
        """
        Training logic for an epoch

        :param epoch: Current epoch number
        """
        raise NotImplementedError

    def add_dict(self, result, epoch):
        if not self.is_main_process or self.run is None:
            return
        for k, v in result.items():
            if v == 0:
                continue
            if '/' not in k:
                k += '_total'
            if 'val_' in k:
                k = f'{k[4:]}/valid'
            else:
                k += '/train'
        self.run.log({"epoch": epoch, "log/metrics_keys": list(result.keys())})

    def _log_msg(self, level, msg, step=None):
        if not self.is_main_process or self.run is None:
            return
        payload = {f"log/{level}": msg}
        if step is not None:
            payload["epoch"] = step
        self.run.log(payload)

    def train(self):
        """
        Full training logic
        """
        not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            result = self._train_epoch(epoch)
            self.add_dict(result, epoch)

            # save logged informations into log dict
            log = {'epoch': epoch}
            log.update(result)

            # print logged informations to the screen
            for key, value in log.items():
                self._log_msg("info", '    {:15s}: {}'.format(str(key), value), step=epoch)

            # evaluate model performance according to configured metric, save best checkpoint as model_best
            best = False
            if self.mnt_mode != 'off':
                try:
                    # check whether model performance improved or not, according to specified metric(mnt_metric)
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    self._log_msg("warning", "Warning: Metric '{}' is not found. "
                                  "Model performance monitoring is disabled.".format(self.mnt_metric), step=epoch)
                    self.mnt_mode = 'off'
                    improved = False

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    not_improved_count = 0
                    best = True
                else:
                    not_improved_count += 1

                if not_improved_count > self.early_stop:
                    self._log_msg("info", "Validation performance didn\'t improve for {} epochs. "
                                  "Training stops.".format(self.early_stop), step=epoch)
                    break

            if epoch % self.save_period == 0 or best:
                self._save_checkpoint(epoch, save_best=best)

    def _prepare_device(self, n_gpu_use):
        """
        setup GPU device if available, move model into configured device
        """
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            self._log_msg("warning", "Warning: There\'s no GPU available on this machine,"
                          "training will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            self._log_msg("warning", "Warning: The number of GPU\'s configured to use is {}, but only {} are available "
                          "on this machine.".format(n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
        list_ids = list(range(n_gpu_use))
        return device, list_ids

    def _save_checkpoint(self, epoch, save_best=False):
        """
        Saving checkpoints (only on main process)

        :param epoch: current epoch number
        :param log: logging information of the epoch
        :param save_best: if True, rename the saved checkpoint to 'model_best.pth'
        """
        if not self.is_main_process:
            return

        # Unwrap model if using accelerator
        if self.accelerator:
            model_to_save = self.accelerator.unwrap_model(self.model)
        else:
            model_to_save = self.model

        arch = type(model_to_save).__name__
        state = {
            'arch': arch,
            'epoch': epoch,
            'state_dict': model_to_save.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best,
            'config': self.config
        }
        # make directory if it doesn't exist
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Save latest checkpoint (overwrites previous latest)
        latest_path = f"{self.checkpoint_dir}/checkpoint-latest.pth"
        torch.save(state, latest_path)
        self._log_msg("info", "Saving checkpoint: {} ...".format(latest_path), step=epoch)

        # Save best checkpoint if this is the best model
        if save_best:
            best_path = f"{self.checkpoint_dir}/model_best.pth"
            torch.save(state, best_path)
            self._log_msg("info", "Saving current best: model_best.pth ...", step=epoch)

        # Clean up old epoch-based checkpoints (keep only latest and best)
        old_checkpoints = glob.glob(f"{self.checkpoint_dir}/checkpoint-epoch*.pth")
        for old_checkpoint in old_checkpoints:
            try:
                os.remove(old_checkpoint)
                self._log_msg("info", "Removed old checkpoint: {} ...".format(os.path.basename(old_checkpoint)), step=epoch)
            except OSError:
                pass

    def _resume_checkpoint(self, resume_path, reset_monitor_best=False, finetune=False):
        """
        Resume from saved checkpoints

        :param resume_path: Checkpoint path to be resumed
        :param finetune: If True, only load model weights (reset epoch and optimizer)
        """
        resume_path = str(resume_path)
        if self.is_main_process:
            print(f"Loading checkpoint: {resume_path} ...")
        checkpoint = torch.load(resume_path, map_location=self.device, weights_only=False)

        if not finetune:
            self.start_epoch = checkpoint['epoch'] + 1
            if not reset_monitor_best:
                self.mnt_best = checkpoint['monitor_best']

        # load architecture params from checkpoint.
        if checkpoint['config']['arch'] != self.config['arch']:
            print("Warning: Architecture configuration given in config file is different from that of checkpoint. ")
            # self._log_msg("warning", "Warning: Architecture configuration given in config file is different from that of "
            #               "checkpoint. This may yield an exception while state_dict is being loaded.")

        # Unwrap model if using accelerator
        if self.accelerator:
            model_to_load = self.accelerator.unwrap_model(self.model)
        else:
            model_to_load = self.model
        model_to_load.load_state_dict(checkpoint['state_dict'])

        if not finetune:
            # load optimizer state from checkpoint only when optimizer type is not changed.
            if checkpoint['config']['optimizer']['type'] != self.config['optimizer']['type']:
                print("Warning: Optimizer type given in config file is different from that of checkpoint. "
                      "Optimizer parameters not being resumed.")
                # self._log_msg("warning", "Warning: Optimizer type given in config file is different from that of checkpoint. "
                #               "Optimizer parameters not being resumed.")
            else:
                self.optimizer.load_state_dict(checkpoint['optimizer'])

        # self._log_msg("info", "Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))
        print("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))
