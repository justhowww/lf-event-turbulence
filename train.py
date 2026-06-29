import argparse
import collections
import torch
import numpy as np
from accelerate import Accelerator
import data_loader.data_loaders as module_data
import model.loss as module_loss
import model.model as module_arch
from parse_config import ConfigParser
from trainer import Trainer


# fix random seeds for reproducibility
SEED = 123
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)



# ! increase open file limit
import resource

# 1. Check current limits
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
print(f"Current file limits - Soft: {soft}, Hard: {hard}")

# 2. Set new limit to the maximum allowed (Hard Limit)
# If hard limit is huge (unlimited), cap it at 65535 to be safe
new_limit = min(hard, 65535) if hard != resource.RLIM_INFINITY else 65535
resource.setrlimit(resource.RLIMIT_NOFILE, (new_limit, hard))

print(f"New file limits - Soft: {new_limit}, Hard: {hard}")

# 3. 
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

def load_model(args, checkpoint=None, config=None):
    """
    negative voxel indicates a model trained on negative voxels -.-
    """
    resume = checkpoint is not None
    if resume:
        config = checkpoint['config']
        state_dict = checkpoint['state_dict']
    try:
        model_info['num_bins'] = config['arch']['args']['unet_kwargs']['num_bins']
    except KeyError:
        model_info['num_bins'] = config['arch']['args']['num_bins']
    logger = config.get_logger('test')

    if args.legacy:
        config['arch']['type'] += '_legacy'
    # build model architecture
    model = config.init_obj('arch', module_arch)
    logger.info(model)

    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    if resume:
        model.load_state_dict(state_dict)

    # prepare model for testing
    model = model.to(device)
    model.eval()
    if args.color:
        model = ColorNet(model)
        print('Loaded ColorNet')
    return model

def main(config):
    # Initialize accelerator
    accelerator = Accelerator(split_batches=True)

    logger = config.get_logger('train')

    # setup data_loader instances
    data_loader = config.init_obj('data_loader', module_data)
    valid_data_loader = config.init_obj('valid_data_loader', module_data)

    # valid_real_data_loader is optional
    if 'valid_real_data_loader' in config.config:
        valid_real_data_loader = config.init_obj('valid_real_data_loader', module_data)
    else:
        valid_real_data_loader = None

    if accelerator.is_main_process:
        msg = f"Data loaders initialized: train={len(data_loader)}, valid={len(valid_data_loader)}"
        if valid_real_data_loader is not None:
            msg += f", valid_real={len(valid_real_data_loader)}"
        print(msg)

    # build model architecture, then print to console
    model = config.init_obj('arch', module_arch)
    if accelerator.is_main_process:
        logger.info(model)

    # init loss classes
    loss_ftns = [getattr(module_loss, loss)(**kwargs) for loss, kwargs in config['loss_ftns'].items()]

    # build optimizer, learning rate scheduler
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = config.init_obj('optimizer', torch.optim, trainable_params)
    lr_scheduler = config.init_obj('lr_scheduler', torch.optim.lr_scheduler, optimizer)

    # Prepare with accelerator (handles DDP, device placement, etc.)
    model, optimizer, data_loader, valid_data_loader, valid_real_data_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, data_loader, valid_data_loader, valid_real_data_loader, lr_scheduler
    )

    trainer = Trainer(model, loss_ftns, optimizer,
                      config=config,
                      data_loader=data_loader,
                      valid_data_loader=valid_data_loader,
                      valid_real_data_loader=valid_real_data_loader,
                      lr_scheduler=lr_scheduler,
                      accelerator=accelerator)

    trainer.train()


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')
    args.add_argument('--limited_memory', default=False, action='store_true',
                      help='prevent "too many open files" error by setting pytorch multiprocessing to "file_system".')

    # custom cli options to modify configuration from default values given in json file.
    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['--lr', '--learning_rate'], type=float, target='optimizer;args;lr'),
        CustomArgs(['--bs', '--batch_size'], type=int, target='data_loader;args;batch_size'),
        CustomArgs(['--rmb', '--reset_monitor_best'], type=bool, target='trainer;reset_monitor_best'),
        CustomArgs(['--vo', '--valid_only'], type=bool, target='trainer;valid_only'),
        # Data/output paths: override the placeholder paths in the config JSON at runtime.
        CustomArgs(['--data_file'], type=str, target='data_loader;args;data_file'),
        CustomArgs(['--valid_data_file'], type=str, target='valid_data_loader;args;data_file'),
        CustomArgs(['--valid_real_data_file'], type=str, target='valid_real_data_loader;args;data_file'),
        CustomArgs(['--save_dir'], type=str, target='trainer;save_dir')
    ]
    config = ConfigParser.from_args(args, options)

    if args.parse_args().limited_memory:
        # https://github.com/pytorch/pytorch/issues/11201#issuecomment-421146936
        import torch.multiprocessing
        torch.multiprocessing.set_sharing_strategy('file_system')

    main(config)
