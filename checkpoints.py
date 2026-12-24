"""Model configuration and complete, portable training checkpoints."""
from pathlib import Path
import random
import warnings
import numpy as np
import torch
from net.HVIFENet import HVIFENet

MODEL_FLAGS = ('use_igfe', 'use_illumination_guidance', 'use_mse')


def read_checkpoint(path, device='cpu'):
    # PyTorch 1.13's experimental weights_only unpickler cannot read floats
    # in optimizer states (BINFLOAT opcode). Full checkpoints require its
    # standard loader; only load trusted training checkpoints on this version.
    if int(torch.__version__.split('.')[0]) < 2:
        return torch.load(path, map_location=device)
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def state_dict_of(checkpoint):
    return checkpoint['model'] if 'model' in checkpoint else checkpoint


def model_from_checkpoint(checkpoint, device='cpu', overrides=None):
    state = state_dict_of(checkpoint)
    has_guidance = any(k.startswith(('igfe1.spatial_guidance.', 'igfe1.channel_guidance.'))
                       for k in state)
    config = checkpoint.get('model_config')
    if config is None:
        config = dict(use_igfe=any(k.startswith('igfe1.') for k in state),
                      use_mse=any(k.startswith('mse4.') for k in state),
                      use_illumination_guidance=has_guidance)
        if has_guidance:
            warnings.warn('Legacy weights have no guidance metadata; defaulting to guidance=True. '
                          'Use --use_illumination_guidance false for a legacy unguided model.')
    config = dict(config)
    config.update({k: v for k, v in (overrides or {}).items() if v is not None})
    construction_config = dict(config)
    if config['use_igfe'] and not config['use_illumination_guidance'] and has_guidance:
        # Older unguided runs registered unused guidance parameters. Preserve
        # their original parameter order so optimizer state can resume exactly.
        construction_config['use_illumination_guidance'] = True
    model = HVIFENet(**construction_config).to(device)
    model.use_illumination_guidance = config['use_illumination_guidance']
    if model.use_igfe:
        model.igfe1.use_illumination_guidance = config['use_illumination_guidance']
        model.igfe2.use_illumination_guidance = config['use_illumination_guidance']
    model.load_state_dict(state, strict=True)
    return model, config


def capture_rng():
    numpy_state = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    name, keys, position, gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])


def save_checkpoint(path, model, model_config, optimizer, scheduler, epoch,
                    train_config, history, best_psnr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'format_version': 1, 'model': model.state_dict(),
               'model_config': model_config, 'optimizer': optimizer.state_dict(),
               'scheduler': scheduler.state_dict(), 'epoch': epoch,
               'train_config': train_config, 'rng': capture_rng(),
               'history': history, 'best_psnr': best_psnr}
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def add_model_arguments(parser):
    from data.options import _str2bool
    for name in MODEL_FLAGS:
        parser.add_argument('--' + name, type=_str2bool, default=None,
                            help='Override checkpoint configuration (legacy checkpoints)')
