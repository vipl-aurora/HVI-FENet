"""Train HVI-FENet with paired data and resumable training state."""
import json
import math
import random
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from torchvision.transforms import ToPILImage
from tqdm import tqdm

from checkpoints import (MODEL_FLAGS, model_from_checkpoint, read_checkpoint,
                         restore_rng, save_checkpoint)
from data import data as datasets
from data.catalog import DATASETS
from data.options import option
from data.util import evaluation_targets
from eval import eval as evaluate
from loss.losses import L1Loss, SSIM, EdgeLoss, PerceptualLoss
from measure import metrics
from net.HVIFENet import HVIFENet


def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scheduler(optimizer, opt):
    """Absolute epoch schedule, identical before and after resuming."""
    if not opt.cos_restart and not opt.cos_restart_cyclic:
        raise ValueError('Enable cos_restart or cos_restart_cyclic')
    warmup = min(opt.warmup_epochs, max(0, opt.nEpochs - 1)) if opt.start_warmup else 0
    if warmup < 0:
        raise ValueError('warmup_epochs must be nonnegative')
    first_period = max(1, opt.nEpochs // 4 - warmup)
    remaining = max(1, opt.nEpochs - warmup)

    def multiplier(epoch):
        if warmup and epoch < warmup:
            # Give the first epoch a nonzero learning rate.
            return (epoch + 1) / warmup
        position = max(0, epoch - warmup)
        floor = 1e-7
        period = remaining
        if opt.cos_restart_cyclic and first_period < remaining:
            if position < first_period:
                period, floor = first_period, 2e-4
            else:
                position -= first_period
                period = remaining - first_period
        position = min(position, period)
        value = floor + (opt.lr - floor) * 0.5 * (1 + math.cos(math.pi * position / period))
        return value / opt.lr

    return optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def load_datasets(opt):
    factories = {
        'lol_v1': datasets.get_lol_training_set,
        'lolv2_real': datasets.get_lol_v2_training_set,
        'lolv2_syn': datasets.get_lol_v2_syn_training_set,
        'lol_blur': datasets.get_training_set_blur,
        'SID': datasets.get_SID_training_set,
        'SICE_mix': datasets.get_SICE_training_set,
        'SICE_grad': datasets.get_SICE_training_set,
        'fivek': datasets.get_fivek_training_set,
    }
    training_key = 'SICE' if opt.dataset.startswith('SICE') else opt.dataset
    train_root = getattr(opt, 'data_train_' + training_key)
    train_set = factories[opt.dataset](train_root, size=opt.cropSize)
    test_set = datasets.get_eval_set(getattr(opt, 'data_val_' + opt.dataset))
    train_loader = DataLoader(train_set, batch_size=opt.batchSize, shuffle=opt.shuffle,
                              num_workers=opt.threads)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=opt.threads)
    print(f'Dataset {opt.dataset}: {len(train_set)} training pairs, {len(test_set)} validation images')
    return train_loader, test_loader


def init_loss(opt, device):
    losses = {
        'l1': L1Loss(opt.L1_weight), 'ssim': SSIM(weight=opt.D_weight),
        'edge': EdgeLoss(opt.E_weight), 'i_l1': L1Loss(),
        'i_ssim': SSIM(), 'i_edge': EdgeLoss(),
    }
    if opt.P_weight > 0:
        # RGB predictions are already in [0,1]. Legacy HVI composite loss uses
        # a separate range normalization because H/V can be negative.
        losses['perceptual'] = PerceptualLoss(
            {'conv1_2': 1, 'conv2_2': 1, 'conv3_4': 1, 'conv4_4': 1},
            range_norm=False, criterion='mse')
    return {name: module.to(device) for name, module in losses.items()}


def compute_loss(model, prediction, target, losses, opt):
    def composite(left, right, hvi=False):
        value = sum(losses[key](left, right) for key in ('l1', 'ssim', 'edge'))
        if 'perceptual' in losses:
            if hvi:
                left, right = (left + 1) / 2, (right + 1) / 2
            value = value + opt.P_weight * losses['perceptual'](left, right)[0]
        return value
    prediction_hvi, target_hvi = model.HVIT(prediction), model.HVIT(target)
    if opt.use_component_loss:
        pred_i, target_i = prediction_hvi[:, 2:3], target_hvi[:, 2:3]
        intensity = sum(losses[key](pred_i, target_i) for key in ('i_l1', 'i_ssim', 'i_edge'))
        chromatic = (target_i * (prediction_hvi[:, :2] - target_hvi[:, :2])).abs().mean(dim=(0, 2, 3)).sum()
        hvi_loss = intensity + opt.beta * chromatic
    else:
        hvi_loss = composite(prediction_hvi, target_hvi, hvi=True)
    return composite(prediction, target) + opt.HVI_weight * hvi_loss


def train_epoch(model, loader, optimizer, losses, opt, device, epoch, sample_dir):
    model.train()
    total = 0.0
    samples = 0
    for low, high, *_ in tqdm(loader, desc=f'Epoch {epoch}/{opt.nEpochs}'):
        low, high = low.to(device), high.to(device)
        if opt.gamma:
            low = low ** (random.randint(opt.start_gamma, opt.end_gamma) / 100.0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autograd.set_detect_anomaly(opt.grad_detect):
            output = model(low)
            loss = compute_loss(model, output, high, losses, opt)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss in epoch {epoch}')
            loss.backward()
        if opt.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip_norm)
        optimizer.step()
        count = low.shape[0]
        total += loss.item() * count
        samples += count
    sample_dir.mkdir(parents=True, exist_ok=True)
    ToPILImage()(output[0].detach().clamp(0, 1).cpu()).save(sample_dir / 'test.png')
    ToPILImage()(high[0].detach().clamp(0, 1).cpu()).save(sample_dir / 'gt.png')
    return total / samples


def write_history(path, opt, history):
    document = {'config': vars(opt), 'history': history}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    opt = option().parse_args()
    if opt.nEpochs <= 0 or opt.snapshots <= 0 or opt.batchSize <= 0 or opt.lr <= 0:
        raise ValueError('nEpochs, snapshots, batchSize and lr must be positive')
    if opt.cropSize <= 0 or opt.cropSize % 8:
        raise ValueError('cropSize must be a positive multiple of 8')
    if opt.threads < 0 or opt.start_gamma <= 0 or opt.end_gamma < opt.start_gamma:
        raise ValueError('Invalid workers or gamma range')
    device = torch.device(opt.device or ('cuda' if opt.gpu_mode else 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu or repair the NVIDIA driver')
    if opt.resume and opt.start_epoch:
        raise ValueError('Use either --resume or --start_epoch')
    if opt.init_checkpoint and (opt.resume or opt.start_epoch):
        raise ValueError('init_checkpoint cannot be combined with resume/start_epoch')
    if opt.start_epoch:
        opt.resume = str(Path(opt.checkpoint_dir or 'weights/train') / f'epoch_{opt.start_epoch}.pth')
    checkpoint = read_checkpoint(opt.resume) if opt.resume else None
    if checkpoint is not None and 'optimizer' not in checkpoint:
        raise ValueError('Legacy weights lack optimizer/scheduler/RNG state. Use --init_checkpoint to start a new run.')
    seed_torch(opt.seed)
    if checkpoint is not None:
        saved = checkpoint['train_config']
        schedule_keys = ('nEpochs', 'lr', 'cos_restart', 'cos_restart_cyclic', 'start_warmup', 'warmup_epochs')
        for key in schedule_keys:
            if getattr(opt, key) != saved[key]:
                raise ValueError(f'Resume requires original --{key} {saved[key]} (requested {getattr(opt, key)})')
        # Restore the original optimization objective and augmentation settings.
        for key in (*MODEL_FLAGS, 'use_component_loss', 'HVI_weight', 'L1_weight',
                    'D_weight', 'E_weight', 'P_weight', 'beta', 'gamma', 'start_gamma',
                    'end_gamma', 'grad_clip', 'grad_clip_norm', 'batchSize', 'cropSize',
                    'shuffle', 'seed', 'dataset'):
            setattr(opt, key, saved[key])
        model, model_config = model_from_checkpoint(checkpoint, device)
    elif opt.init_checkpoint:
        initial = read_checkpoint(opt.init_checkpoint)
        overrides = ({'use_illumination_guidance': opt.use_illumination_guidance}
                     if 'model_config' not in initial else None)
        model, model_config = model_from_checkpoint(initial, device, overrides)
        for key in MODEL_FLAGS:
            setattr(opt, key, model_config[key])
    else:
        model_config = {key: getattr(opt, key) for key in MODEL_FLAGS}
        model = HVIFENet(**model_config).to(device)
    igfe_mode = ('with guidance' if model.use_illumination_guidance else 'without guidance') if model.use_igfe else 'disabled'
    print(f'IGFE: {igfe_mode}; MSE module: {model.use_mse}; '
          f'component loss: {opt.use_component_loss}; '
          f'trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    scheduler = make_scheduler(optimizer, opt)
    train_loader, test_loader = load_datasets(opt)
    target_map = evaluation_targets(getattr(opt, 'data_val_' + opt.dataset),
                                    getattr(opt, 'data_valgt_' + opt.dataset),
                                    allow_extra_targets=opt.dataset.startswith('SICE'))
    losses = init_loss(opt, device)
    start_epoch = 0
    history = []
    best_psnr = -float('inf')
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        history = checkpoint.get('history', [])
        best_psnr = checkpoint.get('best_psnr', best_psnr)
        restore_rng(checkpoint['rng'])
    if start_epoch >= opt.nEpochs:
        raise ValueError(f'Checkpoint already reached target epoch {opt.nEpochs}')
    run_name = f'{opt.dataset}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    checkpoint_dir = Path(opt.checkpoint_dir or (Path(opt.resume).parent if opt.resume else Path('weights/train') / run_name))
    result_dir = Path(opt.val_folder or (checkpoint.get('train_config', {}).get('val_folder') if checkpoint else None)
                      or Path('results') / checkpoint_dir.name)
    if not opt.resume and checkpoint_dir.exists() and any(checkpoint_dir.glob('*.pth')):
        raise FileExistsError(f'Checkpoint directory already contains a run: {checkpoint_dir}; choose a new --checkpoint_dir')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    opt.checkpoint_dir, opt.val_folder = str(checkpoint_dir), str(result_dir)
    print(f'Device: {device}; checkpoints: {checkpoint_dir}; results: {result_dir}')
    for epoch in range(start_epoch + 1, opt.nEpochs + 1):
        learning_rate = optimizer.param_groups[0]['lr']
        loss = train_epoch(model, train_loader, optimizer, losses, opt, device, epoch, result_dir / 'training')
        scheduler.step()
        record = {'epoch': epoch, 'loss': loss, 'lr': learning_rate}
        is_best = False
        if epoch % opt.snapshots == 0 or epoch == opt.nEpochs:
            output_dir = result_dir / 'validation' / f'epoch_{epoch}'
            evaluate(model, test_loader, None, output_dir)
            scores = metrics(output_dir, getattr(opt, 'data_valgt_' + opt.dataset),
                             device=device, compute_lpips=not opt.skip_lpips, target_map=target_map)
            record.update(psnr=scores[0], ssim=scores[1],
                          lpips=scores[2] if math.isfinite(scores[2]) else None)
            is_best = scores[0] > best_psnr
            best_psnr = max(best_psnr, scores[0])
            print('PSNR: {:.4f} | SSIM: {:.4f} | LPIPS: {:.4f}'.format(*scores))
        history.append(record)
        write_history(result_dir / 'metrics.json', opt, history)
        def save(path):
            save_checkpoint(path, model, model_config, optimizer, scheduler, epoch,
                            vars(opt), history, best_psnr)
        save(checkpoint_dir / 'latest.pth')
        if 'psnr' in record:
            save(checkpoint_dir / f'epoch_{epoch}.pth')
        if is_best:
            save(checkpoint_dir / 'best.pth')
        print(f'Epoch {epoch}: loss={loss:.6f}, lr={learning_rate:.7g}')


if __name__ == '__main__':
    main()
