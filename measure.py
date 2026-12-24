import os
import torch
import glob
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse



def ssim(prediction, target):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5] 
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(target, ref):
    '''
    calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    psnr = 10.0 * np.log10(255.0 * 255.0 / (np.mean(np.square(diff)) + 1e-8))
    return psnr

@torch.no_grad()
def metrics(im_dir, label_dir, use_GT_mean=False, device=None, compute_lpips=True,
            target_map=None):
    from pathlib import Path
    from data.util import image_index, load_img
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    source = Path(im_dir)
    if source.is_dir():
        predictions = image_index(source)
    else:
        paths = sorted(Path(p) for p in glob.glob(str(im_dir), recursive=True) if Path(p).is_file())
        if not paths:
            raise ValueError(f'No evaluation images match: {im_dir}')
        predictions = {}
        for path in paths:
            if path.stem in predictions:
                raise ValueError(f'Ambiguous image stem: {path.stem}; pass a directory instead')
            predictions[path.stem] = path
    if target_map is None:
        targets = image_index(label_dir)
    else:
        targets = target_map
    missing = predictions.keys() - targets.keys()
    if missing:
        raise ValueError(f'Missing evaluation targets: {sorted(missing)[:5]}')
    if predictions.keys() != targets.keys():
        raise ValueError('Prediction/target sets differ; use an empty output directory for each run')
    loss_fn = None
    if compute_lpips:
        import lpips
        loss_fn = lpips.LPIPS(net='alex').to(device).eval()
    totals = np.zeros(3, dtype=np.float64)
    for key, path in tqdm(sorted(predictions.items()), desc='Metrics'):
        restored = np.asarray(load_img(path))
        target = np.asarray(load_img(targets[key]))
        if restored.shape != target.shape:
            raise ValueError(f'Evaluation dimensions differ for {key}: {restored.shape} vs {target.shape}')
        if min(target.shape[:2]) < 11:
            raise ValueError('SSIM requires image dimensions of at least 11 pixels')
        if use_GT_mean:
            mean_restored = cv2.cvtColor(restored, cv2.COLOR_RGB2GRAY).mean()
            mean_target = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY).mean()
            if mean_restored <= 0:
                raise ValueError(f'Cannot apply GT mean correction to an all-black prediction: {key}')
            restored = np.clip(restored.astype(np.float32) * mean_target / mean_restored, 0, 255)
        totals[0] += calculate_psnr(restored, target)
        totals[1] += calculate_ssim(restored, target)
        if loss_fn is not None:
            import lpips
            left = lpips.im2tensor(restored).to(device)
            right = lpips.im2tensor(target).to(device)
            totals[2] += loss_fn(left, right).item()
    scores = totals / len(predictions)
    if loss_fn is None:
        scores[2] = float('nan')
    return tuple(float(value) for value in scores)


def main():
    from pathlib import Path
    from data.catalog import DATASETS, UNPAIRED, evaluation_paths
    from data.util import image_files
    parser = argparse.ArgumentParser(description='PSNR/SSIM/LPIPS or unpaired NIQE')
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument('--dataset', choices=list(DATASETS) + list(UNPAIRED))
    for flag, dataset in [('lol', 'lol_v1'), ('lol_v2_real', 'lolv2_real'),
                          ('lol_v2_syn', 'lolv2_syn'), ('SICE_grad', 'SICE_grad'),
                          ('SICE_mix', 'SICE_mix'), ('fivek', 'fivek'),
                          ('SID', 'SID'), ('lol_blur', 'lol_blur')]:
        selectors.add_argument('--' + flag, dest='dataset', action='store_const', const=dataset)
    parser.add_argument('--input_dir', type=Path)
    parser.add_argument('--target_dir', type=Path)
    parser.add_argument('--data_root', default='datasets')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--device', default=None)
    parser.add_argument('--skip_lpips', action='store_true')
    parser.add_argument('--use_GT_mean', action='store_true')
    parser.add_argument('--niqe', action='store_true', help='Compute NIQE without paired targets')
    args = parser.parse_args()
    name, targets = None, args.target_dir
    if args.dataset:
        name, _, default_target = evaluation_paths(args.dataset, args.data_root, args.split)
        targets = targets or default_target
    source = args.input_dir or (Path('output') / name if name else None)
    if source is None:
        parser.error('Specify --dataset or --input_dir')
    if args.niqe or args.dataset in UNPAIRED:
        from loss.niqe_utils import calculate_niqe
        scores = [calculate_niqe(cv2.imread(str(path))) for path in image_files(source)]
        if not np.isfinite(scores).all():
            raise ValueError('NIQE produced non-finite scores; check image sizes and content')
        print(f'NIQE: {np.mean(scores):.4f}')
        return
    if targets is None:
        parser.error('Paired evaluation requires --target_dir or a paired --dataset')
    target_map = None
    if args.dataset and args.dataset.startswith('SICE') and args.split == 'val':
        from data.util import evaluation_targets
        low_root = evaluation_paths(args.dataset, args.data_root, args.split)[1]
        target_map = evaluation_targets(low_root, targets, allow_extra_targets=True)
    if args.dataset == 'SID' and args.split == 'test':
        from data.SICE_blur_SID import sid_pairs
        low_root = evaluation_paths('SID', args.data_root, args.split)[1]
        pairs = sid_pairs(low_root.parent)
        target_map = {low.relative_to(low_root).with_suffix('').as_posix(): high for low, high in pairs}
    values = metrics(source, targets, args.use_GT_mean, args.device,
                     not args.skip_lpips, target_map=target_map)
    print('PSNR: {:.4f} dB | SSIM: {:.4f} | LPIPS: {:.4f}'.format(*values))


if __name__ == '__main__':
    main()
