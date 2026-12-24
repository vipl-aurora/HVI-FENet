"""Generate lossless enhanced images with the same defaults as infer.py."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import ToPILImage
from tqdm import tqdm
from checkpoints import read_checkpoint, model_from_checkpoint, add_model_arguments, MODEL_FLAGS
from data.catalog import DATASETS, UNPAIRED, evaluation_paths
from data.data import get_eval_set


def eval(model, testing_data_loader, model_path, output_folder, norm_size=True,
         LOL=False, v2=False, unpaired=False, alpha=1.0, gamma=1.0, alpha_s=1.0):
    """Legacy call signature is retained; dataset flags do not enable corrections.

    Corrections must be requested explicitly using alpha/alpha_s/gamma.
    Training mode and transform settings are restored even if evaluation fails.
    """
    if alpha is None or alpha_s is None or min(alpha, alpha_s, gamma) <= 0:
        raise ValueError('alpha, alpha_s and gamma must be positive numbers')
    device = next(model.parameters()).device
    if model_path is not None:
        from checkpoints import state_dict_of
        model.load_state_dict(state_dict_of(read_checkpoint(model_path, device)))
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    saved = (model.trans.gated, model.trans.gated2, model.trans.alpha, model.trans.alpha_s)
    names = set()
    try:
        model.eval()
        model.trans.gated = alpha_s != 1.0
        model.trans.alpha_s = alpha_s
        model.trans.gated2 = alpha != 1.0
        model.trans.alpha = alpha
        with torch.inference_mode():
            for batch in tqdm(testing_data_loader, desc='Evaluation'):
                image, batch_names = batch[:2]
                height = int(batch[2][0]) if len(batch) > 2 else image.shape[-2]
                width = int(batch[3][0]) if len(batch) > 3 else image.shape[-1]
                image = image.to(device)
                pad_h, pad_w = (-image.shape[-2]) % 8, (-image.shape[-1]) % 8
                image = F.pad(image, (0, pad_w, 0, pad_h), mode='replicate')
                output = model(image ** gamma).clamp(0, 1)[0, :, :height, :width]
                relative = Path(batch_names[0]).with_suffix('.png')
                destination = folder / relative
                if relative.is_absolute() or '..' in relative.parts or relative in names:
                    raise ValueError(f'Unsafe or duplicate output path: {relative}')
                names.add(relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Match infer.py's round-to-nearest quantization.
                ToPILImage()(output.mul(255).round().byte().cpu()).save(destination)
    finally:
        model.trans.gated, model.trans.gated2, model.trans.alpha, model.trans.alpha_s = saved
        model.train(was_training)
    return [folder / name for name in sorted(names)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selectors = parser.add_mutually_exclusive_group(required=True)
    selectors.add_argument('--dataset', choices=list(DATASETS) + list(UNPAIRED))
    for flag, dataset in [('lol', 'lol_v1'), ('lol_v2_real', 'lolv2_real'),
                          ('lol_v2_syn', 'lolv2_syn'), ('SICE_grad', 'SICE_grad'),
                          ('SICE_mix', 'SICE_mix'), ('fivek', 'fivek'),
                          ('SID', 'SID'), ('lol_blur', 'lol_blur')]:
        selectors.add_argument('--' + flag, dest='dataset', action='store_const', const=dataset)
    for dataset in UNPAIRED:
        selectors.add_argument('--' + dataset, dest='dataset', action='store_const', const=dataset)
    selectors.add_argument('--input_dir', '--custome_path', type=Path)
    parser.add_argument('--unpaired', action='store_true', help='Legacy compatibility flag')
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--data_root', default='datasets')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--alpha_s', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=1.0)
    add_model_arguments(parser)
    args = parser.parse_args()
    if args.input_dir:
        name, source = 'custom', args.input_dir
    else:
        name, source, _ = evaluation_paths(args.dataset, args.data_root, args.split)
    output = args.output_dir or Path('output') / name
    model, _ = model_from_checkpoint(read_checkpoint(args.checkpoint), args.device,
                                    {key: getattr(args, key) for key in MODEL_FLAGS})
    loader = DataLoader(get_eval_set(source), batch_size=1, shuffle=False, num_workers=args.threads)
    eval(model, loader, None, output, alpha=args.alpha, alpha_s=args.alpha_s, gamma=args.gamma)


if __name__ == '__main__':
    main()
