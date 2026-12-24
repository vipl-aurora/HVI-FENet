"""One real training batch per benchmark; no experiment weights are saved."""
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch
from torch.utils.data import DataLoader, Subset
from data import data as datasets
from data.catalog import DATASETS
from data.options import option
from data.util import load_img
from eval import eval as evaluate
from measure import metrics
from net.HVIFENet import HVIFENet
from train import init_loss, compute_loss, seed_torch


def main():
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:1')
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This smoke test requires an available CUDA device')
    torch.set_num_threads(2)
    opt = option().parse_args([])
    seed_torch(42)
    print('PyTorch:', torch.__version__, 'device:', device,
          torch.cuda.get_device_name(device), flush=True)
    model = HVIFENet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    losses = init_loss(opt, device)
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
    for name, factory in factories.items():
        train_root = PROJECT / 'datasets' / DATASETS[name][1]
        dataset = factory(train_root, size=256)
        low, high, *_ = dataset[0]
        low, high = low[None].to(device), high[None].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(low)
        loss = compute_loss(model, prediction, high, losses, opt)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all()
                                              for p in model.parameters() if p.grad is not None):
            raise FloatingPointError(f'Non-finite loss/gradients: {name}')
        optimizer.step()
        print(name, '256x256 forward/backward/Adam passed; loss=', float(loss), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target = root / 'target'
        target.mkdir()
        image = load_img(PROJECT / 'datasets/LOLdataset/eval15/high/111.png').resize((64, 64))
        image.save(target / '111.png')
        print('CUDA PSNR/SSIM/LPIPS identity:', metrics(target, target, device=device), flush=True)
        source = datasets.get_eval_set(PROJECT / 'datasets/LOLdataset/eval15/low')
        loader = DataLoader(Subset(source, [0]), batch_size=1, num_workers=0)
        evaluate(model, loader, None, root / 'enhanced')
        print('CUDA full-size validation image passed:', next((root / 'enhanced').glob('*.png')).name, flush=True)
    print('Peak CUDA memory:', round(torch.cuda.max_memory_allocated(device) / 2**20), 'MiB', flush=True)


if __name__ == '__main__':
    main()
