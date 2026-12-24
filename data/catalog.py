"""Shared training/validation/test paths for all paired benchmarks."""
from pathlib import Path

DATASETS = {
    'lol_v1': ('LOLv1', 'LOLdataset/our485', 'LOLdataset/eval15/low', 'LOLdataset/eval15/high'),
    'lolv2_real': ('LOLv2_real', 'LOLv2/Real_captured/Train', 'LOLv2/Real_captured/Test/Low', 'LOLv2/Real_captured/Test/Normal'),
    'lolv2_syn': ('LOLv2_syn', 'LOLv2/Synthetic/Train', 'LOLv2/Synthetic/Test/Low', 'LOLv2/Synthetic/Test/Normal'),
    'lol_blur': ('LOL_blur', 'LOL_blur/train', 'LOL_blur/eval/low_blur', 'LOL_blur/eval/high_sharp_scaled'),
    'SID': ('SID', 'Sony_total_dark/train', 'Sony_total_dark/eval/short', 'Sony_total_dark/eval/long'),
    'SICE_mix': ('SICE_mix', 'SICE/Dataset/train', 'SICE/Dataset/eval/test', 'SICE/Dataset/eval/target'),
    'SICE_grad': ('SICE_grad', 'SICE/Dataset/train', 'SICE/Dataset/eval/test', 'SICE/Dataset/eval/target'),
    'fivek': ('fivek', 'FiveK/train', 'FiveK/test/input', 'FiveK/test/target'),
}
UNPAIRED = ('DICM', 'LIME', 'MEF', 'NPE', 'VV')


def evaluation_paths(dataset, root='datasets', split='val'):
    root = Path(root)
    if dataset in UNPAIRED:
        return dataset, root / dataset, None
    name, _, low, high = DATASETS[dataset]
    if split == 'test' and dataset in ('SID', 'lol_blur'):
        low = low.replace('/eval/', '/test/')
        high = high.replace('/eval/', '/test/')
    if split == 'test' and dataset.startswith('SICE'):
        low = 'SICE/SICE_Mix' if dataset == 'SICE_mix' else 'SICE/SICE_Grad'
        high = 'SICE/SICE_Reshape'
    if split == 'val':
        name += '_val'
    return name, root / low, root / high
