"""Validated paired images with synchronized random augmentation."""
import random
import torch
from torch.utils.data import Dataset
from data.util import load_img, paired_files


class PairedDataset(Dataset):
    def __init__(self, input_dir=None, target_dir=None, transform=None, pairs=None):
        self.pairs = paired_files(input_dir, target_dir) if pairs is None else list(pairs)
        if not self.pairs:
            raise ValueError('The paired dataset is empty')
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def load_pair(self, source, target):
        return load_img(source), load_img(target)

    def __getitem__(self, index):
        source, target = self.pairs[index]
        low, high = self.load_pair(source, target)
        if low.size != high.size:
            raise ValueError(f'Pair dimensions differ: {source} {low.size}, {target} {high.size}')
        if self.transform:
            python_state, torch_state = random.getstate(), torch.get_rng_state()
            low = self.transform(low)
            advanced_python, advanced_torch = random.getstate(), torch.get_rng_state()
            try:
                random.setstate(python_state)
                torch.set_rng_state(torch_state)
                high = self.transform(high)
            finally:
                random.setstate(advanced_python)
                torch.set_rng_state(advanced_torch)
        return low, high, str(source), str(target)
