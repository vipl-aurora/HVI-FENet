from pathlib import Path
import json
from PIL import Image
from data.paired import PairedDataset
from data.util import image_files, image_index


def sid_pairs(data_dir):
    """Each short exposure maps to its scene's single long exposure."""
    root = Path(data_dir)
    targets = image_index(root / 'long')
    pairs = []
    for source in image_files(root / 'short'):
        relative = source.relative_to(root / 'short')
        exact = targets.get(relative.with_suffix('').as_posix())
        if exact is not None:
            pairs.append((source, exact))
            continue
        candidates = image_files(root / 'long' / relative.parent)
        if len(candidates) != 1:
            raise ValueError(f'SID scene must have one unambiguous target: {source}')
        pairs.append((source, candidates[0]))
    return pairs


class LOLBlurDatasetFromFolder(PairedDataset):
    def __init__(self, data_dir, transform=None):
        root = Path(data_dir)
        super().__init__(root / 'low_blur', root / 'high_sharp_scaled', transform)


class SIDDatasetFromFolder(PairedDataset):
    def __init__(self, data_dir, transform=None):
        super().__init__(pairs=sid_pairs(data_dir), transform=transform)


class SICEDatasetFromFolder(PairedDataset):
    def __init__(self, data_dir, transform=None):
        root = Path(data_dir)
        self.root = root
        self.rotations = json.loads(Path(__file__).with_name('sice_corrections.json').read_text())
        labels = image_index(root.parent / 'label')
        pairs = []
        for source in image_files(root):
            scene = source.relative_to(root).parts[0]
            if scene not in labels:
                raise ValueError(f'Missing SICE target for scene {scene}: {source}')
            pairs.append((source, labels[scene]))
        super().__init__(pairs=pairs, transform=transform)

    def input_rotation(self, source):
        scene = Path(source).relative_to(self.root).parts[0]
        return self.rotations.get(scene, 0)

    def load_pair(self, source, target):
        low, high = super().load_pair(source, target)
        rotation = self.input_rotation(source)
        # The published RGB package has seven scenes with absent orientation
        # metadata. Apply only audited corrections, and only to mismatched pairs.
        if low.size != high.size and rotation:
            method = Image.Transpose.ROTATE_90 if rotation == 90 else Image.Transpose.ROTATE_270
            low = low.transpose(method)
        return low, high
