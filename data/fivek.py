from pathlib import Path
from data.paired import PairedDataset


class FiveKDatasetFromFolder(PairedDataset):
    def __init__(self, data_dir, transform=None):
        root = Path(data_dir)
        super().__init__(root / 'input', root / 'target', transform)
