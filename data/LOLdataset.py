from pathlib import Path
from data.paired import PairedDataset


class LOLDatasetFromFolder(PairedDataset):
    def __init__(self, data_dir, transform=None):
        root = Path(data_dir)
        super().__init__(root / 'low', root / 'high', transform)


class LOLv2DatasetFromFolder(PairedDataset):
    def __init__(self, data_dir, transform=None):
        root = Path(data_dir)
        super().__init__(root / 'Low', root / 'Normal', transform)


class LOLv2SynDatasetFromFolder(LOLv2DatasetFromFolder):
    pass
