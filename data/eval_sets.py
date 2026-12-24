from pathlib import Path
from torch.utils.data import Dataset
from data.util import load_img, image_index


class DatasetFromFolderEval(Dataset):
    def __init__(self, data_dir, transform=None):
        self.root = Path(data_dir)
        self.data_filenames = list(image_index(self.root).values())
        self.transform = transform

    def __getitem__(self, index):
        path = self.data_filenames[index]
        image = load_img(path)
        width, height = image.size
        if self.transform:
            image = self.transform(image)
        return image, path.relative_to(self.root).as_posix(), height, width

    def __len__(self):
        return len(self.data_filenames)


class SICEDatasetFromFolderEval(DatasetFromFolderEval):
    pass
