from pathlib import Path
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def is_image_file(filename):
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS


def load_img(filepath):
    with Image.open(filepath) as img:
        return ImageOps.exif_transpose(img).convert('RGB')


def image_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'Image directory not found: {directory}')
    paths = sorted(p for p in directory.rglob('*')
                   if p.is_file() and is_image_file(p.name)
                   and not any(part.startswith('.') or part == '__MACOSX'
                               for part in p.relative_to(directory).parts))
    if not paths:
        raise ValueError(f'No images found in {directory}')
    return paths


def image_index(directory):
    """Match by relative path without extension, never by directory order."""
    directory = Path(directory)
    result = {}
    for path in image_files(directory):
        key = path.relative_to(directory).with_suffix('').as_posix()
        if key in result:
            raise ValueError(f'Duplicate image identity {key!r} in {directory}')
        result[key] = path
    return result


def paired_files(input_dir, target_dir, allow_extra_targets=False):
    inputs, targets = image_index(input_dir), image_index(target_dir)
    missing, extra = inputs.keys() - targets.keys(), targets.keys() - inputs.keys()
    if missing or (extra and not allow_extra_targets):
        raise ValueError(f'Unpaired images: {input_dir} vs {target_dir}; '
                         f'missing targets={sorted(missing)[:5]}, '
                         f'extra targets={sorted(extra)[:5]}')
    return [(inputs[key], targets[key]) for key in sorted(inputs)]


def evaluation_targets(input_dir, target_dir, allow_extra_targets=False):
    root = Path(input_dir)
    return {source.relative_to(root).with_suffix('').as_posix(): target
            for source, target in paired_files(root, target_dir, allow_extra_targets)}
