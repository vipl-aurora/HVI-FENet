#!/usr/bin/env python3
"""Check all benchmark splits, pair identities, dimensions and image files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data.util import image_files, paired_files


@lru_cache(maxsize=4096)
def _inspect_image(path, mtime_ns, file_size, decode):
    with Image.open(path) as image:
        size = image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size
        if decode:
            # PNG getexif() can decode the image while looking for metadata;
            # Pillow requires verify() immediately after a fresh open().
            with Image.open(path) as original:
                original.verify()
    return size


def verify_pair(source, target, decode=False, input_rotation=0):
    sizes = []
    for path in (source, target):
        path = Path(path)
        stat = path.stat()
        sizes.append(_inspect_image(str(path), stat.st_mtime_ns, stat.st_size, decode))
    if sizes[0] != sizes[1] and input_rotation in (90, 270):
        sizes[0] = sizes[0][::-1]
    if sizes[0] != sizes[1]:
        raise ValueError(f'Pair dimensions differ: {source} {sizes[0]} vs {target} {sizes[1]}')


def check_all(root, decode=False, workers=8, selected=None):
    from data.catalog import DATASETS, UNPAIRED, evaluation_paths
    from data.SICE_blur_SID import sid_pairs
    from data.data import (get_lol_training_set, get_lol_v2_training_set,
                           get_lol_v2_syn_training_set, get_training_set_blur,
                           get_SID_training_set, get_SICE_training_set,
                           get_fivek_training_set)
    factories = dict(lol_v1=get_lol_training_set, lolv2_real=get_lol_v2_training_set,
                     lolv2_syn=get_lol_v2_syn_training_set, lol_blur=get_training_set_blur,
                     SID=get_SID_training_set, SICE_mix=get_SICE_training_set,
                     SICE_grad=get_SICE_training_set, fivek=get_fivek_training_set)
    result = {}
    checked = set()
    for name, (_, training, _, _) in DATASETS.items():
        if selected is not None and name not in selected:
            continue
        for split in ('train', 'val', 'test'):
            key = f'{name}/{split}'
            try:
                input_rotation = lambda path: 0
                if split == 'train':
                    train_set = factories[name](root / training, 256)
                    pairs = train_set.pairs
                    input_rotation = getattr(train_set, 'input_rotation', input_rotation)
                else:
                    _, low, high = evaluation_paths(name, root, split)
                    pairs = (sid_pairs(low.parent) if name == 'SID' and split == 'test'
                             else paired_files(low, high, allow_extra_targets=name.startswith('SICE') and split == 'val'))
                pending = [(low, high) for low, high in pairs if (str(low), str(high)) not in checked]
                def verify(pair):
                    verify_pair(pair[0], pair[1], decode, input_rotation(pair[0]))
                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    for _ in pool.map(verify, pending):
                        pass
                checked.update((str(low), str(high)) for low, high in pending)
                result[key] = {'status': 'ready', 'pairs': len(pairs)}
                print(key, 'ready', len(pairs), flush=True)
            except Exception as error:
                result[key] = {'status': 'failed', 'error': str(error)}
                print(key, 'failed', str(error), flush=True)
    for name in UNPAIRED:
        if selected is not None and name not in selected:
            continue
        try:
            paths = image_files(root / name)
            for path in paths:
                with Image.open(path) as image:
                    if decode:
                        image.verify()
            result[name] = {'status': 'ready', 'images': len(paths)}
            print(name, 'ready', len(paths), flush=True)
        except Exception as error:
            result[name] = {'status': 'failed', 'error': str(error)}
    return result


def main():
    from data.catalog import DATASETS, UNPAIRED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT / 'datasets')
    parser.add_argument('--verify_images', action='store_true', help='Also check encoded image integrity')
    parser.add_argument('--workers', type=int, default=8, help='Parallel image verification workers')
    parser.add_argument('--datasets', nargs='+', choices=list(DATASETS) + list(UNPAIRED),
                        help='Check selected datasets and merge their records into the report')
    args = parser.parse_args()
    results = check_all(args.root, args.verify_images, args.workers, args.datasets)
    report_path = args.root / 'validation_status.json'
    report = json.loads(report_path.read_text()) if args.datasets and report_path.exists() else {}
    report.update(results)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if all(row['status'] == 'ready' for row in results.values()) else 1)


if __name__ == '__main__':
    main()
