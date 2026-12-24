"""Run a newly trained HVI-FENet checkpoint on an image directory."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from checkpoints import read_checkpoint, model_from_checkpoint, add_model_arguments, MODEL_FLAGS
from data.util import image_index, load_img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    add_model_arguments(parser)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _ = model_from_checkpoint(
        read_checkpoint(args.checkpoint), device,
        {key: getattr(args, key) for key in MODEL_FLAGS})
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = list(image_index(args.input_dir).values())

    with torch.inference_mode():
        for path in paths:
            image = np.asarray(load_img(path), dtype=np.float32) / 255.0
            height, width = image.shape[:2]
            tensor = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
            pad_h = (-height) % 8
            pad_w = (-width) % 8
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode='replicate')
            output = model(tensor).clamp(0, 1)[0, :, :height, :width]
            result = (output.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            destination = args.output_dir / path.relative_to(args.input_dir).with_suffix('.png')
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(destination)
            print(path.name)


if __name__ == '__main__':
    main()
