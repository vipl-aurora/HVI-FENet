# HVI-FENet: Illumination-Guided Frequency Enhancement for Low-Light Image Enhancement

HVI-FENet uses intensity features to guide frequency-domain enhancement of chromatic features in the HVI color space and refines them with a multi-scale decoder.

## Installation

Run the commands from the repository root. This setup uses Python 3.9 and the CUDA 11.7 build of PyTorch.

```bash
conda create -n hvi-fenet python=3.9 -y
conda activate hvi-fenet
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install "numpy<2" -r requirements.txt
```

For a different CUDA setup, select a matching PyTorch and torchvision build. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)

The first run may download VGG19 weights for the perceptual training loss and AlexNet weights for LPIPS.

## Data Preparation

| Dataset | Download |
| --- | --- |
| LOLv1 | [Google Drive](https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view) · [Baidu Pan](https://pan.baidu.com/s/1ABMrDjBTeHIJGlOFIeP1IQ) (code `acp3`) |
| LOLv2 (Real and Synthetic) | [OneDrive](https://1drv.ms/u/c/2985db836826d183/EYPRJmiD24UggCmCAQAAAAABEbg62rx0FG21FwLQq0jzLg?e=Im12UA) · [Baidu Pan](https://pan.baidu.com/s/17KTa-6GUUW22Q49D5DhhWw?pwd=yixu) |
| SICE (including Grad and Mix) | [OneDrive](https://1drv.ms/u/s!AoPRJmiD24UphAlaTIekdMLwLZnA?e=WxrfOa) · [Baidu Pan](https://pan.baidu.com/s/13ghnpTBfDli3mAzE3vnwHg?pwd=yixu) |
| Sony-Total-Dark (SID RGB) | [OneDrive](https://1drv.ms/u/s!AoPRJmiD24UphAie9l0DuMN20PB7?e=Zc5DcA) · [Baidu Pan](https://pan.baidu.com/s/1mpbwVscbAfQJtkrrzBzJng?pwd=yixu) |
| DICM, LIME, MEF, NPE, and VV (unpaired) | [Google Drive (BIMEF)](https://drive.google.com/drive/folders/0B_FjaR958nw_djVQanJqeEhUM1k?usp=sharing) · [OneDrive](https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv) |

Use `yixu` when prompted for an access code on the HVI-CIDNet mirrors. [HVI-CIDNet dataset links](https://github.com/Fediory/HVI-CIDNet#data-preparation)

Extract the archives under `datasets/` at the repository root. If an unpaired archive contains a `data/` wrapper, move its dataset folder directly under `datasets/`.

```text
datasets/
├── LOLdataset/                 # LOLv1
│   ├── our485/
│   │   ├── low/
│   │   └── high/
│   └── eval15/
│       ├── low/
│       └── high/
├── LOLv2/
│   ├── Real_captured/
│   │   ├── Train/
│   │   │   ├── Low/
│   │   │   └── Normal/
│   │   └── Test/
│   │       ├── Low/
│   │       └── Normal/
│   └── Synthetic/
│       ├── Train/
│       │   ├── Low/
│       │   └── Normal/
│       └── Test/
│           ├── Low/
│           └── Normal/
├── SICE/
│   ├── Dataset/
│   │   ├── train/              # One subfolder per scene
│   │   ├── label/              # Training targets
│   │   └── eval/
│   │       ├── test/           # Validation inputs
│   │       └── target/         # Validation targets
│   ├── SICE_Grad/
│   ├── SICE_Mix/
│   └── SICE_Reshape/           # Grad and Mix test targets
├── Sony_total_dark/
│   ├── train/
│   │   ├── short/
│   │   └── long/
│   ├── eval/
│   │   ├── short/
│   │   └── long/
│   └── test/
│       ├── short/
│       └── long/
├── DICM/
├── LIME/
├── MEF/
├── NPE/
└── VV/
```

For scripted downloads and local archive import, see the [dataset guide](datasets/SOURCES.md).

## Training

```bash
python train.py --dataset lol_v1 --device cuda:0 --nEpochs 1500 --checkpoint_dir weights/lolv1
```

The checkpoint with the highest validation PSNR is saved to `weights/lolv1/best.pth`. Validation images and metrics are saved under `results/lolv1/`. To resume an interrupted run, add `--resume weights/lolv1/latest.pth` and keep the original epoch count and learning-rate schedule settings.

## Testing

Generate enhanced images and compute PSNR, SSIM, and LPIPS on LOLv1.

```bash
python eval.py --dataset lol_v1 --checkpoint weights/lolv1/best.pth --output_dir output/lolv1
python measure.py --dataset lol_v1 --input_dir output/lolv1
```

For inference on your own images, provide an input directory.

```bash
python infer.py --checkpoint weights/lolv1/best.pth --input_dir path/to/images --output_dir output/custom
```

## Acknowledgments

HVI-FENet builds on the HVI color transformation and dual-branch backbone introduced by HVI-CIDNet. [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet)

We thank the authors of HVI-CIDNet for their open-source contributions.
