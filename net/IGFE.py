"""Blockwise adaptive frequency convolution with illumination guidance."""

import torch
from torch import nn
from torch.nn import functional as F


class IGFE(nn.Module):
    def __init__(self, channels: int, block_size: int = 8,
                 use_illumination_guidance: bool = True):
        super().__init__()
        self.channels = channels
        self.block_size = block_size
        self.use_illumination_guidance = use_illumination_guidance
        self.spectral_encode = nn.Conv2d(2 * channels, 2 * channels, 1)
        self.weight_mlp = nn.Sequential(
            nn.Linear(1, 32), nn.GELU(), nn.Linear(32, block_size * block_size)
        )
        self.bias_mlp = nn.Sequential(
            nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 1)
        )
        # This 3x3 convolution processes the grid of 1x1 block responses.
        self.modulation_conv = nn.Conv2d(2 * channels, 2 * channels, 3, padding=1)
        if use_illumination_guidance:
            self.spatial_guidance = nn.Sequential(
                nn.Conv2d(channels, 2 * channels, 1), nn.Sigmoid()
            )
            self.channel_guidance = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, 2 * channels, 1),
                nn.Sigmoid(),
            )
        self.spectral_decode = nn.Conv2d(2 * channels, 2 * channels, 1)
        self.scale = nn.Parameter(torch.zeros(1))

    def _position_parameters(self, height: int, width: int, device, dtype):
        bh = (height + self.block_size - 1) // self.block_size
        bw = (width + self.block_size - 1) // self.block_size
        yy = (torch.arange(bh, device=device, dtype=dtype) + 0.5) * self.block_size
        xx = (torch.arange(bw, device=device, dtype=dtype) + 0.5) * self.block_size
        yy = (yy - height / 2) / max(height / 2, 1)
        xx = (xx - width / 2) / max(width / 2, 1)
        distance = torch.sqrt(yy[:, None].square() + xx[None, :].square())
        weight = self.weight_mlp(distance.reshape(-1, 1))
        bias = self.bias_mlp(distance.reshape(-1, 1))
        return weight.reshape(bh, bw, self.block_size * self.block_size), bias.reshape(bh, bw)

    def _block_responses(self, encoded: torch.Tensor) -> torch.Tensor:
        """Dynamic valid p x p convolution: one response per block and channel."""
        batch, channels, height, width = encoded.shape
        size = self.block_size
        blocks_h = (height + size - 1) // size
        blocks_w = (width + size - 1) // size
        weight, bias = self._position_parameters(height, width, encoded.device, encoded.dtype)
        padded = F.pad(encoded, (0, blocks_w * size - width, 0, blocks_h * size - height))
        patches = F.unfold(padded, kernel_size=size, stride=size)
        patches = patches.reshape(batch, channels, size * size, blocks_h * blocks_w)
        kernel = weight.reshape(1, 1, blocks_h * blocks_w, size * size).transpose(-1, -2)
        response = (patches * kernel).sum(dim=2)
        response = response.reshape(batch, channels, blocks_h, blocks_w)
        return response + bias.reshape(1, 1, blocks_h, blocks_w)

    def forward(self, chromatic_feature: torch.Tensor,
                intensity_feature: torch.Tensor = None,
                use_illumination_guidance: bool = None) -> torch.Tensor:
        # Retain the optional forward override for existing callers. New models
        # configure the ablation at construction and need no intensity input
        # when guidance is disabled.
        guided = (self.use_illumination_guidance if use_illumination_guidance is None
                  else use_illumination_guidance)
        if guided:
            if not hasattr(self, 'spatial_guidance'):
                raise ValueError('This IGFE was constructed without illumination guidance')
            if intensity_feature is None:
                raise ValueError('Guided IGFE requires intensity features')
        height, width = chromatic_feature.shape[-2:]
        # FFT runs in float32 to avoid unsupported half-precision transforms at
        # non-power-of-two image sizes.  The output returns to the input dtype.
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(chromatic_feature.float(), norm="ortho"), dim=(-2, -1)
        )
        encoded = self.spectral_encode(torch.cat((spectrum.real, spectrum.imag), 1))
        coarse_response = self._block_responses(encoded)
        coarse_modulation = self.modulation_conv(coarse_response)
        modulation = F.interpolate(
            coarse_modulation, size=(height, width), mode="bilinear", align_corners=False
        )
        # The enlarged block-response map gates the original encoded spectrum.
        modulated = encoded * modulation
        if guided:
            guide = intensity_feature.float()
            if guide.shape[-2:] != (height, width):
                guide = F.interpolate(guide, size=(height, width), mode="bilinear", align_corners=False)
            modulated = modulated * self.spatial_guidance(guide)
            modulated = modulated * self.channel_guidance(guide)
        modulated = self.spectral_decode(modulated)
        real, imag = modulated.chunk(2, dim=1)
        shifted = torch.complex(real, imag)
        unshifted = torch.fft.ifftshift(shifted, dim=(-2, -1))
        # Enforce Hermitian symmetry so that the inverse transform is real.
        partner = torch.roll(torch.flip(unshifted, dims=(-2, -1)),
                             shifts=(1, 1), dims=(-2, -1)).conj()
        unshifted = (unshifted + partner) * 0.5
        restored = torch.fft.ifft2(unshifted, norm="ortho").real
        return chromatic_feature + self.scale * restored.to(chromatic_feature.dtype)
