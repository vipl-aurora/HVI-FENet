"""Three-scale decoder refinement using the concatenation in manuscript Eq. (7)."""

import torch
from torch import nn
from net.transformer_utils import LayerNorm


class DepthwiseSeparableDilated(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=dilation,
                                   dilation=dilation, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class MSE(nn.Module):
    def __init__(self, channels: int, dilations=(1, 2, 3)):
        super().__init__()
        self.norm1 = LayerNorm(channels)
        self.project = nn.Conv2d(channels, channels, 1)
        self.branches = nn.ModuleList(
            DepthwiseSeparableDilated(channels, rate) for rate in dilations
        )
        self.aggregate = nn.Conv2d(len(dilations) * channels, 2 * channels, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.out = nn.Conv2d(channels, channels, 1)
        self.norm2 = LayerNorm(channels)
        self.ffn_in = nn.Conv2d(channels, 2 * channels, 1)
        self.ffn_out = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def gate(x):
        left, right = x.chunk(2, dim=1)
        return left * right

    def forward(self, x):
        projected = self.project(self.norm1(x))
        merged = torch.cat([branch(projected) for branch in self.branches], dim=1)
        gated = self.gate(self.aggregate(merged))
        y = x + self.beta * self.out(gated * self.sca(gated))
        return y + self.gamma * self.ffn_out(self.gate(self.ffn_in(self.norm2(y))))
