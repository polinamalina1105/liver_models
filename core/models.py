"""U-Net++ с общим timm-энкодером и тремя классами сегментации."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
import timm
from .config import DECODER_CHANNELS, ENCODERS


class ConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        n_groups = 8 if output_channels >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(n_groups, output_channels), nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(n_groups, output_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LiverUNetPlusPlus(nn.Module):
    """2.5D U-Net++ с общим timm-энкодером и шестью уровнями декодера."""
    def __init__(self, encoder_name, pretrained=True):
        super().__init__()
        if encoder_name not in ENCODERS:
            raise ValueError(f"Неизвестный энкодер {encoder_name}; доступно {sorted(ENCODERS)}")
        self.encoder_name = encoder_name
        self.timm_name = ENCODERS[encoder_name]
        # 3 канала всегда: соседние КТ-срезы либо копия одного среза
        self.encoder = timm.create_model(self.timm_name, pretrained=pretrained,
                                         features_only=True, in_chans=3)
        original_channels = self.encoder.feature_info.channels()
        reductions = self.encoder.feature_info.reduction()
        idx = []
        for scale in (4, 8, 16, 32):
            matches = [i for i, r in enumerate(reductions) if r == scale]
            if not matches:
                raise RuntimeError(f"{self.timm_name}: нет признаков масштаба /{scale}: {reductions}")
            idx.append(matches[-1])
        if len(set(idx)) != 4 or idx != sorted(idx):
            raise RuntimeError(f"Некорректные уровни энкодера {reductions}: {idx}")
        self.feature_indices = idx
        self.feature_channels = [original_channels[i] for i in idx]
        self.decoder_channels = DECODER_CHANNELS
        self.input_full = ConvBlock(3, DECODER_CHANNELS[0])
        self.input_half = nn.Sequential(nn.AvgPool2d(2), ConvBlock(3, DECODER_CHANNELS[1]))
        self.encoder_project = nn.ModuleList([
            nn.Conv2d(inp, out, kernel_size=1)
            for inp, out in zip(self.feature_channels, DECODER_CHANNELS[2:])
        ])
        self.nested = nn.ModuleDict()
        for depth in range(1, 6):
            for level in range(6-depth):
                channels = depth * DECODER_CHANNELS[level] + DECODER_CHANNELS[level+1]
                self.nested[f"x{level}_{depth}"] = ConvBlock(channels, DECODER_CHANNELS[level])
        self.output = nn.Conv2d(DECODER_CHANNELS[0], 3, kernel_size=1)

    def forward(self, x):
        feats = self.encoder(x)
        layers = [self.input_full(x), self.input_half(x)]
        for index, project in zip(self.feature_indices, self.encoder_project):
            layers.append(project(feats[index]))
        nodes = {(i, 0): feature for i, feature in enumerate(layers)}
        for depth in range(1, 6):
            for level in range(6-depth):
                skips = [nodes[level, d] for d in range(depth)]
                up = F.interpolate(nodes[level+1, depth-1], size=skips[0].shape[-2:],
                                   mode="bilinear", align_corners=False)
                nodes[level, depth] = self.nested[f"x{level}_{depth}"](torch.cat([*skips, up], 1))
        return self.output(nodes[0, 5])


def create_model(architecture, encoder_name, pretrained=True):
    if architecture != "unetpp":
        raise ValueError("В проекте поддерживается только архитектура U-Net++")
    return LiverUNetPlusPlus(encoder_name=encoder_name, pretrained=pretrained)
