"""Text detector network: a backbone, feature pyramid, box head, mask head (D10).

One grey page goes in; two things come out:

- **Boxes**, anchor-free (FCOS style): at every cell of three pyramid levels
  (strides 8, 16, 32) the box head predicts a text score, the distances from
  the cell to the box's left/top/right/bottom edges, and a "centerness" that
  is high near a box's middle (it down-weights sloppy boxes from the edges).
- **A pixel mask** at full resolution: U-Net style, the pyramid's finest
  level is upsampled twice and joined with the backbone's early features.

The backbone is chosen by name (:data:`BACKBONES`; ResNet-34 by default) and
starts from torchvision's ImageNet weights.

Everything is plain convolutions, batch norm, ReLU, nearest-neighbour
upsampling and adds/concats, so the ONNX export runs in OpenCV's ``cv2.dnn``.
Inputs must be padded to a multiple of :data:`SIZE_MULTIPLE`.

Only PyTorch/torchvision (BSD) are used; no CTD or Ultralytics code (D3).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import (
    RegNet_X_3_2GF_Weights,
    ResNet34_Weights,
    regnet_x_3_2gf,
    resnet34,
)

from image_translator.providers.text_net import SIZE_MULTIPLE as SIZE_MULTIPLE
from image_translator.providers.text_net import STRIDES

GRAY_MEAN = 0.449
GRAY_STD = 0.226
"""ImageNet mean/std averaged over RGB, for the grey input in 0..1."""


@dataclass(frozen=True)
class DetectorConfig:
    """Shape of the network (saved in checkpoints).

    ``backbone`` is a name in :data:`BACKBONES`; checkpoints from before the
    setting existed don't have it and are ResNet-34.
    """

    pyramid_channels: int = 128
    head_convs: int = 2
    mask_channels: int = 64
    backbone: str = "resnet34"


@dataclass(frozen=True)
class BackboneParts:
    """A backbone cut into the pieces :class:`TextDetector` uses.

    Attributes:
        stem: first convolution (one grey channel), batch norm and ReLU; stride 2.
        pool: what comes between the stem and the first stage.
        stages: four stages, ending at strides 4, 8, 16 and 32.
        stem_channels: channels after ``stem``.
        stage_channels: channels after each stage.
    """

    stem: nn.Sequential
    pool: nn.Module
    stages: tuple[nn.Module, nn.Module, nn.Module, nn.Module]
    stem_channels: int
    stage_channels: tuple[int, int, int, int]


def _grey_input(conv: nn.Conv2d) -> nn.Conv2d:
    """``conv`` for one grey channel: its RGB weights are summed."""
    grey = nn.Conv2d(1, conv.out_channels, conv.kernel_size, stride=conv.stride,
                     padding=conv.padding, bias=False)
    with torch.no_grad():
        grey.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
    return grey


def _resnet34_parts(pretrained: bool) -> BackboneParts:
    net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
    return BackboneParts(nn.Sequential(_grey_input(net.conv1), net.bn1, net.relu), net.maxpool,
                         (net.layer1, net.layer2, net.layer3, net.layer4),
                         64, (64, 128, 256, 512))


def _regnet_x_3_2gf_parts(pretrained: bool) -> BackboneParts:
    # V1 weights: the same simple ImageNet recipe as ResNet-34's only weights, so
    # a comparison shows the network's design and not a better pretraining.
    net = regnet_x_3_2gf(weights=RegNet_X_3_2GF_Weights.IMAGENET1K_V1 if pretrained else None)
    conv, norm, relu = net.stem
    blocks = net.trunk_output
    return BackboneParts(nn.Sequential(_grey_input(conv), norm, relu), nn.Identity(),
                         (blocks.block1, blocks.block2, blocks.block3, blocks.block4),
                         32, (96, 192, 432, 1008))


BACKBONES: dict[str, Callable[[bool], BackboneParts]] = {
    "resnet34": _resnet34_parts,
    "regnet_x_3_2gf": _regnet_x_3_2gf_parts,
}
"""Backbones by name; each takes ``pretrained`` (ImageNet weights, downloaded once)."""


@dataclass
class DetectorOutput:
    """Raw network outputs (logits, not probabilities).

    Attributes:
        scores: per level ``(N, 1, H/s, W/s)`` text logits.
        distances: per level ``(N, 4, H/s, W/s)`` left/top/right/bottom
            distances in input pixels (already positive and scaled).
        centerness: per level ``(N, 1, H/s, W/s)`` logits.
        mask: ``(N, 1, H, W)`` text-pixel logits.
    """

    scores: list[torch.Tensor]
    distances: list[torch.Tensor]
    centerness: list[torch.Tensor]
    mask: torch.Tensor


def _conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _up2(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


class TextDetector(nn.Module):
    """Boxes + pixel-mask text detector for grey manga pages.

    Args:
        config: Network shape.
        pretrained: Start the backbone from torchvision's ImageNet weights
            (downloaded once into the torch cache). The first convolution's
            RGB weights are summed so it takes one grey channel.

    Raises:
        ValueError: if ``config.backbone`` is not in :data:`BACKBONES`.
    """

    def __init__(self, config: DetectorConfig | None = None, *, pretrained: bool = False) -> None:
        super().__init__()
        self.config = config or DetectorConfig()
        c = self.config.pyramid_channels
        if self.config.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {', '.join(BACKBONES)}, "
                             f"got {self.config.backbone!r}")
        parts = BACKBONES[self.config.backbone](pretrained)
        self.stem, self.pool = parts.stem, parts.pool                # stride 2
        self.layer1, self.layer2, self.layer3, self.layer4 = parts.stages  # 4, 8, 16, 32
        self.lateral = nn.ModuleList(nn.Conv2d(ch, c, 1) for ch in parts.stage_channels)
        self.smooth = nn.ModuleList(_conv_bn_relu(c, c) for _ in range(4))
        self.box_tower = nn.Sequential(*[_conv_bn_relu(c, c)
                                         for _ in range(self.config.head_convs)])
        self.score_out = nn.Conv2d(c, 1, 3, padding=1) # text score output
        self.distance_out = nn.Conv2d(c, 4, 3, padding=1) # bounding box distance output
        self.centerness_out = nn.Conv2d(c, 1, 3, padding=1) # centerness output
        self.level_scales = nn.Parameter(torch.ones(len(STRIDES))) # per-level scale factors for bounding box distances
        m = self.config.mask_channels
        self.mask_fuse = _conv_bn_relu(c, m)                          # stride 4
        self.mask_up1 = _conv_bn_relu(m + parts.stem_channels, m)     # stride 2, + stem
        self.mask_up2 = _conv_bn_relu(m, m // 2)                      # stride 1
        self.mask_out = nn.Conv2d(m // 2, 1, 1)
        # Start the text score low (few cells are text), as in FCOS/RetinaNet.
        nn.init.constant_(self.score_out.bias, -4.6)
        nn.init.normal_(self.score_out.weight, std=0.01)

    def forward(self, gray: torch.Tensor) -> DetectorOutput:
        """Run the network.

        Args:
            gray: ``(N, 1, H, W)`` float pages in 0..1, ``H`` and ``W``
                multiples of :data:`SIZE_MULTIPLE`.
        """
        x = (gray - GRAY_MEAN) / GRAY_STD
        s2 = self.stem(x)
        c2 = self.layer1(self.pool(s2))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        laterals = [conv(f) for conv, f in zip(self.lateral, (c2, c3, c4, c5), strict=True)]
        merged = [laterals[3]]
        for lateral in reversed(laterals[:3]):
            merged.insert(0, lateral + _up2(merged[0]))
        p2, p3, p4, p5 = (smooth(f) for smooth, f in zip(self.smooth, merged, strict=True))
        scores, distances, centerness = [], [], []
        for level, (feature, stride) in enumerate(zip((p3, p4, p5), STRIDES, strict=True)):
            t = self.box_tower(feature)
            scores.append(self.score_out(t))
            distances.append(F.relu(self.distance_out(t) * self.level_scales[level]) * stride)
            centerness.append(self.centerness_out(t))
        m = self.mask_fuse(p2)
        m = self.mask_up1(torch.cat([_up2(m), s2], dim=1))
        m = self.mask_up2(_up2(m))
        return DetectorOutput(scores, distances, centerness, self.mask_out(m))


class ExportWrapper(nn.Module):
    """Flat, probability outputs for ONNX / ``cv2.dnn``.

    Outputs, in order: ``mask`` ``(N,1,H,W)`` probabilities, then for each
    stride in :data:`STRIDES`: ``score_s`` and ``centerness_s`` probabilities
    and ``distance_s`` in pixels.
    """

    def __init__(self, model: TextDetector) -> None:
        super().__init__()
        self.model = model

    def forward(self, gray: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(gray)
        flat: list[torch.Tensor] = [torch.sigmoid(out.mask)]
        for score, distance, ctr in zip(out.scores, out.distances, out.centerness, strict=True):
            flat += [torch.sigmoid(score), distance, torch.sigmoid(ctr)]
        return tuple(flat)


def output_names() -> list[str]:
    """Names of :class:`ExportWrapper`'s outputs, in order."""
    names = ["mask"]
    for stride in STRIDES:
        names += [f"score_{stride}", f"distance_{stride}", f"centerness_{stride}"]
    return names
