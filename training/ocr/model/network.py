"""The OCR network: a ResNet looks at the block, a small transformer writes the text.

A whole block goes in at once, in its own shape: squeezing it into a square, as MangaOCR
does, makes the letters of long columns tiny. The parts:

1. ResNet-34 without its last stage (ImageNet weights to start with): one feature per 16 x 16
   pixels, about 2-3 per letter side.
2. Transformer encoder layers over those features, with their row and column added, so the
   network can work out the reading order and tell furigana from text. Columns count from the
   right, where vertical text starts.
3. Transformer decoder layers that write one character at a time, looking at the features.

About 25 million weights; MangaOCR has 111 million.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from image_translator.providers.ocr_net import STRIDE


@dataclass(frozen=True, slots=True)
class OcrConfig:
    """Size of the network."""

    vocab: int
    width: int = 384
    heads: int = 6
    encoder_layers: int = 4
    decoder_layers: int = 4
    max_length: int = 256
    """Most characters it can write, the start token included."""
    dropout: float = 0.1


class Attention(nn.Module):
    """Multi-head attention, to itself or to ``memory``."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.size, self.dropout = heads, width // heads, dropout
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1, self.heads, self.size).transpose(1, 2)

    def keys(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys and values of ``memory``, to reuse for every written character."""
        key, value = self.key_value(memory).chunk(2, -1)
        return self._split(key), self._split(value)

    def forward(self, x: torch.Tensor, keys: tuple[torch.Tensor, torch.Tensor],
                mask: torch.Tensor | None = None, causal: bool = False) -> torch.Tensor:
        """``mask`` is true where attention is allowed."""
        found = F.scaled_dot_product_attention(
            self._split(self.query(x)), *keys, attn_mask=mask, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0)
        return self.out(found.transpose(1, 2).flatten(2))


class Layer(nn.Module):
    """One pre-norm transformer layer; a decoder layer also looks at the picture."""

    def __init__(self, config: OcrConfig, decoder: bool) -> None:
        super().__init__()
        width = config.width
        self.norm = nn.LayerNorm(width)
        self.attention = Attention(width, config.heads, config.dropout)
        if decoder:
            self.look_norm = nn.LayerNorm(width)
            self.look = Attention(width, config.heads, config.dropout)
        self.feed_norm = nn.LayerNorm(width)
        self.feed = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                  nn.Linear(4 * width, width))
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, *,
                picture: tuple[torch.Tensor, torch.Tensor] | None = None,
                picture_mask: torch.Tensor | None = None, causal: bool = False,
                past: tuple[torch.Tensor, torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Returns the new ``x`` and the keys of everything written so far."""
        inner = self.norm(x)
        keys = self.attention.keys(inner)
        if past is not None:
            keys = tuple(torch.cat(pair, 2) for pair in zip(past, keys, strict=True))
        x = x + self.drop(self.attention(inner, keys, mask, causal))
        if picture is not None:
            x = x + self.drop(self.look(self.look_norm(x), picture, picture_mask))
        return x + self.drop(self.feed(self.feed_norm(x))), keys


def _waves(positions: torch.Tensor, width: int) -> torch.Tensor:
    rates = torch.exp(torch.arange(0, width, 2, device=positions.device)
                      * (-math.log(10_000.0) / width))
    angles = positions[:, None] * rates
    return torch.cat([angles.sin(), angles.cos()], 1)


def grid_positions(rows: int, columns: int, width: int, used: torch.Tensor) -> torch.Tensor:
    """``(n, rows * columns, width)``: half of it tells the row, half the column.

    Args:
        used: ``(n,)`` columns each picture fills. Its last one is number 0, so the first text
            column has the same number however wide the block or its padding is.
    """
    down = _waves(torch.arange(rows, device=used.device, dtype=torch.float32), width // 2)
    across = _waves(torch.arange(columns, device=used.device, dtype=torch.float32), width // 2)
    number = (used[:, None] - 1 - torch.arange(columns, device=used.device)).clamp(min=0)
    return torch.cat([down[None, :, None].expand(len(used), -1, columns, -1),
                      across[number][:, None].expand(-1, rows, -1, -1)], -1).flatten(1, 2)


def _inside(cells: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """``(n, rows, columns)``, true within the ``(n, 2)`` rows and columns of each picture."""
    down = torch.arange(rows, device=cells.device) < cells[:, :1]
    across = torch.arange(columns, device=cells.device) < cells[:, 1:]
    return down[:, :, None] & across[:, None]


class OcrNetwork(nn.Module):
    """Reads text blocks.

    Args:
        pretrained: Start the ResNet from torchvision's ImageNet weights (downloads them).
    """

    def __init__(self, config: OcrConfig, pretrained: bool = False) -> None:
        from torchvision.models import ResNet34_Weights, resnet34

        super().__init__()
        self.config = config
        backbone = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        first = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        with torch.no_grad():  # Grey in: the sum of the three colour filters.
            first.weight.copy_(backbone.conv1.weight.sum(1, keepdim=True))
        self.backbone = nn.Sequential(first, backbone.bn1, nn.ReLU(inplace=True),
                                      backbone.maxpool, backbone.layer1, backbone.layer2,
                                      backbone.layer3)
        self.into = nn.Linear(256, config.width)
        self.encoder = nn.ModuleList(Layer(config, decoder=False)
                                     for _ in range(config.encoder_layers))
        self.encoder_norm = nn.LayerNorm(config.width)
        self.letters = nn.Embedding(config.vocab, config.width)
        self.places = nn.Embedding(config.max_length, config.width)
        self.decoder = nn.ModuleList(Layer(config, decoder=True)
                                     for _ in range(config.decoder_layers))
        self.decoder_norm = nn.LayerNorm(config.width)
        self.drop = nn.Dropout(config.dropout)
        for embedding in (self.letters, self.places):
            nn.init.normal_(embedding.weight, std=0.02)

    def _features(self, images: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
        """The ResNet, with everything outside each picture kept at zero.

        Convolutions also see zeros beyond the edge of a picture read alone, so its features
        are the same with any padding. Zeroing comes before each ReLU, in place: that needs no
        extra GPU memory in training.
        """
        first, norm, relu, pool, *stages = self.backbone

        def blank(x: torch.Tensor) -> torch.Tensor:
            scale = images.shape[-1] // x.shape[-1]
            return x.mul_(_inside(cells * (STRIDE // scale), *x.shape[-2:])[:, None])

        x = blank(pool(relu(blank(norm(first(images))))))  # Pooling reaches one cell outside.
        for stage in stages:
            for block in stage:
                shortcut = x if block.downsample is None else block.downsample(x)
                x = block.relu(blank(block.bn1(block.conv1(x))))
                x = block.relu(blank(block.bn2(block.conv2(x)) + shortcut))
        return x

    def encode(self, images: torch.Tensor, sizes: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """Look at the pictures.

        Args:
            images: ``(n, 1, height, width)``, multiples of 16, padded with 0 right
                and below.
            sizes: ``(n, 2)`` real height and width of each.

        Returns:
            Features ``(n, cells, width)`` and a mask ``(n, 1, 1, cells)``, true inside the
            picture.
        """
        cells = torch.div(sizes + STRIDE - 1, STRIDE, rounding_mode="floor")
        features = self._features(images, cells)
        rows, columns = features.shape[-2:]
        mask = _inside(cells, rows, columns).flatten(1)[:, None, None]
        x = self.into(features.flatten(2).transpose(1, 2))
        x = self.drop(x + grid_positions(rows, columns, self.config.width, cells[:, 1]).to(x.dtype))
        for layer in self.encoder:
            x, _ = layer(x, mask)
        return self.encoder_norm(x), mask

    def _write(self, tokens: torch.Tensor, start: int) -> torch.Tensor:
        places = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        return self.drop(self.letters(tokens) + self.places(places))

    def _scores(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.decoder_norm(x), self.letters.weight)

    def forward(self, images: torch.Tensor, sizes: torch.Tensor, tokens: torch.Tensor,
                wanted: torch.Tensor | None = None) -> torch.Tensor:
        """Scores ``(n, length, vocab)`` of the character after each of ``tokens``.

        With ``wanted``, places counted through the whole batch, only theirs ``(wanted,
        vocab)``: one long text among many short ones would need gigabytes for its padding.
        """
        picture, mask = self.encode(images, sizes)
        x = self._write(tokens, 0)
        for layer in self.decoder:
            x, _ = layer(x, picture=layer.look.keys(picture), picture_mask=mask, causal=True)
        if wanted is not None:
            x = x.flatten(0, 1).index_select(0, wanted)
        return self._scores(x)

    def start_writing(self, picture: torch.Tensor) -> list[dict]:
        """An empty state for :meth:`write_next`."""
        return [{"picture": layer.look.keys(picture), "past": None} for layer in self.decoder]

    def write_next(self, tokens: torch.Tensor, place: int, state: list[dict],
                   mask: torch.Tensor) -> torch.Tensor:
        """Scores ``(n, vocab)`` after the characters ``tokens`` at ``place``; extends ``state``."""
        x = self._write(tokens[:, None], place)
        for layer, kept in zip(self.decoder, state, strict=True):
            x, kept["past"] = layer(x, picture=kept["picture"], picture_mask=mask,
                                    past=kept["past"])
        return self._scores(x)[:, 0]
