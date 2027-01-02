"""Export a trained OCR network to one ONNX file and check its readings (D13).

The app runs it with ONNX Runtime, without PyTorch. The file holds the whole reader: it looks
at one block, writes the text one character at a time inside the graph, and carries its
character list. It reads one block per call, so the padding masks of training fall away.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from image_translator.providers.ocr_net import pad, prepare

from .network import OcrNetwork, grid_positions
from .reading import read_blocks
from .vocab import END, PAD, START, Vocab

OPSET = 17


class OnnxCheckError(RuntimeError):
    """The exported file reads differently from the network."""


class _Look(nn.Module):
    """One block's bytes to the keys and values every decoder layer looks up."""

    def __init__(self, model: OcrNetwork) -> None:
        super().__init__()
        self.model = model

    def forward(self, block: torch.Tensor) -> torch.Tensor:
        model = self.model
        features = model.backbone(block.float() / 127.5 - 2)
        rows, columns = features.shape[-2:]
        x = model.into(features.flatten(2).transpose(1, 2))
        x = x + grid_positions(rows, columns, model.config.width,
                               torch.as_tensor(columns).reshape(1))
        for layer in model.encoder:
            x, _ = layer(x)
        x = model.encoder_norm(x)
        return torch.stack([part for layer in model.decoder for part in layer.look.keys(x)])


class _Step(nn.Module):
    """One more character: log chances of the next one, and the longer memory of the text."""

    def __init__(self, model: OcrNetwork) -> None:
        super().__init__()
        self.model = model

    def forward(self, token: torch.Tensor, place: torch.Tensor, picture: torch.Tensor,
                past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        model, kept = self.model, []
        x = model.letters(token)[:, None] + model.places(place)[:, None]
        for i, layer in enumerate(model.decoder):
            x, keys = layer(x, picture=(picture[2 * i], picture[2 * i + 1]),
                            past=(past[2 * i], past[2 * i + 1]))
            kept += keys
        scores = model._scores(x)[0, 0]
        never = torch.zeros_like(scores)
        never[[PAD, START]] = -torch.inf
        return (scores + never).log_softmax(-1), torch.stack(kept)


class _Reader(nn.Module):
    """The loop around :class:`_Step`, scripted because its length depends on the text."""

    def __init__(self, look: nn.Module, step: nn.Module, max_length: int, heads: int,
                 size: int) -> None:
        super().__init__()
        self.look, self.step = look, step
        self.max_length, self.heads, self.size, self.end = max_length, heads, size, END
        self.start = START

    def forward(self, block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        picture = self.look(block)
        past = torch.zeros([picture.shape[0], 1, self.heads, 0, self.size])
        token = torch.full([1], self.start, dtype=torch.long)
        place = torch.zeros([1], dtype=torch.long)
        tokens = torch.zeros([0], dtype=torch.long)
        chances = torch.zeros([0])
        going = True
        while going:
            scores, past = self.step(token, place, picture, past)
            chance, token = scores.max(0, keepdim=True)
            tokens = torch.cat([tokens, token])
            chances = torch.cat([chances, chance])
            place = place + 1
            going = bool(token[0] != self.end) and bool(place[0] < self.max_length)
        return tokens, chances


def _forget_loop_shapes(graph) -> None:  # noqa: ANN001 - an onnx.GraphProto
    """Drop the sizes noted inside the loop: the exporter assumes that they never grow.

    The number of sides stays, which ONNX Runtime needs.
    """
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("g"):
                body = attribute.g
                del body.value_info[:]
                for value in (*body.input, *body.output):
                    for side in value.type.tensor_type.shape.dim:
                        side.Clear()
                _forget_loop_shapes(body)


def export_onnx(model: OcrNetwork, vocab: Vocab, path: Path) -> Path:
    """Write ``model`` and its characters as one ONNX file.

    Input ``block``: ``(1, 1, height, width)`` bytes from
    :func:`~image_translator.providers.ocr_net.prepare` and ``pad``. Outputs ``tokens`` (the
    end token included) and ``chances`` (the log chance of each).
    """
    import onnx

    config = model.config
    model = model.cpu().float().eval()
    size = config.width // config.heads
    path.parent.mkdir(parents=True, exist_ok=True)
    block = torch.randint(0, 256, (1, 1, 64, 96), dtype=torch.uint8)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The deprecated exporter; check_onnx guards the result.
        look = torch.jit.trace(_Look(model), block, check_trace=False)
        step = torch.jit.trace(
            _Step(model), (torch.tensor([START]), torch.tensor([2]), look(block),
                           torch.zeros(2 * config.decoder_layers, 1, config.heads, 2, size)),
            check_trace=False)
        reader = torch.jit.script(_Reader(look, step, config.max_length, config.heads, size))
        torch.onnx.export(reader, (block,), str(path), opset_version=OPSET, dynamo=False,
                          input_names=["block"], output_names=["tokens", "chances"],
                          dynamic_axes={"block": {2: "height", 3: "width"},
                                        "tokens": {0: "length"}, "chances": {0: "length"}})
    graph = onnx.load(str(path))
    _forget_loop_shapes(graph.graph)
    onnx.helper.set_model_props(graph, {"characters": vocab.chars})
    onnx.save(graph, str(path))
    return path


def check_onnx(model: OcrNetwork, vocab: Vocab, path: Path, blocks: Sequence[np.ndarray],
               atol: float = 1e-3) -> float:
    """Compare ONNX Runtime's readings of grayscale ``blocks`` with PyTorch's.

    Returns:
        The largest difference in confidence.

    Raises:
        OnnxCheckError: if a text differs, or a confidence by more than ``atol``.
    """
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for number, (block, want) in enumerate(zip(blocks, read_blocks(model, vocab, blocks),
                                               strict=True)):
        tokens, chances = session.run(None, {"block": pad(prepare(block))[None, None]})
        text, difference = vocab.decode(tokens.tolist()), abs(
            float(np.exp(chances.mean())) - want.confidence)
        if text != want.text or difference > atol:
            raise OnnxCheckError(f"Block {number}: {text!r} instead of {want.text!r}, "
                                 f"confidence differs by {difference:.5f}")
        worst = max(worst, difference)
    return worst
