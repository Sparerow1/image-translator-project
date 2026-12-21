"""Tools for the project's own text detector (boxes + pixel mask, D10).

Subpackages, in pipeline order:

- :mod:`.dataset`: Manga109 → exported training pages (read, split by book,
  cut spreads, auto masks, sound-effect boxes, export).
- :mod:`.synthetic`: fonts and synthetic pages with drawn-on text.
- :mod:`.testset`: the hand-checked test set and its review tool.
- :mod:`.model`: the network, losses, one-page inference, ONNX export.
- :mod:`.train`: training crops, page hints, the training loop.
- :mod:`.evaluate`: box/mask scores and the erase check.

``python -m training.detection`` (:mod:`.__main__`) is the command line.
"""
