"""Image-restoration (inpainting) providers (upstream models, OpenCV fallback, fake).

Default LaMa MPE (manga-tuned upstream); AOT and big-LaMa alternates. Real
restorers lazy-load weights; the fake performs a simple, deterministic
mask-fill so the pipeline and typeset stages can run offline.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..errors import ProviderUnavailableError

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)


class _LazyRestorer:
    """Base for upstream restorers that load weights on first ``inpaint``."""

    model_id = "abstract"

    def __init__(self, *, device: str = "cpu", mask_dilate_px: int = 8,
                 mask_blur_px: int = 3, inpaint_size: int = 512) -> None:
        self.device = device
        self.mask_dilate_px = mask_dilate_px
        self.mask_blur_px = mask_blur_px
        self.inpaint_size = inpaint_size
        self._model = None

    def inpaint(self, image: Image, mask: Image) -> Image:  # noqa: ARG002
        raise ProviderUnavailableError(
            f"{self.model_id}: inference not wired in this build; install the "
            "'restore' extra and provide weights, or use a fake in tests."
        )


class LaMaMPERestorer(_LazyRestorer):
    """LaMa MPE — manga-tuned upstream LaMa (default)."""

    model_id = "lama_mpe"


class AOTRestorer(_LazyRestorer):
    """AOT GAN inpainter (alternate)."""

    model_id = "aot"


class LaMaRestorer(_LazyRestorer):
    """advimman big-LaMa (alternate)."""

    model_id = "lama_large"


class OpenCVInpaintRestorer:
    """Weightless inpainting using ``cv2.inpaint`` (Telea / Navier–Stokes).

    Needs **no model weights and no network** — real text removal that works
    fully offline. Lower fidelity than LaMa on complex art, but solid for the
    flat backgrounds inside most speech bubbles.
    """

    model_id = "opencv_inpaint"

    def __init__(self, *, mask_dilate_px: int = 6, radius: int = 3,
                 method: str = "telea") -> None:
        self.mask_dilate_px = mask_dilate_px
        self.radius = radius
        self.method = method

    def inpaint(self, image: Image, mask: Image) -> Image:
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mask_arr = np.asarray(mask.convert("L"))
        if self.mask_dilate_px > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.mask_dilate_px * 2 + 1, self.mask_dilate_px * 2 + 1))
            mask_arr = cv2.dilate(mask_arr, kernel)
        flag = cv2.INPAINT_NS if self.method == "ns" else cv2.INPAINT_TELEA
        result = cv2.inpaint(bgr, mask_arr, self.radius, flag)
        out = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        return PILImage.fromarray(out)


class FakeRestorer:
    """Fills masked pixels with white; deterministic, dependency-light.

    Good enough for tests and offline runs: typeset renders onto the cleared
    region and the output asserts on structure, not inpaint fidelity.
    """

    model_id = "fake_restorer"

    def inpaint(self, image: Image, mask: Image) -> Image:
        from PIL import Image as PILImage

        base = image.convert("RGB")
        white = PILImage.new("RGB", base.size, (255, 255, 255))
        return PILImage.composite(white, base, mask.convert("L"))
