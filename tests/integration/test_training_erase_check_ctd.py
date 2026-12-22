"""Integration: the erase check with CTD and the partial-mask rule (D10).

Runs the ``erase-check`` command on exported fake Manga109 pages. CTD is
replaced by a fake that finds every text block but masks only its top rows
(the partial-mask case), so no weights are downloaded.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from training.detection.__main__ import main as cli_main
from training.detection.dataset.export import export_manga109
from training.detection.dataset.splits import make_splits
from training.detection.evaluate import erase_check

pytestmark = pytest.mark.integration


@pytest.fixture
def data_dir(fake_manga109, tmp_path):
    out = tmp_path / "data"
    splits = make_splits([f"Book{i}" for i in range(5)], val_count=1, test_count=1)
    export_manga109(fake_manga109, out, splits=splits, workers=1)
    return out


class _TopRowsCTD:
    """Boxes around each dark blob; the mask covers only its top 3 rows."""

    def detect_with_mask(self, image):
        import cv2

        from image_translator.models.geometry import BBox
        from image_translator.models.regions import TextRegion

        gray = np.asarray(image.convert("L"))
        dark = (gray <= 170).astype(np.uint8)
        blobs = cv2.dilate(dark, np.ones((15, 15), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(blobs)
        regions, mask = [], np.zeros_like(gray)
        for i in range(1, count):
            x, y, w, h, _ = stats[i]
            regions.append(TextRegion(id=i, bbox=BBox(x, y, w - 1, h - 1), confidence=0.5))
            top = np.nonzero(dark[y:y + h, x:x + w].any(axis=1))[0][0] + y
            mask[top:top + 3, x:x + w][dark[top:top + 3, x:x + w] > 0] = 255
        return regions, mask


def test_cli_scores_ctd_with_and_without_the_rule(data_dir, monkeypatch, capsys):
    monkeypatch.setattr(erase_check, "make_ctd", _TopRowsCTD)
    assert cli_main(["erase-check", "--ctd", "--data", str(data_dir), "--split", "val",
                     "--partial-ratio", "0", "0.5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["detector"] == "ctd" and "box_threshold" not in result
    off, rule = result["variants"]
    assert (off["rule"], rule["rule"]) == ("off", "ratio0.5-dark170")
    assert {k: result[k] for k in off if k in result} == \
        {k: off[k] for k in off if k in result}             # top level = first rule
    assert off["boxes"] > 0 and off["left_inside_box_pct"] > 0
    # Filling the barely-masked boxes erases the ink the mask missed.
    assert rule["left_inside_box_pct"] < off["left_inside_box_pct"]
    assert rule["ink_left_pct"] < off["ink_left_pct"]
    assert rule["boxes"] == off["boxes"] and rule["box_recall"] == off["box_recall"]


def test_ctd_runs_once_in_this_process_before_the_pages(data_dir, monkeypatch):
    # Regression: 13 workers downloading CTD's weights at once clashed on
    # the same temp file. The weights must be fetched here, before workers start.
    seen = []

    class _Recording(_TopRowsCTD):
        def detect_with_mask(self, image):
            seen.append(image.size)
            return super().detect_with_mask(image)

    monkeypatch.setattr(erase_check, "make_ctd", _Recording)
    result = erase_check.erase_check(None, data_dir, "val", limit=2)
    assert seen[0] == (64, 64) and len(seen) == 1 + result["pages"]


def test_cli_refuses_bad_rule_settings_and_two_detectors(data_dir, tmp_path, capsys):
    assert cli_main(["erase-check", "--ctd", "--data", str(data_dir),
                     "--partial-ratio", "1.5"]) == 2
    assert "between 0 and 1" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        cli_main(["erase-check", "--ctd", "--checkpoint", str(tmp_path / "best.pt")])
    assert stop.value.code == 2
