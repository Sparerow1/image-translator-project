"""Unit tests: training crops and scoring for the detector (D10)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.evaluate.scores import Scores, box_iou, match_boxes
from training.detection.model.inference import Detections
from training.detection.train.data import AugmentConfig, augment


def _page():
    gray = np.full((400, 300), 250, np.uint8)
    mask = np.full((400, 300), BACKGROUND, np.uint8)
    gray[100:200, 50:80] = 10
    mask[100:200, 50:80] = TEXT
    mask[300:320, 200:250] = IGNORE
    boxes = np.array([[50, 100, 80, 200]], np.float32)
    return gray, mask, boxes


def test_augment_crops_to_size_and_keeps_boxes_on_the_text():
    gray, mask, boxes = _page()
    config = AugmentConfig(crop=128, long_side=400, scale_range=(1.0, 1.0), around_text=1.0,
                           blur_probability=0.0)
    image, out_mask, out_boxes = augment(gray, mask, boxes, config, random.Random(3))
    assert image.shape == out_mask.shape == (128, 128)
    assert image.dtype == np.float32 and 0 <= image.min() and image.max() <= 1
    assert set(np.unique(out_mask)) <= {BACKGROUND, IGNORE, TEXT}
    assert len(out_boxes) == 1
    x0, y0, x1, y1 = out_boxes[0].round().astype(int)
    assert (out_mask[y0:y1, x0:x1] == TEXT).mean() > 0.95  # box and mask still agree


def test_augment_pads_a_small_page_with_white_and_background():
    gray, mask, boxes = _page()
    config = AugmentConfig(crop=512, long_side=200, scale_range=(1.0, 1.0),
                           blur_probability=0.0)
    image, out_mask, out_boxes = augment(gray, mask, boxes, config, random.Random(0))
    assert image.shape == (512, 512)
    assert (out_mask == BACKGROUND).mean() > 0.8
    assert len(out_boxes) == 1


def test_augment_drops_boxes_mostly_outside_the_crop():
    gray, mask, boxes = _page()
    config = AugmentConfig(crop=64, long_side=400, scale_range=(1.0, 1.0), around_text=0.0,
                           min_visible=0.4, blur_probability=0.0)
    for seed in range(20):
        _, _, out_boxes = augment(gray, mask, boxes, config, random.Random(seed))
        for box in out_boxes:
            assert box[0] >= 0 and box[1] >= 0 and box[2] <= 64 and box[3] <= 64
            # 40% of a 30 x 100 box is 1200 px.
            assert (box[2] - box[0]) * (box[3] - box[1]) >= 0.4 * 30 * 100 - 1


def test_the_same_page_gets_a_different_crop_each_epoch(tmp_path):
    # Regression: the per-sample seed came from the worker's fixed initial
    # seed, so a page got the same crop every epoch.
    import cv2
    import torch
    from torch.utils.data import DataLoader

    from training.detection.dataset.export import PageRecord
    from training.detection.train.data import PageDataset, collate

    gray, mask, boxes = _page()
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    record = PageRecord(id="p", image="p.png", mask="m.png", source="test", width=300,
                        height=400, boxes=boxes.tolist(), texts=["x"], box_status=["pass"],
                        book="B", index=0, side="")
    dataset = PageDataset([(tmp_path, record)], AugmentConfig(crop=96, long_side=400))
    torch.manual_seed(0)
    loader = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=collate)
    crops = [next(iter(loader))[0].numpy().tobytes() for _ in range(4)]
    assert len(set(crops)) == 4


def test_dataset_items_carry_box_targets_for_the_crop(tmp_path):
    import cv2

    from training.detection.dataset.export import PageRecord
    from training.detection.model.losses import image_targets
    from training.detection.train.data import PageDataset, collate

    gray, mask, boxes = _page()
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    record = PageRecord(id="p", image="p.png", mask="m.png", source="test", width=300,
                        height=400, boxes=boxes.tolist(), texts=["x"], box_status=["pass"],
                        book="B", index=0, side="")
    dataset = PageDataset([(tmp_path, record)], AugmentConfig(crop=128, long_side=400))
    image, _, item_boxes, targets = dataset[0]
    labels, assigned, fallback, ignore = targets
    expected = image_targets(item_boxes, 128, 128)
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(targets, expected, strict=True))
    assert labels.shape == fallback.shape == ignore.shape == (16 * 16 + 8 * 8 + 4 * 4,)
    assert not ignore.any()  # no hints: nothing is "don't know"
    assert labels.any() and assigned.shape == (len(labels), 4)
    batch = collate([dataset[0], dataset[0]])
    assert batch[3].labels.shape == (2, len(labels))


def test_dataset_rejects_a_crop_that_is_not_a_multiple_of_32():
    from training.detection.train.data import PageDataset

    with pytest.raises(ValueError, match="multiple of 32"):
        PageDataset([], AugmentConfig(crop=100))


def test_box_iou_and_one_to_one_matching():
    truth = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], np.float32)
    pred = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10]], np.float32)
    assert box_iou(pred[:1], truth[:1])[0, 0] == pytest.approx(1.0)
    # The second prediction overlaps an already-matched box: not a second hit.
    assert match_boxes(pred, truth) == 2
    assert match_boxes(np.zeros((0, 4), np.float32), truth) == 0


def test_scores_skip_ignore_pixels_and_summarise():
    truth_mask = np.full((10, 10), BACKGROUND, np.uint8)
    truth_mask[0:2] = TEXT        # 20 text pixels
    truth_mask[8:10] = IGNORE     # 20 "don't know" pixels
    pred_mask = np.zeros((10, 10), np.float32)
    pred_mask[0:1] = 1.0          # 10 right
    pred_mask[5] = 1.0            # 10 wrong
    pred_mask[8:10] = 1.0         # ignored
    detections = Detections(np.array([[0, 0, 10, 2]], np.float32), np.array([0.9]), pred_mask)
    scores = Scores()
    scores.add("p", detections, np.array([[0, 0, 10, 2], [0, 4, 5, 6]], np.float32),
               truth_mask)
    s = scores.summary()
    assert (scores.pixel_tp, scores.pixel_fp, scores.pixel_fn) == (10, 10, 10)
    assert s["mask_precision"] == pytest.approx(0.5) and s["mask_iou"] == pytest.approx(1 / 3)
    assert s["box_precision"] == 1.0 and s["box_recall"] == 0.5
    assert s["box_f1"] == pytest.approx(2 / 3)
    assert s["score"] == pytest.approx((2 / 3 + 0.5) / 2)


def test_empty_scores_are_zero_not_errors():
    assert Scores().summary()["score"] == 0.0


def _cv2_threads(batch):
    import cv2

    return [cv2.getNumThreads() for _ in batch]


class _Indices:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return index


def test_training_workers_use_one_opencv_thread():
    from torch.utils.data import DataLoader

    from training.detection.train.data import worker_init

    # "spawn": forking a process that already ran PyTorch/OpenMP threads can
    # deadlock the child (it hung intermittently with the default fork).
    loader = DataLoader(_Indices(), num_workers=1, worker_init_fn=worker_init,
                        collate_fn=_cv2_threads, multiprocessing_context="spawn")
    assert next(iter(loader)) == [1]
