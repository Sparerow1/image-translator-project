"""Unit tests: detector network, targets, losses and decoding (D10)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.model.inference import decode_boxes, prepare_page, to_page
from training.detection.model.losses import (
    assign_targets,
    box_level,
    centerness_target,
    decode,
    detector_loss,
    grid_points,
    mask_loss,
)
from training.detection.model.network import (
    STRIDES,
    DetectorConfig,
    ExportWrapper,
    TextDetector,
    output_names,
)
from training.detection.train.loop import lr_factor, raise_open_file_limit

SMALL = DetectorConfig(pyramid_channels=16, head_convs=1, mask_channels=8)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return TextDetector(SMALL)


def test_forward_shapes_follow_the_strides(model):
    out = model(torch.rand(2, 1, 64, 96))
    assert [tuple(s.shape) for s in out.scores] == [(2, 1, 64 // s, 96 // s) for s in STRIDES]
    assert [tuple(d.shape) for d in out.distances] == [(2, 4, 64 // s, 96 // s)
                                                         for s in STRIDES]
    assert tuple(out.mask.shape) == (2, 1, 64, 96)
    assert all((d >= 0).all() for d in out.distances)  # distances are never negative


def test_the_network_takes_one_grey_channel(model):
    assert model.stem[0].in_channels == 1


def test_export_wrapper_gives_probabilities_in_named_order(model):
    with torch.no_grad():
        outputs = ExportWrapper(model.eval())(torch.rand(1, 1, 64, 64))
    names = output_names()
    assert len(outputs) == len(names) == 1 + 3 * len(STRIDES)
    for name, tensor in zip(names, outputs, strict=True):
        if not name.startswith("distance"):
            assert 0 <= float(tensor.min()) and float(tensor.max()) <= 1


def test_box_level_uses_the_short_side():
    boxes = torch.tensor([[0, 0, 20, 300], [0, 0, 60, 300], [0, 0, 120, 130.0]])
    assert box_level(boxes).tolist() == [0, 1, 2]


def test_grid_points_are_cell_centres():
    points = grid_points(2, 3, 8, torch.device("cpu"))
    assert points[0].tolist() == [4.0, 4.0] and points[-1].tolist() == [20.0, 12.0]


def _sizes(h, w):
    return [(h // s, w // s) for s in STRIDES]


def test_a_thin_text_column_gets_points_inside_it_on_the_fine_level():
    box = torch.tensor([[40.0, 16.0, 60.0, 240.0]])  # 20 x 224 px column
    targets = assign_targets(box, _sizes(256, 128))
    pos = targets.labels
    assert pos.any()
    assert (targets.strides[pos] == 8).all()
    p = targets.points[pos]
    assert ((p[:, 0] > 40) & (p[:, 0] < 60) & (p[:, 1] > 16) & (p[:, 1] < 240)).all()


def test_a_point_in_two_boxes_belongs_to_the_smaller_one():
    big = [0.0, 0.0, 38.0, 64.0]
    small = [8.0, 8.0, 32.0, 32.0]
    targets = assign_targets(torch.tensor([big, small]), _sizes(64, 64))
    point = torch.tensor([20.0, 20.0])
    index = int(((targets.points - point).abs().sum(1)).argmin())
    assert targets.labels[index]
    assert targets.boxes[index].tolist() == small


def test_a_tiny_box_still_gets_one_positive_point():
    box = torch.tensor([[9.0, 9.0, 11.0, 11.0]])  # no cell centre falls inside it
    targets = assign_targets(box, _sizes(32, 32))
    assert int(targets.labels.sum()) == 1


def test_a_thin_column_point_outside_the_box_still_trains_the_box():
    # Regression: a fallback point outside its box had centerness 0, which
    # zeroed its box loss and centerness target.
    boxes = [torch.tensor([[30.0, 2.0, 36.0, 60.0]])]  # 6 px wide
    targets = assign_targets(boxes[0], _sizes(64, 64))
    assert int(targets.fallback.sum()) == 1
    torch.manual_seed(0)
    out = TextDetector(SMALL).train()(torch.rand(1, 1, 64, 64))
    losses = detector_loss(out, boxes, torch.zeros(1, 64, 64, dtype=torch.uint8))
    assert float(losses["box"]) > 0  # the old code gave exactly 0


def test_a_tiny_box_whose_nearest_point_is_taken_gets_the_next_one():
    big = [0.0, 0.0, 30.0, 30.0]
    tiny = [13.0, 13.0, 15.0, 15.0]  # nearest point (12,12) or (20,12) belongs to big
    targets = assign_targets(torch.tensor([big, tiny]), _sizes(64, 64))
    assigned = targets.boxes[targets.labels]
    assert any(box.tolist() == tiny for box in assigned)


def test_no_boxes_means_no_positive_points():
    targets = assign_targets(torch.zeros(0, 4), _sizes(32, 32))
    assert not targets.labels.any()


def test_centerness_is_one_in_the_middle_and_low_near_an_edge():
    box = torch.tensor([[0.0, 0.0, 40.0, 40.0]] * 2)
    points = torch.tensor([[20.0, 20.0], [1.0, 20.0]])
    c = centerness_target(points, box)
    assert c[0] == pytest.approx(1.0) and c[1] < 0.2


def test_decode_turns_distances_into_a_box():
    box = decode(torch.tensor([[10.0, 20.0]]), torch.tensor([[2.0, 3.0, 4.0, 5.0]]))
    assert box.tolist() == [[8.0, 17.0, 14.0, 25.0]]


def test_mask_loss_skips_ignore_pixels():
    masks = torch.full((1, 8, 8), BACKGROUND, dtype=torch.uint8)
    masks[0, :4] = IGNORE
    masks[0, 6, 6] = TEXT
    logits = torch.zeros(1, 1, 8, 8)
    base = mask_loss(logits, masks)
    logits[0, 0, :4] = 50.0  # wild guesses where the label is "don't know"
    changed = mask_loss(logits, masks)
    assert torch.allclose(base[0], changed[0]) and torch.allclose(base[1], changed[1])


def test_detector_loss_is_finite_and_trains(model):
    torch.manual_seed(1)
    images = torch.rand(2, 1, 64, 64)
    boxes = [torch.tensor([[8.0, 8.0, 24.0, 56.0]]), torch.zeros(0, 4)]
    masks = torch.zeros(2, 64, 64, dtype=torch.uint8)
    masks[0, 8:56, 8:24] = TEXT
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(15):
        losses = detector_loss(model(images), boxes, masks)
        assert all(math.isfinite(float(v.detach())) for v in losses.values())
        first = first if first is not None else float(losses["total"].detach())
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
    assert float(losses["total"].detach()) < first


def test_prepare_page_resizes_pads_white_to_a_multiple_of_32():
    gray = np.zeros((1170, 827), np.uint8)
    page = prepare_page(gray, 1024)
    assert page.image.shape[0] % 32 == 0 and page.image.shape[1] % 32 == 0
    assert page.scale == pytest.approx(1024 / 1170)
    assert page.image[:, round(827 * page.scale):].min() == 1.0  # white padding
    assert page.image.dtype == np.float32 and page.image.max() <= 1.0


def _maps(h=64, w=64):
    scores = [np.zeros((h // s, w // s), np.float32) for s in STRIDES]
    distances = [np.zeros((4, h // s, w // s), np.float32) for s in STRIDES]
    ctr = [np.ones((h // s, w // s), np.float32) for s in STRIDES]
    return scores, distances, ctr


def test_decode_boxes_finds_a_box_and_nms_drops_duplicates():
    scores, distances, ctr = _maps()
    scores[0][2, 2] = 0.9      # centre (20, 20)
    distances[0][:, 2, 2] = [10, 10, 10, 10]
    scores[0][2, 3] = 0.8      # centre (28, 20): almost the same box
    distances[0][:, 2, 3] = [18, 10, 2, 10]
    boxes, conf = decode_boxes(scores, distances, ctr)
    assert boxes.tolist() == [[10.0, 10.0, 30.0, 30.0]]
    assert conf[0] == pytest.approx(math.sqrt(0.9))


def test_decode_boxes_with_nothing_above_threshold_is_empty():
    boxes, conf = decode_boxes(*_maps())
    assert boxes.shape == (0, 4) and conf.shape == (0,)


def test_to_page_scales_back_and_clips():
    page = prepare_page(np.zeros((100, 50), np.uint8), 200)  # scale 2
    boxes = np.array([[-10.0, 20.0, 60.0, 400.0]], np.float32)
    mask = np.zeros(page.image.shape, np.float32)
    result = to_page(page, boxes, np.array([0.7], np.float32), mask)
    assert result.boxes.tolist() == [[0.0, 10.0, 30.0, 100.0]]
    assert result.mask.shape == (100, 50)


def test_lr_warms_up_then_decays_to_one_percent():
    assert lr_factor(0, 1000, 100) == pytest.approx(0.01)
    assert lr_factor(99, 1000, 100) == pytest.approx(1.0)
    assert lr_factor(1000, 1000, 100) == pytest.approx(0.01)
    assert lr_factor(550, 1000, 100) == pytest.approx(0.505)


def test_raise_open_file_limit_raises_the_soft_limit_only():
    resource = pytest.importorskip("resource")  # not on Windows
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        low = 256 if hard == resource.RLIM_INFINITY else min(256, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (low, hard))
        raise_open_file_limit(4096)
        new_soft, new_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        assert new_hard == hard
        assert new_soft == (4096 if hard == resource.RLIM_INFINITY else min(4096, hard))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def _per_image_reference_loss(out, boxes, masks):
    """The original image-by-image loss, kept to check the batched one."""
    import torch.nn.functional as F
    from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

    sizes = [tuple(t.shape[-2:]) for t in out.scores]

    def flat(levels, i):
        return torch.cat([t[i].flatten(1).transpose(0, 1) for t in levels]).float()

    score_sum = box_sum = ctr_sum = 0.0
    positives, weight_sum = 0, 0.0
    for i, image_boxes in enumerate(boxes):
        t = assign_targets(image_boxes, sizes)
        score_sum += sigmoid_focal_loss(flat(out.scores, i).squeeze(1), t.labels.float(),
                                        reduction="sum")
        pos = t.labels
        positives += int(pos.sum())
        if pos.any():
            points, gt = t.points[pos], t.boxes[pos]
            ctr_target = torch.where(t.fallback[pos], 1.0, centerness_target(points, gt))
            giou = generalized_box_iou_loss(decode(points, flat(out.distances, i)[pos]), gt,
                                            reduction="none")
            box_sum += (giou * ctr_target).sum()
            weight_sum += float(ctr_target.sum())
            ctr_sum += F.binary_cross_entropy_with_logits(
                flat(out.centerness, i).squeeze(1)[pos], ctr_target, reduction="sum")
    norm = max(1, positives)
    return {"score": score_sum / norm, "box": box_sum / max(weight_sum, 1e-6),
            "centerness": ctr_sum / norm}


def test_batched_loss_matches_the_per_image_loss_and_precomputed_targets(model):
    from training.detection.model.losses import BatchTargets, image_targets

    torch.manual_seed(3)
    out = model.train()(torch.rand(3, 1, 64, 96))
    boxes = [torch.tensor([[8.0, 8.0, 24.0, 56.0], [40.0, 4.0, 90.0, 60.0]]),
             torch.zeros(0, 4),
             torch.tensor([[30.0, 2.0, 36.0, 60.0], [70.0, 10.0, 72.0, 12.0]])]
    masks = torch.zeros(3, 64, 96, dtype=torch.uint8)
    batched = detector_loss(out, boxes, masks)
    reference = _per_image_reference_loss(out, boxes, masks)
    for key in ("score", "box", "centerness"):
        assert float(batched[key]) == pytest.approx(float(reference[key].detach()), rel=1e-5)
    targets = BatchTargets.stack([image_targets(b, 64, 96) for b in boxes])
    precomputed = detector_loss(out, boxes, masks, targets=targets)
    same = pytest.approx(float(batched["total"].detach()), rel=1e-6)
    assert float(precomputed["total"].detach()) == same


def test_loss_with_no_boxes_in_the_batch_is_finite(model):
    out = model.train()(torch.rand(2, 1, 64, 64))
    losses = detector_loss(out, [torch.zeros(0, 4)] * 2, torch.zeros(2, 64, 64, dtype=torch.uint8))
    assert all(math.isfinite(float(v.detach())) for v in losses.values())
    assert float(losses["box"]) == 0.0
