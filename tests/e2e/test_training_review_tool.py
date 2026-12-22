"""E2E: the test-set review tool (D10).

Builds a real test set from the fake Manga109 export, opens the review
window with pytest-qt, paints and erases with the mouse, approves pages
with the keyboard, and checks the masks and ``review.json`` on disk.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import export_manga109
from training.detection.dataset.splits import make_splits
from training.detection.testset.core import (
    MANUAL_STATUS,
    ReviewStatus,
    TestSet,
    build_hard_set,
    build_test_set,
)
from training.detection.testset.review_tool import MAX_BRUSH, MIN_BRUSH, ReviewWindow

pytestmark = pytest.mark.e2e


@pytest.fixture
def test_set(fake_manga109, tmp_path):
    out = tmp_path / "out"
    splits = make_splits([f"Book{i}" for i in range(5)], val_count=1, test_count=1)
    export_manga109(fake_manga109, out, splits=splits)
    return build_test_set(out, count=4)


@pytest.fixture
def window(qtbot, test_set):
    win = ReviewWindow(test_set)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)
    return win


def _open(qtbot, root, **kwargs):
    """Open a review window on the test set in ``root`` and wait until it is active.

    Keyboard shortcuts only reach the active window, and the window becomes
    active a moment after it is shown.
    """
    win = ReviewWindow(TestSet.load(root), **kwargs)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitUntil(lambda: QApplication.activeWindow() is win, timeout=2000)
    return win


def _view_point(win, x, y):
    return win.canvas.mapFromScene(x, y)


def _drag(qtbot, win, start, end, button):
    viewport = win.canvas.viewport()
    qtbot.mousePress(viewport, button, pos=start)
    qtbot.mouseMove(viewport, pos=QPoint((start.x() + end.x()) // 2,
                                         (start.y() + end.y()) // 2))
    qtbot.mouseMove(viewport, pos=end)
    qtbot.mouseRelease(viewport, button, pos=end)


def _mask_on_disk(test_set, page_id):
    return cv2.imread(str(test_set.mask_path(page_id)), cv2.IMREAD_GRAYSCALE)


def test_window_opens_on_first_unapproved_page(window, test_set):
    assert window.page_id == test_set.records[0].id
    assert "1/4" in window.status_label.text()
    assert "draft" in window.status_label.text()


def test_paint_erase_and_approve_saves_the_mask(qtbot, window, test_set):
    page_id = window.page_id
    # Paint text on empty paper (top-left corner area of the page)...
    _drag(qtbot, window, _view_point(window, 5, 185), _view_point(window, 60, 185),
          Qt.MouseButton.LeftButton)
    assert (window.canvas.mask[183:188, 10:55] == TEXT).all()
    # ...and erase part of it again.
    _drag(qtbot, window, _view_point(window, 40, 185), _view_point(window, 60, 185),
          Qt.MouseButton.RightButton)
    assert (window.canvas.mask[185, 45:55] == BACKGROUND).all()
    qtbot.keyClick(window, Qt.Key.Key_A)

    saved = _mask_on_disk(test_set, page_id)
    assert (saved[185, 10:30] == TEXT).all() and (saved[185, 45:55] == BACKGROUND).all()
    reloaded = TestSet.load(test_set.root)
    assert reloaded.reviews[page_id].status is ReviewStatus.APPROVED
    assert reloaded.reviews[page_id].flagged == []
    assert window.page_id == test_set.records[1].id  # moved on


def test_undo_restores_the_mask_before_the_stroke(qtbot, window):
    before = window.canvas.mask.copy()
    _drag(qtbot, window, _view_point(window, 5, 190), _view_point(window, 50, 190),
          Qt.MouseButton.LeftButton)
    assert not np.array_equal(window.canvas.mask, before)
    window.canvas.undo()
    assert np.array_equal(window.canvas.mask, before)


def test_next_saves_edits_and_previous_shows_them(qtbot, window, test_set):
    page_id = window.page_id
    _drag(qtbot, window, _view_point(window, 5, 190), _view_point(window, 50, 190),
          Qt.MouseButton.LeftButton)
    qtbot.keyClick(window, Qt.Key.Key_N)
    assert window.page_id != page_id
    assert (_mask_on_disk(test_set, page_id)[190, 10:45] == TEXT).all()
    assert test_set.reviews[page_id].status is ReviewStatus.DRAFT  # edited, not approved
    qtbot.keyClick(window, Qt.Key.Key_P)
    assert window.page_id == page_id
    assert (window.canvas.mask[190, 10:45] == TEXT).all()


def test_brush_size_is_clamped_and_mask_can_be_hidden(qtbot, window):
    for _ in range(MAX_BRUSH + 5):
        qtbot.keyClick(window, Qt.Key.Key_BracketRight)
    assert window.canvas.brush == MAX_BRUSH
    for _ in range(MAX_BRUSH + 5):
        qtbot.keyClick(window, Qt.Key.Key_BracketLeft)
    assert window.canvas.brush == MIN_BRUSH
    qtbot.keyClick(window, Qt.Key.Key_M)
    assert not window.canvas._mask_item.isVisible()


def test_flagged_boxes_are_framed(window, test_set):
    review = test_set.reviews[window.page_id]
    assert len(window.canvas._frames) == len(review.flagged)


def test_reopening_skips_approved_pages(qtbot, test_set):
    first = test_set.records[0].id
    test_set.reviews[first].status = ReviewStatus.APPROVED
    test_set.save()
    win = ReviewWindow(TestSet.load(test_set.root))
    qtbot.addWidget(win)
    assert win.page_id == test_set.records[1].id


def test_a_reopened_page_is_shown_first_with_its_boxes_framed(qtbot, test_set):
    for record in test_set.records:
        test_set.reviews[record.id].status = ReviewStatus.APPROVED
        test_set.reviews[record.id].flagged = []
    reopened = test_set.records[2]
    test_set.reopen(reopened.id, list(range(len(reopened.boxes))), "check the tone")
    test_set.save()
    win = _open(qtbot, test_set.root)
    assert win.page_id == reopened.id
    assert len(win.canvas._frames) == len(reopened.boxes)
    qtbot.keyClick(win, Qt.Key.Key_A)
    assert TestSet.load(test_set.root).counts()["approved"] == len(test_set.records)


def _approve_all_but(test_set, keep):
    for record in test_set.records:
        if record.id not in keep:
            test_set.reviews[record.id].status = ReviewStatus.APPROVED
            test_set.reviews[record.id].flagged = []
    test_set.save()


def test_approve_skips_approved_pages_and_wraps_to_the_next_page_to_check(qtbot, test_set):
    # Regression: Approve and Next went to the next page in order, so after
    # one re-opened page the user only saw already-approved pages.
    ids = [record.id for record in test_set.records]
    _approve_all_but(test_set, {ids[0], ids[3]})
    test_set.reopen(ids[3], [0], "framed")
    test_set.save()
    win = _open(qtbot, test_set.root)
    assert win.page_id == ids[0]
    qtbot.keyClick(win, Qt.Key.Key_A)
    assert win.page_id == ids[3]  # skipped the approved pages 1 and 2
    assert len(win.canvas._frames) == 1
    qtbot.keyClick(win, Qt.Key.Key_A)
    assert win.page_id == ids[3]  # nothing left to check: stays put
    assert win.canvas._frames == []  # the approved page's frames are gone
    assert TestSet.load(test_set.root).counts()["approved"] == len(ids)


def test_next_to_check_wraps_around_and_next_still_steps_in_order(qtbot, test_set):
    ids = [record.id for record in test_set.records]
    _approve_all_but(test_set, {ids[1]})
    win = _open(qtbot, test_set.root, start_at_first_unapproved=False)
    win.go(2)
    qtbot.keyClick(win, Qt.Key.Key_U)
    assert win.page_id == ids[1]  # wrapped past the end back to the start
    qtbot.keyClick(win, Qt.Key.Key_N)
    assert win.page_id == ids[2]  # N still steps to the next page in order
    assert TestSet.load(test_set.root).reviews[ids[1]].status is not ReviewStatus.APPROVED


def test_eraser_mode_makes_the_left_button_erase(qtbot, window, test_set):
    # The user's touchpad can't right-drag, so erasing must work with the
    # left button alone.
    left = Qt.MouseButton.LeftButton
    _drag(qtbot, window, _view_point(window, 5, 185), _view_point(window, 60, 185), left)
    assert (window.canvas.mask[185, 10:55] == TEXT).all()
    qtbot.keyClick(window, Qt.Key.Key_E)
    assert window.eraser_action.isChecked() and "ERASING" in window.status_label.text()
    _drag(qtbot, window, _view_point(window, 40, 185), _view_point(window, 60, 185), left)
    assert (window.canvas.mask[185, 45:55] == BACKGROUND).all()
    assert (window.canvas.mask[185, 10:30] == TEXT).all()
    qtbot.keyClick(window, Qt.Key.Key_N)
    assert window.canvas.erase_mode  # stays on when changing pages
    window.eraser_action.trigger()  # the toolbar button switches it back
    assert not window.canvas.erase_mode and "painting" in window.status_label.text()
    _drag(qtbot, window, _view_point(window, 5, 185), _view_point(window, 60, 185), left)
    assert (window.canvas.mask[185, 10:55] == TEXT).all()


# --- Hard-case set: boxes and fills -------------------------------------------

@pytest.fixture
def hard_set(fake_manga109, tmp_path):
    """One fake Manga109 test page plus an outside page with a white-on-black title."""
    out = tmp_path / "out"
    splits = make_splits([f"Book{i}" for i in range(5)], val_count=1, test_count=1)
    export_manga109(fake_manga109, out, splits=splits)
    page = np.full((300, 200), 250, np.uint8)
    cv2.rectangle(page, (20, 20), (180, 80), 0, -1)
    for x in range(40, 170, 30):
        cv2.rectangle(page, (x, 35), (x + 15, 65), 255, -1)
    path = tmp_path / "131.png"
    cv2.imwrite(str(path), page)
    return build_hard_set(out, [], [path])


def _press(qtbot, win, key):
    qtbot.keyClick(win, key)


def test_draw_a_box_fill_it_and_the_box_and_paint_are_saved(qtbot, hard_set):
    win = _open(qtbot, hard_set.root)
    pid = win.page_id
    assert pid == "samples__131" and win.test_set.record(pid).boxes == []
    _press(qtbot, win, Qt.Key.Key_B)
    assert win.canvas.box_mode and "BOX MODE" in win.status_label.text()
    _drag(qtbot, win, _view_point(win, 25, 25), _view_point(win, 176, 76),
          Qt.MouseButton.LeftButton)
    boxes = win.test_set.record(pid).boxes
    assert len(boxes) == 1 and win.selected == 0
    x0, y0, x1, y1 = boxes[0]
    assert abs(x0 - 25) <= 2 and abs(y0 - 25) <= 2 and abs(x1 - 176) <= 2 and abs(y1 - 76) <= 2
    assert (win.canvas.mask == BACKGROUND).all()       # drawing a box paints nothing
    on_disk = TestSet.load(hard_set.root).record(pid)  # the box is saved at once
    assert on_disk.boxes == boxes and on_disk.box_status == [MANUAL_STATUS]

    _press(qtbot, win, Qt.Key.Key_2)                   # fill light letters
    gray = cv2.imread(str(hard_set.image_path(pid)), cv2.IMREAD_GRAYSCALE)
    letters = gray > 128
    letters[:25] = letters[77:] = False
    letters[:, :20] = letters[:, 181:] = False
    assert (win.canvas.mask[letters] == TEXT).mean() > 0.9
    win.canvas.undo()
    assert (win.canvas.mask == BACKGROUND).all()       # a fill is one undo step
    _press(qtbot, win, Qt.Key.Key_2)
    _press(qtbot, win, Qt.Key.Key_A)                   # approve saves the mask
    assert (_mask_on_disk(hard_set, pid)[letters] == TEXT).mean() > 0.9
    assert TestSet.load(hard_set.root).reviews[pid].status is ReviewStatus.APPROVED


def test_click_selects_the_box_and_delete_removes_it_but_keeps_paint(qtbot, hard_set):
    win = _open(qtbot, hard_set.root)
    pid = win.page_id
    win.set_box_mode(True)
    _drag(qtbot, win, _view_point(win, 25, 25), _view_point(win, 176, 76),
          Qt.MouseButton.LeftButton)
    _drag(qtbot, win, _view_point(win, 30, 150), _view_point(win, 90, 200),
          Qt.MouseButton.LeftButton)
    assert len(win.test_set.record(pid).boxes) == 2 and win.selected == 1
    _press(qtbot, win, Qt.Key.Key_3)                   # outlined fill on the empty box: nothing
    qtbot.mouseClick(win.canvas.viewport(), Qt.MouseButton.LeftButton,
                     pos=_view_point(win, 100, 50))
    assert win.selected == 0                           # a click selects, it doesn't draw
    assert len(win.test_set.record(pid).boxes) == 2
    _press(qtbot, win, Qt.Key.Key_2)
    painted = win.canvas.mask.copy()
    assert (painted == TEXT).any()
    _press(qtbot, win, Qt.Key.Key_Delete)
    assert win.selected is None
    assert TestSet.load(hard_set.root).record(pid).boxes == [win.test_set.record(pid).boxes[0]]
    assert len(win.test_set.record(pid).boxes) == 1
    assert np.array_equal(win.canvas.mask, painted)    # paint stays
    qtbot.mouseClick(win.canvas.viewport(), Qt.MouseButton.LeftButton,
                     pos=_view_point(win, 100, 50))
    assert win.selected is None                        # nothing there any more


def test_clear_box_and_fills_need_a_selection(qtbot, hard_set):
    win = _open(qtbot, hard_set.root)
    win.set_box_mode(True)
    _press(qtbot, win, Qt.Key.Key_2)                   # no box selected: nothing happens
    assert (win.canvas.mask == BACKGROUND).all()
    assert "Select a box first" in win.statusBar().currentMessage()
    _drag(qtbot, win, _view_point(win, 25, 25), _view_point(win, 176, 76),
          Qt.MouseButton.LeftButton)
    _press(qtbot, win, Qt.Key.Key_2)
    assert (win.canvas.mask == TEXT).any()
    _press(qtbot, win, Qt.Key.Key_X)
    assert (win.canvas.mask == BACKGROUND).all()


def test_box_mode_off_still_paints_and_every_box_is_framed(qtbot, window, test_set):
    record = test_set.record(window.page_id)
    assert len(window.canvas._box_items) == len(record.boxes)
    assert not window.canvas.box_mode
    _drag(qtbot, window, _view_point(window, 10, 185), _view_point(window, 55, 185),
          Qt.MouseButton.LeftButton)
    assert (window.canvas.mask[185, 10:55] == TEXT).all()
    assert len(test_set.record(window.page_id).boxes) == len(record.boxes)


def test_a_wobbly_click_selects_instead_of_drawing_a_tiny_box(qtbot, hard_set):
    # Regression: zoomed out, a click with a few screen pixels of wobble
    # covered >= MIN_BOX_PX page pixels and drew a tiny new box, so the
    # fill that followed ran on an empty box and did nothing.
    win = _open(qtbot, hard_set.root)
    pid = win.page_id
    win.set_box_mode(True)
    _drag(qtbot, win, _view_point(win, 25, 25), _view_point(win, 176, 76),
          Qt.MouseButton.LeftButton)
    win.select(None)
    win.canvas.resetTransform()
    win.canvas.scale(0.5, 0.5)                         # zoomed out: 1 screen px = 2 page px
    start = _view_point(win, 100, 50)
    _drag(qtbot, win, start, start + QPoint(4, 3), Qt.MouseButton.LeftButton)
    assert len(win.test_set.record(pid).boxes) == 1    # no tiny box
    assert win.selected == 0
    _press(qtbot, win, Qt.Key.Key_2)
    assert (win.canvas.mask == TEXT).any()
    assert "added" in win.statusBar().currentMessage()


def test_a_fill_that_finds_nothing_says_so(qtbot, hard_set):
    win = _open(qtbot, hard_set.root)
    win.set_box_mode(True)
    _drag(qtbot, win, _view_point(win, 30, 150), _view_point(win, 90, 200),
          Qt.MouseButton.LeftButton)                   # plain paper, no letters
    _press(qtbot, win, Qt.Key.Key_1)
    assert (win.canvas.mask == BACKGROUND).all()
    assert "found nothing" in win.statusBar().currentMessage()
    assert not win.canvas.dirty                        # nothing to undo or save


def test_the_first_page_fills_the_window_when_it_opens(qtbot, hard_set):
    # Regression: the first page was fitted before the window had its size,
    # so it opened at a few percent zoom.
    win = _open(qtbot, hard_set.root)
    rect = win.canvas.mapFromScene(win.canvas.sceneRect()).boundingRect()
    viewport = win.canvas.viewport().size()
    assert max(rect.width() / viewport.width(), rect.height() / viewport.height()) > 0.9


def test_the_page_refits_on_resize_until_the_user_zooms(qtbot, hard_set):
    win = _open(qtbot, hard_set.root)

    def fill_share():
        rect = win.canvas.mapFromScene(win.canvas.sceneRect()).boundingRect()
        view = win.canvas.viewport().size()
        return max(rect.width() / view.width(), rect.height() / view.height())

    win.resize(500, 600)                               # e.g. the window manager resizes it
    qtbot.waitUntil(lambda: fill_share() > 0.9, timeout=2000)
    scale = win.canvas.transform().m11()
    win.canvas.scale(2, 2)
    win.canvas._auto_fit = False                       # as after a wheel zoom
    win.resize(900, 1000)
    qtbot.wait(50)
    assert win.canvas.transform().m11() == pytest.approx(scale * 2)   # the user's zoom stays
    win.go_to_next_pending()
    win.go(win.index)                                  # loading a page fits it again
    assert win.canvas._auto_fit and fill_share() > 0.9


def test_a_wheel_zoom_stops_the_auto_fit(qtbot, hard_set):
    win = _open(qtbot, hard_set.root)
    centre = QPointF(win.canvas.viewport().rect().center())
    wheel = QWheelEvent(centre, win.canvas.mapToGlobal(centre), QPoint(0, 0), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(win.canvas.viewport(), wheel)
    zoomed = win.canvas.transform().m11()
    win.resize(500, 600)
    qtbot.wait(50)
    assert win.canvas.transform().m11() == pytest.approx(zoomed)
