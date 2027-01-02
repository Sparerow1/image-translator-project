"""ImageCanvas: page view with interactive region overlays.

A ``QGraphicsView`` showing the page plus one resizable rectangle per detected
region. Regions can be selected (synced with the ReviewPanel) and drag-resized;
``region_changed`` fires so the backend can re-crop/re-OCR on demand
(``pyside6-ui`` ImageCanvas).
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)

from ..models.enums import RegionKind
from ..models.regions import TextRegion

logger = logging.getLogger(__name__)

_DIALOGUE_PEN = QColor(0, 160, 255)
_SFX_PEN = QColor(255, 140, 0)
_SELECTED_PEN = QColor(0, 220, 120)


class RegionItem(QGraphicsRectItem):
    """A selectable, movable rectangle overlay for one text region."""

    def __init__(self, region: TextRegion) -> None:
        b = region.bbox
        super().__init__(QRectF(b.x, b.y, b.width, b.height))
        self.region_id = region.id
        self.kind = region.kind
        self.orientation = region.orientation
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable, True)
        self._apply_style(selected=False)

    def _apply_style(self, *, selected: bool) -> None:
        color = _SELECTED_PEN if selected else (
            _SFX_PEN if self.kind is RegionKind.SFX else _DIALOGUE_PEN)
        pen = QPen(color)
        pen.setWidth(3 if selected else 2)
        self.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(40 if selected else 0)
        self.setBrush(QBrush(fill))

    def set_selected_style(self, selected: bool) -> None:
        self._apply_style(selected=selected)

    def set_kind(self, kind: RegionKind) -> None:
        self.kind = kind
        self._apply_style(selected=self.isSelected())

    def current_bbox(self) -> tuple[float, float, float, float]:
        rect = self.rect().translated(self.pos())
        return (rect.x(), rect.y(), rect.width(), rect.height())


class ImageCanvas(QGraphicsView):
    """Displays a page and its region overlays."""

    region_selected = Signal(int)            # region_id
    region_changed = Signal(int, object)     # region_id, (x, y, w, h)

    def __init__(self) -> None:
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(self.renderHints())
        self._items: dict[int, RegionItem] = {}
        self._pixmap_item = None
        self.setMinimumSize(320, 320)
        self._scene.selectionChanged.connect(self._on_selection_changed)

    def load_image(self, path: Path) -> None:
        """Show ``path`` and clear any existing overlays."""
        self.clear_regions()
        pixmap = QPixmap(str(path))
        self._scene.clear()
        self._items.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def clear_regions(self) -> None:
        for item in self._items.values():
            self._scene.removeItem(item)
        self._items.clear()

    def set_regions(self, regions: list[TextRegion]) -> None:
        """Replace overlays with one item per region."""
        self.clear_regions()
        for region in regions:
            item = RegionItem(region)
            self._scene.addItem(item)
            self._items[region.id] = item

    def add_region(self, region: TextRegion) -> None:
        """Add or update a single region overlay (streamed preview)."""
        if region.id in self._items:
            self._scene.removeItem(self._items[region.id])
        item = RegionItem(region)
        self._scene.addItem(item)
        self._items[region.id] = item

    def region_count(self) -> int:
        """Number of region overlays currently shown."""
        return len(self._items)

    def select_region(self, region_id: int) -> None:
        item = self._items.get(region_id)
        if item is not None and not item.isSelected():
            self._scene.clearSelection()
            item.setSelected(True)

    def set_region_kind(self, region_id: int, kind: RegionKind) -> None:
        item = self._items.get(region_id)
        if item is not None:
            item.set_kind(kind)

    def _on_selection_changed(self) -> None:
        for region_id, item in self._items.items():
            selected = item.isSelected()
            item.set_selected_style(selected)
            if selected:
                self.region_selected.emit(region_id)
                x, y, w, h = item.current_bbox()
                self.region_changed.emit(region_id, (x, y, w, h))
