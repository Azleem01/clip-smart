"""Frameless clipboard-history flyout, opened by the global hotkey.

A compact Material-style card — Google-blue accent, soft elevation shadow,
generous spacing, real image thumbnails — showing the rolling history
newest-first; choosing an item runs the smart-paste pipeline. The actual
pipeline lives in main.py and is injected as a callback so this widget stays
UI-only.

Interaction:
  * Click / Enter        -> smart paste (transform).
  * Shift+Click / +Enter -> raw paste (skip transform).
  * Esc or focus loss    -> dismiss.

Highlighting a row also fires ``on_prefetch``, which lets main.py start the LLM
cleanup while the user is still deciding — the reason a paste can be immediate
rather than merely fast.
"""

from __future__ import annotations

import logging
from typing import Callable

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.history_store import HistoryItem, HistoryStore

logger = logging.getLogger(__name__)

# Callback signatures.
PasteCallback = Callable[[HistoryItem, bool], None]
PrefetchCallback = Callable[[HistoryItem], None]

_ACCENT = "#8ab4f8"  # Google-blue tuned for a dark surface
_ICON_SIZE = 34
# Rows visible before the list starts scrolling. Without a cap, a full history
# produced a card taller than the screen.
_MAX_VISIBLE_ROWS = 8

_STYLE = f"""
QFrame#card {{
    background-color: #292a2d;
    border: 1px solid #3c4043;
    border-radius: 16px;
}}
QLabel#title {{
    color: #e8eaed;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
    font-weight: 600;
}}
QLabel#hint {{
    color: #9aa0a6;
    font-family: "Segoe UI", sans-serif;
    font-size: 11px;
}}
QListWidget {{
    background-color: transparent;
    color: #e8eaed;
    border: none;
    outline: none;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}}
QListWidget::item {{
    padding: 8px 10px;
    margin: 1px 0px;
    border-radius: 10px;
}}
QListWidget::item:selected {{
    background-color: rgba(138, 180, 248, 0.22);
    color: #e8eaed;
}}
QListWidget::item:hover {{
    background-color: rgba(255, 255, 255, 0.06);
}}
QListWidget::item:disabled {{
    color: #9aa0a6;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 4px 2px;
}}
QScrollBar::handle:vertical {{
    background: #5f6368;
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
"""


def _rounded(pix: QPixmap, radius: int) -> QPixmap:
    """Return ``pix`` clipped to a rounded-rect mask."""
    out = QPixmap(pix.size())
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(0, 0, pix.width(), pix.height(), radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, pix)
    painter.end()
    return out


def _text_icon() -> QIcon:
    """A small document glyph, matching the tray icon's visual language."""
    pix = QPixmap(_ICON_SIZE, _ICON_SIZE)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#3c4043"))
    painter.drawRoundedRect(4, 2, _ICON_SIZE - 8, _ICON_SIZE - 4, 5, 5)
    painter.setPen(QColor(_ACCENT))
    pen = painter.pen()
    pen.setWidth(2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    for y in (12, 18, 24):
        painter.drawLine(9, y, _ICON_SIZE - 9, y)
    painter.end()
    return QIcon(pix)


class Flyout(QWidget):
    """Popup listing clipboard history for smart or raw paste."""

    def __init__(
        self,
        history: HistoryStore,
        on_paste: PasteCallback,
        on_prefetch: PrefetchCallback | None = None,
    ) -> None:
        super().__init__(None)
        self._history = history
        self._on_paste = on_paste
        self._on_prefetch = on_prefetch
        # Per-instance so it can be pruned when history evicts an item; a
        # module-level cache kept icons for deleted thumbnails forever.
        self._thumb_cache: dict[str, QIcon] = {}
        self._text_icon = _text_icon()
        self._reloading = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool  # keep out of the taskbar
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedWidth(380)
        self.setStyleSheet(_STYLE)

        card = QFrame(self)
        card.setObjectName("card")
        shadow = QGraphicsDropShadowEffect(card)
        shadow.setBlurRadius(36)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 140))
        card.setGraphicsEffect(shadow)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 16)
        outer.addWidget(card)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(2)

        title = QLabel("Clipboard history", card)
        title.setObjectName("title")
        layout.addWidget(title)

        hint = QLabel("Click to paste  ·  Shift+Click for raw", card)
        hint.setObjectName("hint")
        layout.addWidget(hint)
        layout.addSpacing(6)

        self._list = QListWidget(card)
        self._list.setIconSize(QSize(_ICON_SIZE, _ICON_SIZE))
        self._list.setSpacing(1)
        # itemActivated only fires on double-click or Enter; a single click
        # just selects the row and leaves the flyout sitting there, forcing
        # keyboard use. Paste on the first click instead, like the native
        # Win+V flyout does.
        self._list.itemClicked.connect(self._activate)
        self._list.currentItemChanged.connect(self._on_selection_changed)
        layout.addWidget(self._list)

    # -------------------------------------------------------------- cache mgmt
    def forget_thumb(self, thumb_path: str) -> None:
        """Drop the cached icon for an evicted history item."""
        self._thumb_cache.pop(thumb_path, None)

    def _image_icon(self, thumb_path: str) -> QIcon:
        """A rounded thumbnail preview, cached per file path."""
        cached = self._thumb_cache.get(thumb_path)
        if cached is not None:
            return cached
        pix = QPixmap(thumb_path)
        if pix.isNull():
            return self._text_icon
        scaled = pix.scaled(
            _ICON_SIZE,
            _ICON_SIZE,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        # Center-crop to a square before rounding the corners.
        x = max(0, (scaled.width() - _ICON_SIZE) // 2)
        y = max(0, (scaled.height() - _ICON_SIZE) // 2)
        cropped = scaled.copy(x, y, _ICON_SIZE, _ICON_SIZE)
        icon = QIcon(_rounded(cropped, 8))
        self._thumb_cache[thumb_path] = icon
        return icon

    # ------------------------------------------------------------------ display
    def show_at_cursor(self) -> None:
        """Populate from history and pop up near the cursor."""
        self._reload()

        pos = QCursor.pos()
        screen = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()

        self.adjustSize()
        # adjustSize() on a hidden widget can leave a stale height, which used
        # to push the card off the bottom of the screen on first open. Clamp
        # against sizeHint too, and re-clamp once the real geometry is known.
        height = max(self.height(), self.sizeHint().height())
        x = max(geo.left() + 8, min(pos.x(), geo.right() - self.width() - 8))
        y = max(geo.top() + 8, min(pos.y(), geo.bottom() - height - 8))
        self.move(x, y)

        self.show()
        self.raise_()
        self.activateWindow()
        self._list.setFocus()

        # Now that the window is mapped, height() is authoritative.
        y = max(geo.top() + 8, min(y, geo.bottom() - self.height() - 8))
        self.move(x, y)

    def refresh_if_visible(self) -> None:
        """Re-render while open (e.g. capture-time OCR finished for a row)."""
        if self.isVisible():
            self._reload()

    def _reload(self) -> None:
        """Rebuild the list, preserving the highlighted row across refreshes."""
        previous = self._current_item_id()
        items = list(self._history)  # newest first
        self._reloading = True
        try:
            self._list.clear()
            for item in items:
                icon = (
                    self._image_icon(item.thumb_path)
                    if item.kind == "image" and item.thumb_path
                    else self._text_icon
                )
                widget_item = QListWidgetItem(icon, item.preview())
                widget_item.setData(Qt.ItemDataRole.UserRole, item.id)
                self._list.addItem(widget_item)

            if not items:
                # Returning without showing anything made the hotkey look
                # broken; say why there is nothing to paste instead.
                empty = QListWidgetItem("No clips yet — copy something first")
                empty.setFlags(Qt.ItemFlag.NoItemFlags)
                self._list.addItem(empty)

            self._apply_height_cap()
        finally:
            self._reloading = False

        if items:
            row = 0
            if previous is not None:
                for i, item in enumerate(items):
                    if item.id == previous:
                        row = i
                        break
            self._list.setCurrentRow(row)

    def _apply_height_cap(self) -> None:
        rows = max(1, self._list.count())
        row_height = self._list.sizeHintForRow(0)
        if row_height <= 0:
            row_height = _ICON_SIZE + 18
        visible = min(rows, _MAX_VISIBLE_ROWS)
        frame = 2 * self._list.frameWidth()
        self._list.setMaximumHeight(visible * (row_height + 2) + frame + 4)

    def _current_item_id(self) -> str | None:
        current = self._list.currentItem()
        if current is None:
            return None
        value = current.data(Qt.ItemDataRole.UserRole)
        return value if isinstance(value, str) else None

    # ------------------------------------------------------------------- events
    def _on_selection_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        """Start the LLM cleanup for the highlighted row, ahead of the click."""
        if self._reloading or current is None or self._on_prefetch is None:
            return
        item_id = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(item_id, str):
            return
        item = self._history.get(item_id)
        if item is None:
            return
        try:
            self._on_prefetch(item)
        except Exception:  # noqa: BLE001
            logger.exception("Prefetch callback failed")

    def _activate(self, widget_item: QListWidgetItem) -> None:
        raw = bool(QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        self._paste(widget_item, raw)

    def _paste(self, widget_item: QListWidgetItem, raw: bool) -> None:
        item_id = widget_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(item_id, str):
            return  # the empty-state placeholder
        item = self._history.get(item_id)
        self.hide()
        if item is not None:
            try:
                self._on_paste(item, raw)
            except Exception:  # noqa: BLE001
                logger.exception("Paste callback failed")

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.hide()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            current = self._list.currentItem()
            if current is not None:
                raw = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                self._paste(current, raw)
            return
        super().keyPressEvent(event)

    def event(self, event) -> bool:  # noqa: N802 (Qt override)
        # Keyboard focus lives on the inner QListWidget, not this top-level
        # widget, so focusOutEvent never fires here. WindowDeactivate does,
        # regardless of which child had focus, so use that to dismiss on
        # click-away.
        if event.type() == QEvent.Type.WindowDeactivate:
            self.hide()
        return super().event(event)
