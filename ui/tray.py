"""System-tray icon and configuration menu.

Exposes the toggles the user needs without a settings window: enable/disable the
smart-paste hotkey, launch-at-login, OCR, clearing history, opening the config
folder, and quitting. Changes persist immediately via ``Settings.save``.
"""

from __future__ import annotations

import logging
import os
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from config import Settings, app_data_dir
from core import autostart
from core.history_store import HistoryStore

logger = logging.getLogger(__name__)


def _make_icon() -> QIcon:
    """Build a flat Material-style clipboard glyph icon (no asset files needed)."""
    pix = QPixmap(64, 64)
    pix.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#4285f4"))
    painter.drawRoundedRect(12, 10, 40, 48, 8, 8)

    painter.setBrush(QColor("#ffffff"))
    painter.drawRoundedRect(22, 6, 20, 11, 4, 4)

    pen = QPen(QColor("#4285f4"))
    pen.setWidth(4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    for y in (28, 38, 48):
        painter.drawLine(20, y, 44, y)

    painter.end()
    return QIcon(pix)


class Tray:
    """Owns the QSystemTrayIcon and wires its menu to app state."""

    def __init__(
        self,
        settings: Settings,
        history: HistoryStore,
        on_settings_changed: Callable[[], None],
        on_quit: Callable[[], None],
        ocr_backend: Callable[[], str] | None = None,
        cleanup_available: Callable[[], bool] | None = None,
    ) -> None:
        self._settings = settings
        self._history = history
        self._on_settings_changed = on_settings_changed
        self._on_quit = on_quit
        # Callables, not the engine objects: both answers change while the app
        # runs (a backend probe, a circuit breaker opening) and the menu should
        # report the state at the moment it is opened, not at construction.
        self._ocr_backend = ocr_backend
        self._cleanup_available = cleanup_available

        self._tray = QSystemTrayIcon(_make_icon())
        self._tray.setToolTip("Smart Semantic Clipboard")
        self._menu = QMenu()
        self._build_menu()
        self._menu.aboutToShow.connect(self._refresh_status)
        self._tray.setContextMenu(self._menu)
        self._tray.show()

    def _build_menu(self) -> None:
        self._act_enabled = self._add_checkable(
            "Enabled", self._settings.enabled, self._toggle_enabled
        )
        self._act_autostart = self._add_checkable(
            "Start with Windows", autostart.is_enabled(), self._toggle_autostart
        )
        self._act_ocr = self._add_checkable(
            "OCR for images", self._settings.ocr_enabled, self._toggle_ocr
        )
        self._menu.addSeparator()

        model_action = QAction(f"Model: {self._settings.ollama_model}", self._menu)
        model_action.setEnabled(False)
        self._menu.addAction(model_action)
        self._model_action = model_action

        # Both stages can silently degrade — OCR falling back to the slower,
        # less accurate easyocr, or cleanup being skipped entirely because
        # Ollama is unreachable. Neither used to be visible anywhere, so a bad
        # paste looked like a bug in the app rather than a stage being down.
        self._ocr_action = QAction("", self._menu)
        self._ocr_action.setEnabled(False)
        self._menu.addAction(self._ocr_action)

        self._cleanup_action = QAction("", self._menu)
        self._cleanup_action.setEnabled(False)
        self._menu.addAction(self._cleanup_action)
        self._refresh_status()

        clear = QAction("Clear history", self._menu)
        clear.triggered.connect(self._clear_history)
        self._menu.addAction(clear)

        open_cfg = QAction("Open config folder", self._menu)
        open_cfg.triggered.connect(lambda: os.startfile(app_data_dir()))  # noqa: S606
        self._menu.addAction(open_cfg)

        self._menu.addSeparator()
        quit_action = QAction("Quit", self._menu)
        quit_action.triggered.connect(self._on_quit)
        self._menu.addAction(quit_action)

    def _add_checkable(
        self, label: str, checked: bool, slot: Callable[[bool], None]
    ) -> QAction:
        action = QAction(label, self._menu)
        action.setCheckable(True)
        action.setChecked(checked)
        action.toggled.connect(slot)
        self._menu.addAction(action)
        return action

    def _refresh_status(self) -> None:
        """Re-read the live OCR/cleanup state just before the menu is shown."""
        self._ocr_action.setText(f"OCR: {self._probe(self._ocr_backend, 'unknown')}")
        available = self._probe(self._cleanup_available, None)
        if available is None:
            label = "unknown"
        else:
            label = "ready" if available else "unavailable (Ollama unreachable)"
        self._cleanup_action.setText(f"Cleanup: {label}")

    @staticmethod
    def _probe(source: Callable[[], object] | None, default: object) -> object:
        """Call a status callable, never letting the menu fail to open."""
        if source is None:
            return default
        try:
            return source()
        except Exception:  # noqa: BLE001
            logger.debug("Tray status probe failed", exc_info=True)
            return default

    # --------------------------------------------------------------- callbacks
    def _toggle_enabled(self, checked: bool) -> None:
        self._settings.enabled = checked
        self._settings.save()
        self._on_settings_changed()

    def _toggle_autostart(self, checked: bool) -> None:
        self._settings.autostart = checked
        autostart.sync(checked)
        self._settings.save()

    def _toggle_ocr(self, checked: bool) -> None:
        self._settings.ocr_enabled = checked
        self._settings.save()
        self._on_settings_changed()

    def _clear_history(self) -> None:
        self._history.clear()
        self._tray.showMessage(
            "Smart Clipboard", "History cleared.", QSystemTrayIcon.MessageIcon.Information
        )

    def notify(self, title: str, message: str) -> None:
        self._tray.showMessage(
            title, message, QSystemTrayIcon.MessageIcon.Information, 2500
        )
