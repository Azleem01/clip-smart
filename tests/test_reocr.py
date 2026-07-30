"""Tests for re-reading clips when a better OCR backend becomes available.

``_needs_reread`` is exercised through the unbound method against a stub rather
than a real ``ClipSmartApp``, which would need a QApplication and a tray icon.
The logic under test depends only on the stored stamp, the preferred backend and
the retry set.
"""

from __future__ import annotations

from core.history_store import HistoryItem


class _Ocr:
    def __init__(self, backend: str = "windows") -> None:
        self.backend = backend

    def preferred_backend(self) -> str:
        return self.backend


class _App:
    """Enough of ClipSmartApp for the unbound method to run."""

    def __init__(self, backend: str = "windows") -> None:
        self._ocr = _Ocr(backend)
        self._ocr_upgraded: set[str] = set()


def _needs_reread(app: _App, item: HistoryItem) -> bool:
    from main import ClipSmartApp

    return ClipSmartApp._needs_reread(app, item)


def _item(engine: str | None) -> HistoryItem:
    return HistoryItem(
        id="abc123",
        kind="image",
        timestamp=0.0,
        ocr_text="text",
        ocr_state="done",
        ocr_engine=engine,
    )


def test_result_from_the_current_backend_is_left_alone():
    assert _needs_reread(_App("windows"), _item("windows")) is False


def test_result_from_a_weaker_backend_is_re_read():
    assert _needs_reread(_App("windows"), _item("easyocr")) is True


def test_result_from_before_the_stamp_existed_is_re_read():
    assert _needs_reread(_App("windows"), _item(None)) is True


def test_a_clip_is_re_read_at_most_once():
    """The stamp records what *ran*. If Windows OCR is preferred but keeps
    failing over, the stamp stays 'easyocr' and disagrees forever — without the
    retry set that re-reads the whole history on every settings change."""
    app = _App("windows")
    item = _item("easyocr")

    assert _needs_reread(app, item) is True
    app._ocr_upgraded.add(item.id)  # what _schedule_ocr does when it schedules

    for _ in range(5):
        assert _needs_reread(app, item) is False


def test_the_retry_is_tracked_per_item():
    app = _App("windows")
    first, second = _item("easyocr"), _item("easyocr")
    second.id = "def456"

    assert _needs_reread(app, first) is True
    app._ocr_upgraded.add(first.id)
    assert _needs_reread(app, second) is True
