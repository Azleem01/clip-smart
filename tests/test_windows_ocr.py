"""Tests for the Windows.Media.Ocr backend.

WinRT is stubbed throughout — these run on any machine, including one with no
Windows OCR language pack installed and no ``winrt`` packages at all.

The contract under test is the one the paste path depends on: this module never
raises, and distinguishes "could not run" (``None``, try the other backend) from
"ran and found nothing" (``[]``).
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from vision import windows_ocr


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    windows_ocr.reset_cache()
    yield
    windows_ocr.reset_cache()


def _rect(x, y, w, h):
    return SimpleNamespace(x=x, y=y, width=w, height=h)


def _stub_winrt(monkeypatch, engine):
    """Install a fake ``winrt.windows.media.ocr`` exposing ``engine``."""
    module = SimpleNamespace(
        OcrEngine=SimpleNamespace(try_create_from_user_profile_languages=lambda: engine)
    )
    monkeypatch.setitem(sys.modules, "winrt.windows.media.ocr", module)


def _fake_engine(lines):
    """An engine whose recognize_async(...).get() returns ``lines``."""
    result = SimpleNamespace(lines=lines)
    return SimpleNamespace(
        recognize_async=lambda _bmp: SimpleNamespace(get=lambda: result)
    )


def _line(*words):
    return SimpleNamespace(
        words=[SimpleNamespace(text=t, bounding_rect=_rect(x, y, w, h))
               for t, x, y, w, h in words]
    )


# ------------------------------------------------------------------ availability
def test_unavailable_when_winrt_is_missing(monkeypatch):
    """Setting a module to None in sys.modules makes `import` raise."""
    monkeypatch.setitem(sys.modules, "winrt.windows.media.ocr", None)
    assert windows_ocr.available() is False


def test_unavailable_when_no_language_pack(monkeypatch):
    _stub_winrt(monkeypatch, engine=None)
    assert windows_ocr.available() is False


def test_available_with_an_engine(monkeypatch):
    _stub_winrt(monkeypatch, _fake_engine([]))
    assert windows_ocr.available() is True


def test_probe_is_cached(monkeypatch):
    calls = []

    def _create():
        calls.append(1)
        return _fake_engine([])

    monkeypatch.setitem(
        sys.modules,
        "winrt.windows.media.ocr",
        SimpleNamespace(
            OcrEngine=SimpleNamespace(try_create_from_user_profile_languages=_create)
        ),
    )
    for _ in range(4):
        windows_ocr.available()
    assert len(calls) == 1, "engine creation must not repeat on every clip"


# -------------------------------------------------------------------- extraction
def test_extract_boxes_returns_none_when_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "winrt.windows.media.ocr", None)
    assert windows_ocr.extract_boxes(Image.new("RGB", (4, 4))) is None


def test_extract_boxes_returns_none_on_engine_error(monkeypatch):
    """A crash must mean 'try easyocr', not 'this image has no text'."""
    def _boom(_bmp):
        raise RuntimeError("WinRT exploded")

    _stub_winrt(monkeypatch, SimpleNamespace(recognize_async=_boom))
    assert windows_ocr.extract_boxes(Image.new("RGB", (4, 4))) is None


def test_extract_boxes_flattens_words_with_their_rects(monkeypatch):
    _stub_winrt(monkeypatch, _fake_engine([
        _line(("is", 0, 0, 20, 10), ("a", 24, 0, 8, 10)),
        _line(("test", 0, 20, 30, 10)),
    ]))
    monkeypatch.setattr(windows_ocr, "_to_bitmap", lambda img: object())

    boxes = windows_ocr.extract_boxes(Image.new("RGB", (4, 4)))
    assert [b.text for b in boxes] == ["is", "a", "test"]
    assert (boxes[0].x0, boxes[0].x1) == (0, 20)
    assert (boxes[1].x0, boxes[1].y1) == (24, 10)


def test_blank_words_are_skipped(monkeypatch):
    _stub_winrt(monkeypatch, _fake_engine([
        _line(("kept", 0, 0, 30, 10), ("   ", 40, 0, 5, 10)),
    ]))
    monkeypatch.setattr(windows_ocr, "_to_bitmap", lambda img: object())
    assert [b.text for b in windows_ocr.extract_boxes(Image.new("RGB", (4, 4)))] == ["kept"]


def test_empty_result_is_a_list_not_none(monkeypatch):
    """An image with no text ran fine; it must not trigger the fallback."""
    _stub_winrt(monkeypatch, _fake_engine([]))
    monkeypatch.setattr(windows_ocr, "_to_bitmap", lambda img: object())
    assert windows_ocr.extract_boxes(Image.new("RGB", (4, 4))) == []


def test_concurrent_recognitions_are_serialized(monkeypatch):
    """The real engine rejects an overlapping call outright with "Another
    RecognizeAsync operation is already running!" — it does not queue. Several
    images are in flight at once whenever history is re-read or two clips are
    copied quickly, and each rejection silently demotes that clip to easyocr.
    """
    import threading

    concurrent = 0
    overlapped = False

    def _recognize(_bmp):
        nonlocal concurrent, overlapped
        concurrent += 1
        overlapped = overlapped or concurrent > 1
        time.sleep(0.02)  # long enough for a racing thread to be seen
        concurrent -= 1
        return SimpleNamespace(get=lambda: SimpleNamespace(lines=[]))

    _stub_winrt(monkeypatch, SimpleNamespace(recognize_async=_recognize))
    monkeypatch.setattr(windows_ocr, "_to_bitmap", lambda img: object())

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                windows_ocr.extract_boxes(Image.new("RGB", (4, 4)))
            )
        )
        for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not overlapped, "two recognitions ran at once"
    # None anywhere would mean a clip was demoted to the weaker backend.
    assert results == [[]] * 6
