"""Tests for the OCR engine wrapper and layout reconstruction.

The easyocr Reader is stubbed out — these cover our own lifecycle, downscaling
and layout logic, not the model. ``reconstruct_layout`` is a pure function, so
the layout tests below need neither torch nor a Reader.
"""

from __future__ import annotations

import threading
import time

from PIL import Image

import pytest

from vision import windows_ocr
from vision.layout import WORD_BOX_GLUE_GAP, TextBox, reconstruct_from_boxes
from vision.ocr_engine import AUTO, EASYOCR, WINDOWS, OcrEngine, reconstruct_layout

# Every layout threshold is relative to the median box height, so the tests use
# one nominal line height and express positions in multiples of it.
H = 20.0


def _det(x0: float, y0: float, text: str, conf: float = 0.9, width: float | None = None):
    """Build one easyocr-shaped ``(quad, text, confidence)`` detection."""
    x1 = x0 + (width if width is not None else len(text) * H * 0.5)
    y1 = y0 + H
    return ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, conf)


class _FakeReader:
    instances = 0

    def __init__(self, slow: float = 0.0):
        _FakeReader.instances += 1
        time.sleep(slow)

    @staticmethod
    def readtext(_arr, **_kwargs):
        return [_det(0, 0, "hello"), _det(0, 3 * H, "world")]


def _engine(**kwargs) -> OcrEngine:
    """An engine pinned to easyocr, so these tests don't depend on the machine
    having a Windows OCR language pack."""
    kwargs.setdefault("backend", EASYOCR)
    engine = OcrEngine(gpu=False, **kwargs)
    engine._reader = _FakeReader()
    return engine


@pytest.fixture
def fake_windows(monkeypatch):
    """Control the Windows backend without needing WinRT installed."""

    class _Backend:
        available = True
        boxes: list | None = []
        calls = 0

        @classmethod
        def install(cls, *, available=True, boxes=None):
            cls.available, cls.boxes, cls.calls = available, boxes, 0
            monkeypatch.setattr(windows_ocr, "available", lambda: cls.available)
            monkeypatch.setattr(windows_ocr, "extract_boxes", cls._extract)
            return cls

        @classmethod
        def _extract(cls, _image):
            cls.calls += 1
            return cls.boxes

    return _Backend


def test_extract_text_reconstructs_lines():
    assert _engine().extract_text(Image.new("RGB", (10, 10))) == "hello\n\nworld"


def test_extract_text_asks_for_boxes_not_paragraphs():
    """paragraph=True is what flattened line breaks into one run of words."""
    seen = {}

    class _Recorder:
        @staticmethod
        def readtext(_arr, **kwargs):
            seen.update(kwargs)
            return []

    engine = _engine()
    engine._reader = _Recorder()
    engine.extract_text(Image.new("RGB", (10, 10)))
    assert seen["detail"] == 1
    assert seen["paragraph"] is False


# ------------------------------------------------------------ backend selection
def _word(x0, text, y0=0.0):
    """A word-level box like the Windows backend produces."""
    return TextBox(x0, y0, x0 + len(text) * H * 0.5, y0 + H, text)


def test_windows_backend_is_preferred_and_torch_is_never_loaded(fake_windows):
    """The whole point: a Windows-OCR machine must not pay for easyocr."""
    fake_windows.install(boxes=[_word(0, "hello"), _word(60, "world")])
    engine = OcrEngine(gpu=False, backend=AUTO)
    before = _FakeReader.instances

    assert engine.extract_text(Image.new("RGB", (10, 10))) == "hello world"
    assert _FakeReader.instances == before, "easyocr Reader must not be built"
    assert engine.ready is False


def test_falls_back_to_easyocr_when_windows_is_unavailable(fake_windows):
    fake_windows.install(available=False)
    engine = _engine(backend=AUTO)
    assert engine.extract_text(Image.new("RGB", (10, 10))) == "hello\n\nworld"
    assert fake_windows.calls == 0, "an unavailable backend shouldn't be called"


def test_falls_back_when_the_windows_engine_errors(fake_windows):
    """None means 'could not run' — that must not paste an empty clip."""
    fake_windows.install(boxes=None)
    engine = _engine(backend=AUTO)
    assert engine.extract_text(Image.new("RGB", (10, 10))) == "hello\n\nworld"
    assert fake_windows.calls == 1


def test_empty_result_from_a_working_backend_is_taken_at_face_value(fake_windows):
    """An image with no text really does read as "" — don't re-run easyocr."""
    fake_windows.install(boxes=[])
    engine = _engine(backend=AUTO)
    assert engine.extract_text(Image.new("RGB", (10, 10))) == ""


def test_backend_easyocr_never_calls_windows(fake_windows):
    fake_windows.install(boxes=[_word(0, "unused")])
    engine = _engine(backend=EASYOCR)
    assert engine.extract_text(Image.new("RGB", (10, 10))) == "hello\n\nworld"
    assert fake_windows.calls == 0


def test_warmup_skips_easyocr_when_windows_serves(fake_windows):
    fake_windows.install(boxes=[])
    before = _FakeReader.instances
    OcrEngine(gpu=False, backend=WINDOWS).warmup()
    assert _FakeReader.instances == before


def test_reconfigure_switches_backend(fake_windows):
    fake_windows.install(boxes=[_word(0, "windows")])
    engine = _engine(backend=EASYOCR)
    assert engine.extract_text(Image.new("RGB", (10, 10))) == "hello\n\nworld"
    engine.reconfigure(backend=WINDOWS)
    assert engine.extract_text(Image.new("RGB", (10, 10))) == "windows"


# ------------------------------------------------------- the reported bug
def test_word_boxes_never_merge_into_one_token():
    """'is a' must not become 'isa' - the bug this backend swap exists to fix."""
    out = reconstruct_from_boxes(
        [_word(0, "is"), _word(24, "a"), _word(40, "far")],
        glue_gap=WORD_BOX_GLUE_GAP,
    )
    assert out == "is a far"


def test_touching_word_boxes_rejoin_a_split_token():
    """Windows OCR splits my_list into three boxes with ~zero gaps."""
    boxes = [
        TextBox(0, 0, 20, H, "my"),
        TextBox(20, 0, 26, H, "_"),
        TextBox(26, 0, 50, H, "list"),
    ]
    assert reconstruct_from_boxes(boxes, glue_gap=WORD_BOX_GLUE_GAP) == "my_list"


def test_glue_is_off_by_default_for_imprecise_boxes():
    """easyocr's gaps can't tell a split token from a word gap, so never glue."""
    boxes = [TextBox(0, 0, 20, H, "the"), TextBox(20, 0, 44, H, "lazy")]
    assert reconstruct_from_boxes(boxes) == "the lazy"


# ------------------------------------------------------------ engine provenance
def test_extract_reports_the_windows_backend(fake_windows):
    fake_windows.install(available=True, boxes=[_word(0, "hi")])
    assert _engine(backend=AUTO).extract(Image.new("RGB", (10, 10))).engine == WINDOWS


def test_extract_reports_the_backend_that_actually_ran(fake_windows):
    """Windows preferred but unable to run: the stamp must say easyocr, or the
    result looks better-sourced than it is and never gets re-read."""
    fake_windows.install(available=True, boxes=None)
    result = _engine(backend=AUTO).extract(Image.new("RGB", (10, 10)))
    assert result.engine == EASYOCR
    assert result.text == "hello\n\nworld"


def test_preferred_backend_follows_availability(fake_windows):
    fake_windows.install(available=True, boxes=[])
    assert _engine(backend=AUTO).preferred_backend() == WINDOWS
    fake_windows.install(available=False, boxes=[])
    assert _engine(backend=AUTO).preferred_backend() == EASYOCR


def test_low_confidence_boxes_survive_the_default_threshold():
    """0.35 was deleting real words; legible text measured as low as 0.41."""
    out = reconstruct_layout([_det(0, 0, "quiet", conf=0.41)], min_confidence=0.10)
    assert out == "quiet"


# --------------------------------------------------------------- layout rebuild
def test_words_on_one_line_get_exactly_one_space():
    out = reconstruct_layout([_det(0, 0, "hello", width=60), _det(70, 0, "world")])
    assert out == "hello world"


def test_stacked_boxes_stay_on_separate_lines():
    out = reconstruct_layout([_det(0, 0, "first"), _det(0, 1.1 * H, "second")])
    assert out == "first\nsecond"


def test_paragraph_gap_becomes_a_blank_line():
    out = reconstruct_layout([_det(0, 0, "para one"), _det(0, 2.5 * H, "para two")])
    assert out == "para one\n\npara two"


def test_column_gutter_is_not_collapsed_to_a_word_space():
    """Two columns on the same row must not read as one sentence."""
    out = reconstruct_layout(
        [_det(0, 0, "left", width=40), _det(500, 0, "right")]
    )
    assert out == "left    right"


def test_touching_boxes_still_get_a_space():
    """Real word gaps run 0.03-0.25h and can even be negative, so a tight gap
    must not be read as a split word — that is what merged whole lines."""
    out = reconstruct_layout([_det(0, 0, "the", width=40), _det(39, 0, "lazy")])
    assert out == "the lazy"


def test_low_confidence_boxes_are_dropped():
    out = reconstruct_layout(
        [_det(0, 0, "good", width=40), _det(60, 0, "9arbage", conf=0.1)],
        min_confidence=0.35,
    )
    assert out == "good"


def test_soft_wrap_hyphen_is_rejoined():
    out = reconstruct_layout([_det(0, 0, "recon-"), _det(0, 1.1 * H, "struction")])
    assert out == "reconstruction"


def test_trailing_hyphen_before_a_capital_is_kept():
    """A real dash isn't a soft wrap, so don't silently swallow it."""
    out = reconstruct_layout([_det(0, 0, "Item -"), _det(0, 1.1 * H, "Notes")])
    assert out == "Item -\nNotes"


# -------------------------------------------------------------------- indenting
# _det's boxes are H*0.5 wide per character, so one character == 10px here and
# the dead zone (_INDENT_MIN_CHARS) sits at 20px.
def test_uniform_left_margin_produces_no_indent():
    """Ordinary prose must come out exactly as it did before indents existed."""
    out = reconstruct_layout([_det(0, 0, "first"), _det(0, 1.1 * H, "second")])
    assert out == "first\nsecond"


def test_ragged_left_edge_stays_flush():
    """Sub-dead-zone jitter is bearing noise, not a margin; indenting on it
    would put stray spaces in front of ordinary paragraphs."""
    out = reconstruct_layout([_det(0, 0, "first"), _det(15, 1.1 * H, "second")])
    assert out == "first\nsecond"


def test_indented_line_keeps_its_margin():
    out = reconstruct_layout([_det(0, 0, "def f():"), _det(40, 1.1 * H, "return 1")])
    assert out == "def f():\n    return 1"


def test_indent_is_relative_to_the_leftmost_line_not_the_image():
    """A tight crop and one with a wide margin must give the same text."""
    tight = reconstruct_layout([_det(0, 0, "a"), _det(40, 1.1 * H, "b")])
    inset = reconstruct_layout([_det(300, 0, "a"), _det(340, 1.1 * H, "b")])
    assert tight == inset == "a\n    b"


def test_an_indented_first_line_keeps_its_indent():
    """A plain .strip() at the end ate this one: the first line lost its indent
    while every line below it kept theirs."""
    out = reconstruct_layout([_det(40, 0, "indented"), _det(0, 1.1 * H, "flush")])
    assert out == "    indented\nflush"


def test_indent_is_capped():
    """One stray far-right detection must not emit a wall of spaces."""
    out = reconstruct_layout([_det(0, 0, "a"), _det(9000, 1.1 * H, "b")])
    assert out == "a\n" + " " * 40 + "b"


def test_soft_wrap_rejoin_drops_the_continuation_indent():
    """The second line was wrapped there, not written there."""
    out = reconstruct_layout([_det(0, 0, "recon-"), _det(40, 1.1 * H, "struction")])
    assert out == "reconstruction"


def test_no_detections_yields_empty_string():
    assert reconstruct_layout([]) == ""


def test_blank_and_malformed_detections_are_skipped():
    out = reconstruct_layout([_det(0, 0, "kept"), ([[0, 0]], "   ", 0.9), "junk"])
    assert out == "kept"


def test_extract_text_returns_empty_on_failure():
    engine = _engine()

    class _Boom:
        @staticmethod
        def readtext(*_a, **_kw):
            raise RuntimeError("model exploded")

    engine._reader = _Boom()
    assert engine.extract_text(Image.new("RGB", (10, 10))) == ""


def test_large_images_are_downscaled():
    engine = _engine(max_side=100)
    out = engine._downscaled(Image.new("RGB", (400, 200)))
    assert max(out.size) == 100
    assert out.size == (100, 50), "aspect ratio should be preserved"


def test_small_images_are_left_alone():
    engine = _engine(max_side=1600)
    original = Image.new("RGB", (50, 20))
    assert engine._downscaled(original) is original


def test_reader_is_built_only_once_under_concurrency():
    """Warmup and a capture-time OCR both run in the executor pool.

    Without the lock they each built their own Reader — two torch model loads.
    """
    _FakeReader.instances = 0
    engine = OcrEngine(gpu=False)

    # Drive the real _ensure_reader with a stubbed easyocr import.
    import sys
    from types import SimpleNamespace

    sys.modules["easyocr"] = SimpleNamespace(
        Reader=lambda langs, gpu=False: _FakeReader(slow=0.05)
    )
    try:
        threads = [threading.Thread(target=engine._ensure_reader) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert _FakeReader.instances == 1
        assert engine.ready is True
    finally:
        sys.modules.pop("easyocr", None)


def test_reconfigure_updates_max_side_without_rebuilding():
    engine = _engine(max_side=800)
    reader = engine._reader
    engine.reconfigure(max_side=400)
    assert engine._max_side == 400
    assert engine._reader is reader, "changing max_side must not drop the model"


def test_reconfigure_updates_min_confidence_without_rebuilding():
    engine = _engine(min_confidence=0.35)
    reader = engine._reader
    engine.reconfigure(min_confidence=0.6)
    assert engine._min_confidence == 0.6
    assert engine._reader is reader


def test_reconfigure_drops_the_reader_when_languages_change():
    engine = _engine(languages=["en"])
    engine.reconfigure(languages=["en", "fr"])
    assert engine._reader is None, "a language change requires a rebuild"
    assert engine.ready is False


def test_reconfigure_with_identical_languages_is_a_no_op():
    engine = _engine(languages=["en"])
    reader = engine._reader
    engine.reconfigure(languages=["en"])
    assert engine._reader is reader
