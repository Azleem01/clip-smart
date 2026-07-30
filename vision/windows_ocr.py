"""OCR via the Windows built-in engine (``Windows.Media.Ocr``).

Preferred over easyocr because it returns **word-level** bounding boxes. That
matters more than it sounds: easyocr hands back multi-word chunks like
``"long word is a"``, and any missing space *inside* a chunk is produced by its
recognizer before our layout stage ever sees it — which is how "is a" became
"isa". Here the word boundaries come from the engine, so that class of bug is
structurally impossible rather than heuristically unlikely.

It is also far faster (tens of milliseconds against easyocr's hundreds to
thousands) and needs no torch and no model download.

Everything here degrades to "backend unavailable" rather than raising: the
engine is missing on Windows without the language pack, and absent entirely off
Windows.
"""

from __future__ import annotations

import importlib
import logging
import threading

from PIL import Image

from vision.layout import TextBox

logger = logging.getLogger(__name__)

_probe_lock = threading.Lock()
_engine = None  # cached OcrEngine
_probed = False

# The cached engine permits exactly one recognition at a time: a second
# concurrent call fails outright with "Another RecognizeAsync operation is
# already running!". Callers run on an executor pool and several images are
# routinely in flight at once (copying twice quickly, or re-reading history
# after a backend upgrade), so the calls have to be serialized here. Recognition
# is ~20ms and happens off the paste path, so queueing costs nothing that shows.
_recognize_lock = threading.Lock()


def _probe():
    """Import WinRT and create the engine once. Returns the engine or None."""
    global _engine, _probed
    if _probed:
        return _engine
    with _probe_lock:
        if _probed:
            return _engine
        try:
            # import_module rather than a plain import: it resolves through
            # sys.modules, so tests can substitute a stub.
            ocr = importlib.import_module("winrt.windows.media.ocr")

            _engine = ocr.OcrEngine.try_create_from_user_profile_languages()
            if _engine is None:
                logger.info(
                    "Windows OCR has no engine for your profile languages; "
                    "falling back to easyocr"
                )
            else:
                logger.info("Windows OCR engine available")
        except Exception:  # noqa: BLE001 - not Windows, or WinRT missing
            _engine = None
            logger.info("Windows OCR unavailable; falling back to easyocr", exc_info=True)
        _probed = True
        return _engine


def available() -> bool:
    """True if the Windows OCR engine can be used on this machine."""
    return _probe() is not None


def reset_cache() -> None:
    """Forget the cached probe. For tests."""
    global _engine, _probed
    _engine, _probed = None, False


def _to_bitmap(image: Image.Image):
    """Convert a PIL image to a WinRT ``SoftwareBitmap``."""
    imaging = importlib.import_module("winrt.windows.graphics.imaging")
    streams = importlib.import_module("winrt.windows.storage.streams")

    rgba = image.convert("RGBA")
    data = rgba.tobytes("raw", "BGRA")
    buffer = streams.Buffer(len(data))
    # The buffer's memoryview follows `length`, not `capacity`, so this
    # assignment must come first or the view is zero-length.
    buffer.length = len(data)
    memoryview(buffer)[:] = data

    bitmap = imaging.SoftwareBitmap(
        imaging.BitmapPixelFormat.BGRA8, rgba.width, rgba.height
    )
    bitmap.copy_from_buffer(buffer)
    return bitmap


def extract_boxes(image: Image.Image) -> list[TextBox] | None:
    """Recognize ``image``, returning word boxes.

    ``None`` means "this backend could not run, try another one". A list
    (including an empty one) means it ran and that is the honest result.
    """
    engine = _probe()
    if engine is None:
        return None
    try:
        # Blocking wait: callers are already on a background executor thread,
        # so this must not introduce a second event loop. Held for the whole
        # call, not just the await, because the engine rejects an overlapping
        # recognition rather than queueing it (see _recognize_lock).
        with _recognize_lock:
            result = engine.recognize_async(_to_bitmap(image)).get()
    except Exception:  # noqa: BLE001
        logger.exception("Windows OCR failed; falling back")
        return None

    boxes: list[TextBox] = []
    for line in result.lines:
        for word in line.words:
            text = (word.text or "").strip()
            if not text:
                continue
            rect = word.bounding_rect
            boxes.append(
                TextBox(
                    rect.x, rect.y, rect.x + rect.width, rect.y + rect.height, text
                )
            )
    return boxes
