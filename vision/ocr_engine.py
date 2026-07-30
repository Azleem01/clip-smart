"""Image → text, via the Windows OCR engine with easyocr as a fallback.

Two backends, one layout stage:

* ``vision.windows_ocr`` — the built-in ``Windows.Media.Ocr`` engine. Preferred:
  it returns word-level boxes, is an order of magnitude faster, and needs no
  model. See that module for why word-level boxes matter.
* easyocr — used when Windows OCR has no engine for the configured languages,
  or when ``ocr_backend`` asks for it. Its ``Reader`` (and torch) is expensive
  to construct, so it is built lazily and only if this path is actually reached;
  a machine served by Windows OCR never imports torch at all.

Both reduce to :class:`~vision.layout.TextBox` and share
:func:`~vision.layout.reconstruct_from_boxes`. All failures return an empty
string so the paste pipeline can fall back to the raw clip.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from vision import windows_ocr
from vision.layout import WORD_BOX_GLUE_GAP, TextBox, reconstruct_from_boxes

logger = logging.getLogger(__name__)

WINDOWS = "windows"
EASYOCR = "easyocr"
AUTO = "auto"


@dataclass(frozen=True)
class OcrResult:
    """Text plus the backend that actually produced it.

    The engine name is recorded, not inferred from settings, because the two can
    disagree: a preferred backend that fails to run hands the image to the other
    one. Callers persist this so a later upgrade can tell which stored results
    were read by the weaker engine and are worth redoing.
    """

    text: str
    engine: str


def _to_boxes(detections, min_confidence: float) -> list[TextBox]:
    """Normalize easyocr ``detail=1`` output, dropping low-confidence noise.

    Each detection is ``(quad, text, confidence)`` where ``quad`` is four
    ``(x, y)`` corners — not necessarily axis-aligned, so take the extremes.
    """
    boxes: list[TextBox] = []
    dropped = 0
    for detection in detections:
        try:
            quad, text, confidence = detection[0], detection[1], detection[2]
            text = (text or "").strip()
            if not text:
                continue
            if confidence is not None and float(confidence) < min_confidence:
                dropped += 1
                continue
            xs = [float(point[0]) for point in quad]
            ys = [float(point[1]) for point in quad]
        except (TypeError, ValueError, IndexError, KeyError):
            # Never let one odd detection cost us the whole screenshot.
            logger.debug("Skipping malformed OCR detection: %r", detection)
            continue
        boxes.append(TextBox(min(xs), min(ys), max(xs), max(ys), text))
    if dropped:
        logger.warning(
            "Dropped %d easyocr box(es) below confidence %.2f — those words are "
            "gone from the paste",
            dropped,
            min_confidence,
        )
    return boxes


def reconstruct_layout(detections, min_confidence: float = 0.0) -> str:
    """Rebuild readable text from easyocr ``detail=1`` detections.

    Thin adapter: normalize easyocr's shape, then hand off to the shared,
    backend-agnostic layout stage.
    """
    return reconstruct_from_boxes(_to_boxes(detections, min_confidence))


class OcrEngine:
    """Image → text, preferring Windows OCR and falling back to easyocr."""

    def __init__(
        self,
        languages: list[str] | None = None,
        gpu: bool | None = None,
        max_side: int = 2600,
        min_confidence: float = 0.10,
        backend: str = AUTO,
    ) -> None:
        self._languages = languages or ["en"]
        self._gpu = gpu  # None = autodetect on first use (off the main thread)
        self._max_side = max_side
        self._min_confidence = min_confidence
        self._backend = backend
        self._reader = None  # type: ignore[var-annotated]
        # Warmup and a capture-time OCR both run in the executor pool, so two
        # threads can reach _ensure_reader at once. Without this lock they each
        # build their own Reader — two torch model loads, twice the memory.
        self._reader_lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._reader is not None

    def reconfigure(
        self,
        languages: list[str] | None = None,
        max_side: int | None = None,
        min_confidence: float | None = None,
        backend: str | None = None,
    ) -> None:
        """Apply changed settings. Rebuilds the reader only if languages changed."""
        if max_side is not None:
            self._max_side = max_side
        if min_confidence is not None:
            self._min_confidence = min_confidence
        if backend is not None:
            self._backend = backend
        if languages and languages != self._languages:
            self._languages = languages
            # Dropping the reader is enough; _ensure_reader rebuilds it lazily
            # on the next background OCR call, never on the Qt thread.
            self._reader = None
            logger.info("OCR languages changed to %s; reader will rebuild", languages)

    def _ensure_reader(self) -> bool:
        """Construct the reader on first use. Returns True if usable.

        Serialized: the second caller waits for the first to finish building
        rather than starting a competing load of the same model.
        """
        if self._reader is not None:
            return True
        with self._reader_lock:
            if self._reader is not None:  # built while we waited for the lock
                return True
            if self._gpu is None:
                # Deferred so importing torch (slow) never happens on the Qt
                # thread; this only runs from a background warmup/OCR call.
                try:
                    import torch

                    self._gpu = bool(torch.cuda.is_available())
                except Exception:  # noqa: BLE001
                    self._gpu = False
            try:
                import easyocr  # imported lazily; pulls in torch

                logger.info(
                    "Initializing easyocr Reader (langs=%s, gpu=%s)…",
                    self._languages,
                    self._gpu,
                )
                self._reader = easyocr.Reader(self._languages, gpu=self._gpu)
                return True
            except Exception:  # noqa: BLE001
                logger.exception("Failed to initialize easyocr")
                return False

    def _use_windows(self) -> bool:
        """Whether the Windows engine should serve this request."""
        if self._backend == EASYOCR:
            return False
        if self._backend == WINDOWS:
            return True
        return windows_ocr.available()

    def preferred_backend(self) -> str:
        """Which backend would serve right now — ``"windows"`` or ``"easyocr"``.

        What a request *should* be served by, which is not always what served
        it: see :class:`OcrResult`. Used to decide whether a stored result was
        produced by a weaker engine than the one now available, and to tell the
        user which path they are on.
        """
        return WINDOWS if self._use_windows() else EASYOCR

    def warmup(self) -> None:
        """Build the easyocr reader and run one throwaway inference now.

        Blocking — call this from a background thread at startup so the
        model load (and its first-run weight download) doesn't stall the
        first real paste. Running one tiny inference also warms up any
        lazy CUDA/MKL kernel init that the first ``readtext`` call pays for.

        A no-op when Windows OCR is serving: there is no model to load, and
        building the reader anyway would import torch for nothing.
        """
        # Logged on both paths, not just the Windows one: a machine silently
        # falling back to easyocr gets an order of magnitude slower and visibly
        # less accurate, and until this line existed nothing said so.
        logger.info("OCR backend: %s", self.preferred_backend())
        if self._use_windows():
            logger.info("Using Windows OCR; skipping easyocr warmup")
            return
        if not self._ensure_reader():
            return
        try:
            dummy = np.zeros((32, 32, 3), dtype=np.uint8)
            self._reader.readtext(dummy, detail=0)
        except Exception:  # noqa: BLE001
            logger.exception("OCR warmup inference failed (non-fatal)")

    def _downscaled(self, image: Image.Image) -> Image.Image:
        """Shrink ``image`` so its longest side is <= max_side, if needed.

        Large screenshots dominate OCR latency, but shrinking is not free
        accuracy-wise: downscaling a 4K screenshot to 1600px drops 14px body
        text to ~6px, which is where the recognizer starts inventing
        characters. The cap is deliberately generous because OCR runs at
        *capture* time in the background, not on the paste path.
        """
        longest = max(image.width, image.height)
        if longest <= self._max_side:
            return image
        scale = self._max_side / longest
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        return image.resize(size, Image.Resampling.LANCZOS)

    def extract_text(self, image: Image.Image) -> str:
        """Return text read from ``image`` ("" on any failure)."""
        return self.extract(image).text

    def extract(self, image: Image.Image) -> OcrResult:
        """Read ``image``, reporting which backend produced the text.

        Tries Windows OCR first, then easyocr. A backend returning ``None``
        means it could not run at all, so the other one gets a turn; an empty
        result from a backend that *did* run is taken at face value.
        """
        if self._use_windows():
            boxes = windows_ocr.extract_boxes(image)
            if boxes is not None:
                # Word-level boxes are precise enough to rejoin split tokens.
                text = reconstruct_from_boxes(boxes, glue_gap=WORD_BOX_GLUE_GAP)
                return OcrResult(text, WINDOWS)
            logger.info("Windows OCR could not run; trying easyocr")
        return OcrResult(self._easyocr_text(image), EASYOCR)

    def _easyocr_text(self, image: Image.Image) -> str:
        if not self._ensure_reader():
            return ""
        try:
            rgb = self._downscaled(image).convert("RGB")
            arr = np.array(rgb)
            # detail=1 keeps the boxes and confidences reconstruct_layout needs;
            # paragraph=False stops easyocr flattening lines into one run. A
            # tighter width_ths than the 0.5 default stops it merging adjacent
            # words into a single recognition unit — that merge is what makes
            # the recognizer drop the space between them.
            detections = self._reader.readtext(
                arr, detail=1, paragraph=False, width_ths=0.25
            )
            return reconstruct_layout(detections, self._min_confidence)
        except Exception:  # noqa: BLE001
            logger.exception("OCR extraction failed")
            return ""
