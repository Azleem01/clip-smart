"""Rolling multi-item clipboard history.

Holds the most recent clips (text and images) in a bounded deque, mirrored to
disk so history survives restarts. Image payloads are stored as PNGs under
``%APPDATA%\\ClipSmart\\thumbs`` (downscaled only if larger than the OCR-safe
cap below, since these files are also what OCR reads); text is stored inline.

Image items carry their OCR result (``ocr_text``/``ocr_state``) so that text is
extracted once, when the image is *copied*, instead of every time it is pasted.
That is what makes pasting a screenshot instant.

Thread-safety: every mutation and every read of the deque takes ``_lock``, so
capture work can run on a worker thread while the flyout reads on the Qt GUI
thread. Disk writes are coalesced onto a dedicated writer thread.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Deque, Iterator, Literal

from PIL import Image

from config import app_data_dir

logger = logging.getLogger(__name__)

ItemKind = Literal["text", "image"]
OcrState = Literal["none", "pending", "done", "failed"]

# Cap, not a target size: large screenshots are downscaled only if they
# exceed this, since the stored file doubles as OCR input (see load_image()).
# 320x320 used to be used here for display purposes, but that resolution is
# far too low for easyocr to read typical screenshot text.
_THUMB_MAX = (2000, 2000)

# Resolution of the fingerprint used to detect duplicate images. Hashing the
# full-resolution pixel buffer meant ~25MB of allocation per clipboard event on
# a 4K screenshot -- and Windows fires several events per copy -- which stalled
# the UI. Sampling 256x256 is ~1000x cheaper and still distinguishes any two
# screenshots we care about telling apart.
_FINGERPRINT_SIZE = (256, 256)

# Coalescing window for history.json writes. Windows publishes one copy under
# several clipboard formats, so writes arrive in bursts.
_SAVE_DEBOUNCE_S = 0.4


@dataclass
class HistoryItem:
    """One clipboard entry retained in history."""

    id: str
    kind: ItemKind
    timestamp: float
    text: str | None = None          # populated when kind == "text"
    thumb_path: str | None = None    # populated when kind == "image"
    image_hash: str | None = None    # dedup fingerprint for image items
    ocr_text: str | None = None      # extracted at capture time, not paste time
    ocr_state: OcrState = "none"
    ocr_engine: str | None = None    # which backend read it; None = unknown/older

    def preview(self, limit: int = 80) -> str:
        """Short human-readable label for the flyout list."""
        if self.kind == "text":
            return _ellipsize(self.text or "", limit) or "(empty)"
        if self.ocr_state == "done" and self.ocr_text:
            return _ellipsize(self.ocr_text, limit)
        if self.ocr_state == "pending":
            return "Image — reading text…"
        return "Image"

    def paste_text(self) -> str:
        """The text this item contributes to a paste ("" if not yet known)."""
        if self.kind == "text":
            return self.text or ""
        return self.ocr_text or ""

    def load_image(self) -> Image.Image | None:
        """Return the stored thumbnail image if this is an image item."""
        if self.kind == "image" and self.thumb_path:
            try:
                with Image.open(self.thumb_path) as handle:
                    return handle.copy()  # detach from the file handle
            except Exception:  # noqa: BLE001
                logger.debug("Could not open thumb %s", self.thumb_path, exc_info=True)
        return None


def _ellipsize(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def fingerprint(image: Image.Image) -> str | None:
    """Cheap perceptual-ish digest used only to drop duplicate clipboard events."""
    try:
        sample = image.resize(_FINGERPRINT_SIZE, Image.Resampling.NEAREST).convert("RGB")
        digest = hashlib.md5(f"{image.size}|{image.mode}|".encode("utf-8"))
        digest.update(sample.tobytes())
        return digest.hexdigest()
    except Exception:  # noqa: BLE001
        logger.debug("Could not fingerprint image", exc_info=True)
        return None


class HistoryStore:
    """Bounded, disk-backed history of recent clips."""

    def __init__(
        self,
        limit: int = 25,
        data_dir: Path | None = None,
        on_evict: Callable[[HistoryItem], None] | None = None,
    ) -> None:
        self._limit = max(1, limit)
        self._items: Deque[HistoryItem] = deque(maxlen=self._limit)
        self._last_image_hash: str | None = None
        self._lock = threading.RLock()
        self._on_evict = on_evict

        base = data_dir or app_data_dir()
        self._thumb_dir = base / "thumbs"
        self._thumb_dir.mkdir(parents=True, exist_ok=True)
        self._history_path = base / "history.json"

        # Writer thread: _save() only flags dirty, so callers on the GUI thread
        # never pay for JSON serialization or disk I/O.
        self._dirty = threading.Event()
        self._stopping = threading.Event()
        self._flushed = threading.Event()
        self._flushed.set()
        self._writer = threading.Thread(
            target=self._writer_loop, name="clipsmart-history-writer", daemon=True
        )

        self._load()
        self._sweep_orphan_thumbs()
        self._writer.start()

    # ------------------------------------------------------------------ access
    def __iter__(self) -> Iterator[HistoryItem]:
        # Newest first. Snapshot under the lock so callers can iterate freely.
        with self._lock:
            return iter(list(self._items)[::-1])

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def latest(self) -> HistoryItem | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def get(self, item_id: str) -> HistoryItem | None:
        with self._lock:
            for item in self._items:
                if item.id == item_id:
                    return item
        return None

    @property
    def limit(self) -> int:
        return self._limit

    def set_limit(self, limit: int) -> None:
        """Resize the history, unlinking thumbs of anything that falls off."""
        limit = max(1, limit)
        with self._lock:
            if limit == self._limit:
                return
            self._limit = limit
            current = list(self._items)
            for item in current[:-limit]:  # empty when limit >= len(current)
                self._discard(item)
            self._items = deque(current[-limit:], maxlen=limit)
        self._save()

    # ------------------------------------------------------------------ mutate
    def add_text(self, text: str) -> HistoryItem | None:
        """Add a text clip, ignoring blanks and consecutive duplicates."""
        if not text or not text.strip():
            return None
        with self._lock:
            latest = self._items[-1] if self._items else None
            if latest and latest.kind == "text" and latest.text == text:
                return None
            item = HistoryItem(
                id=uuid.uuid4().hex, kind="text", timestamp=time.time(), text=text
            )
            self._append(item)
        return item

    def add_image(self, image: Image.Image) -> HistoryItem | None:
        """Add an image clip, storing a downscaled PNG.

        A single screenshot/copy publishes several clipboard formats on
        Windows (CF_DIB, CF_DIBV5, ...), each firing its own
        ``QClipboard.dataChanged`` -- so this can be called several times in a
        row for the same image. Skip if it matches the last one we stored.
        """
        digest = fingerprint(image)
        with self._lock:
            if digest is not None and digest == self._last_image_hash:
                return None

        try:
            thumb = image.copy()
            thumb.thumbnail(_THUMB_MAX, Image.Resampling.LANCZOS)
            # Screenshots are opaque; forcing RGBA doubled the pixel data and
            # the PNG encode time for no benefit. compress_level=1 trades a
            # larger file for a much faster save on the capture path.
            if thumb.mode not in ("RGB", "RGBA"):
                thumb = thumb.convert("RGBA" if "A" in thumb.getbands() else "RGB")
            thumb_id = uuid.uuid4().hex
            path = self._thumb_dir / f"{thumb_id}.png"
            thumb.save(path, "PNG", compress_level=1)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to store image thumbnail")
            return None

        item = HistoryItem(
            id=thumb_id,
            kind="image",
            timestamp=time.time(),
            thumb_path=str(path),
            image_hash=digest,
            ocr_state="none",
        )
        with self._lock:
            self._last_image_hash = digest
            self._append(item)
        return item

    def set_ocr_result(
        self, item_id: str, text: str, state: OcrState, engine: str | None = None
    ) -> bool:
        """Record an OCR outcome against an item. False if it was evicted.

        ``engine`` is the backend that actually produced ``text``, kept so a
        later upgrade can tell which results predate it.
        """
        with self._lock:
            for item in self._items:
                if item.id == item_id:
                    item.ocr_text = text or None
                    item.ocr_state = state
                    item.ocr_engine = engine
                    break
            else:
                return False
        self._save()
        return True

    def mark_ocr_pending(self, item_id: str) -> None:
        with self._lock:
            for item in self._items:
                if item.id == item_id:
                    item.ocr_state = "pending"
                    return

    def clear(self) -> None:
        with self._lock:
            for item in list(self._items):
                self._discard(item)
            self._items.clear()
            self._last_image_hash = None
        self._save()

    def _append(self, item: HistoryItem) -> None:
        """Append, evicting (and cleaning up) the oldest if we are at capacity.

        Caller must hold ``_lock``.
        """
        if len(self._items) == self._limit:
            self._discard(self._items[0])
        self._items.append(item)
        self._save()

    def _discard(self, item: HistoryItem) -> None:
        """Release the on-disk and in-memory resources backing ``item``."""
        if item.thumb_path:
            try:
                Path(item.thumb_path).unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not unlink thumb %s", item.thumb_path, exc_info=True)
        if self._on_evict is not None:
            try:
                self._on_evict(item)
            except Exception:  # noqa: BLE001
                logger.debug("on_evict callback failed", exc_info=True)

    # ----------------------------------------------------------------- persist
    def _save(self) -> None:
        """Request a write. Returns immediately; the writer thread does the work."""
        self._flushed.clear()
        self._dirty.set()

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until pending writes have landed. Used by tests and shutdown."""
        self._dirty.set()
        return self._flushed.wait(timeout)

    def close(self) -> None:
        self._stopping.set()
        self._dirty.set()
        if self._writer.is_alive():
            self._writer.join(timeout=5.0)

    def _writer_loop(self) -> None:
        while True:
            self._dirty.wait()
            if self._stopping.is_set():
                self._dirty.clear()
                self._write_now()
                self._flushed.set()
                return
            # Coalesce the burst of events a single copy produces.
            time.sleep(_SAVE_DEBOUNCE_S)
            self._dirty.clear()
            self._write_now()
            self._flushed.set()

    def _write_now(self) -> None:
        """Serialize history to disk atomically (tmp file + os.replace).

        A plain write_text truncates first, so being killed mid-write left a
        half-written history.json that failed to parse on next launch.
        """
        tmp = self._history_path.with_suffix(".json.tmp")
        try:
            with self._lock:
                payload = [item.__dict__.copy() for item in self._items]
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self._history_path)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to persist history")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def _load(self) -> None:
        """Read history.json, salvaging as much as possible.

        Every entry is parsed independently: previously a single unparseable
        entry (or one carrying a field from a newer version) raised inside the
        loop and discarded the *entire* history.
        """
        try:
            if not self._history_path.exists():
                return
            raw = json.loads(self._history_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            logger.exception("Could not read history.json; starting empty")
            return

        if not isinstance(raw, list):
            logger.warning("history.json root is not a list; starting empty")
            return

        known = {f.name for f in fields(HistoryItem)}
        skipped = 0
        for entry in raw[-self._limit:]:
            if not isinstance(entry, dict):
                skipped += 1
                continue
            try:
                item = HistoryItem(**{k: v for k, v in entry.items() if k in known})
                if item.kind == "image":
                    # Drop image items whose thumbnail no longer exists.
                    if not item.thumb_path or not Path(item.thumb_path).exists():
                        skipped += 1
                        continue
                    if item.ocr_state == "pending":
                        # OCR was interrupted by a restart; re-run it later.
                        item.ocr_state = "none"
                elif not item.text:
                    skipped += 1
                    continue
                self._items.append(item)
            except Exception:  # noqa: BLE001
                skipped += 1
                logger.debug("Skipping unreadable history entry", exc_info=True)

        if skipped:
            logger.info("Loaded %d history items (%d unreadable)", len(self._items), skipped)

        for item in reversed(self._items):
            if item.kind == "image" and item.image_hash:
                self._last_image_hash = item.image_hash
                break

    def _sweep_orphan_thumbs(self) -> None:
        """Delete thumbnail PNGs no live item references.

        Lowering ``history_limit`` (or any crash between writing a thumb and
        persisting history.json) used to strand these files forever.
        """
        try:
            referenced = {
                Path(item.thumb_path).resolve()
                for item in self._items
                if item.thumb_path
            }
            removed = 0
            for path in self._thumb_dir.glob("*.png"):
                if path.resolve() not in referenced:
                    path.unlink(missing_ok=True)
                    removed += 1
            if removed:
                logger.info("Swept %d orphaned thumbnail(s)", removed)
        except Exception:  # noqa: BLE001
            logger.debug("Thumb sweep failed", exc_info=True)
