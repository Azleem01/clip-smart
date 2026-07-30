"""Multimodal Smart Semantic Clipboard — application entrypoint.

Wires together:
  * a global hotkey (pynput) that captures the *previously active* window and
    opens the history flyout,
  * clipboard monitoring (Qt QClipboard.dataChanged) that feeds the history,
  * the smart-paste pipeline (OCR -> context-aware LLM cleanup -> paste),
  * the system-tray configuration UI,
  * launch-at-login via the HKCU Run key.

Async LLM calls run on the Qt event loop through qasync.

Latency design — the paste itself should do as close to no work as possible:
  * images are OCR'd when they are *copied*, not when they are pasted;
  * the LLM cleanup is prefetched while the flyout is open and the user is
    still deciding, and a paste waits at most ``transform_wait_ms`` for it;
  * focus restoration is kicked off first and confirmed by polling, so it
    overlaps text preparation instead of following it.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QApplication
from pynput import keyboard
from qasync import QEventLoop

# Windows consoles default stdout/stderr to a legacy codepage (cp1252) that
# can't encode characters some dependencies print (e.g. easyocr's progress
# bar uses "█"), crashing the model download with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from config import Settings, app_data_dir
from core import autostart, clipboard_manager, single_instance
from core.history_store import HistoryItem, HistoryStore
from core.window_detector import WindowContext, describe_hwnd, get_foreground_hwnd
from engine.transformer import SemanticTransformer
from ui.flyout import Flyout
from ui.tray import Tray
from vision.ocr_engine import OcrEngine


def _log_handlers() -> list[logging.Handler]:
    handlers: list[logging.Handler] = [
        logging.FileHandler(app_data_dir() / "clipsmart.log", encoding="utf-8")
    ]
    # Under pythonw.exe — which is exactly how autostart launches us — there is
    # no console and sys.stderr is None. A StreamHandler built on None raises
    # inside every emit() call, so only attach one when a stream really exists.
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    return handlers


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=_log_handlers(),
)
logger = logging.getLogger("clipsmart")


class HotkeyBridge(QObject):
    """Marshals the hotkey event from the pynput thread onto the Qt thread.

    ``target_hwnd`` is captured on the pynput thread the instant the hotkey
    fires — before our flyout can steal focus — so the paste can later restore
    the correct window.
    """

    triggered = Signal(int)  # target_hwnd

    def fire(self) -> None:
        hwnd = get_foreground_hwnd()
        self.triggered.emit(hwnd)


class ClipSmartApp:
    """Top-level application object holding all subsystems."""

    def __init__(self, app: QApplication) -> None:
        self._app = app
        self._settings = Settings.load()

        # (item_id, app_kind) -> Task[str], populated by the flyout prefetch.
        self._transform_tasks: dict[tuple[str, str], asyncio.Task[str]] = {}
        self._ocr_tasks: dict[str, asyncio.Task[None]] = {}
        # Items already re-read once because a better backend became available.
        # Bounds the retry: a preferred backend that keeps failing over to the
        # weaker one would otherwise disagree with the stored stamp forever and
        # re-OCR the whole history on every settings change.
        self._ocr_upgraded: set[str] = set()
        self._flyout: Flyout | None = None
        self._closing = False

        self._history = HistoryStore(
            limit=self._settings.history_limit, on_evict=self._on_item_evicted
        )
        self._ocr = OcrEngine(
            languages=self._settings.ocr_languages,
            max_side=self._settings.ocr_max_side,
            min_confidence=self._settings.ocr_min_confidence,
            backend=self._settings.ocr_backend,
        )
        self._transformer = SemanticTransformer(
            base_url=self._settings.ollama_base_url,
            model=self._settings.ollama_model,
            timeout=self._settings.request_timeout,
            keep_alive=self._settings.ollama_keep_alive,
            probe_interval=self._settings.ollama_probe_interval_s,
        )

        self._target_hwnd: int = 0
        self._target_ctx: WindowContext | None = None

        # The clipboard write we make in order to paste must not come back to
        # us as a new clip (see _on_clipboard_changed).
        self._echo = clipboard_manager.EchoGuard()

        self._flyout = Flyout(
            self._history, on_paste=self._paste_item, on_prefetch=self._prefetch_item
        )
        self._tray = Tray(
            settings=self._settings,
            history=self._history,
            on_settings_changed=self._apply_settings,
            on_quit=self.quit,
            ocr_backend=self._ocr.preferred_backend,
            cleanup_available=lambda: self._transformer.available,
        )

        self._bridge = HotkeyBridge()
        # The signal is emitted from the pynput listener thread and the slot
        # touches Qt widgets, so force the hop onto the GUI thread explicitly
        # rather than relying on PySide's auto-connection heuristics.
        self._bridge.triggered.connect(
            self._open_flyout, Qt.ConnectionType.QueuedConnection
        )

        self._wire_clipboard_monitor()
        self._seed_history_from_current_clipboard()

        autostart.sync(self._settings.autostart)

        self._hotkey_listener: keyboard.GlobalHotKeys | None = None
        self._active_hotkey: str = ""
        self._start_hotkey()

        self._tray.notify(
            "Smart Clipboard running",
            f"Press {self._pretty_hotkey()} to open. Native Win+V still works.",
        )

        # Warm the OCR model and the Ollama model concurrently in the
        # background so the *first* real paste isn't stuck paying model-load
        # cost on top of inference — that's the difference between a >1s
        # first paste and a fast one.
        asyncio.ensure_future(self._warmup())

    async def _warmup(self) -> None:
        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        await asyncio.gather(
            loop.run_in_executor(None, self._ocr.warmup),
            self._transformer.warmup(),
            return_exceptions=True,
        )
        logger.info("Warmup finished in %.0fms", (time.monotonic() - t0) * 1000)
        # Anything already in history from a previous run still needs its text —
        # or needs it again, if a better OCR backend has become available since.
        self._schedule_pending_ocr()

    # -------------------------------------------------------------- clipboard
    def _wire_clipboard_monitor(self) -> None:
        clipboard = self._app.clipboard()
        clipboard.dataChanged.connect(self._on_clipboard_changed)

    def _seed_history_from_current_clipboard(self) -> None:
        self._on_clipboard_changed()

    def _on_clipboard_changed(self) -> None:
        """Append whatever is now on the clipboard to history."""
        try:
            content = clipboard_manager.read_clipboard()
            if content.kind == "text" and content.text:
                if self._echo.is_echo(content.text):
                    return  # our own paste bouncing back; not a new clip
                self._history.add_text(content.text)
            elif content.kind == "image" and content.image is not None:
                item = self._history.add_image(content.image)
                if item is not None:
                    self._schedule_ocr(item)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to record clipboard change")

    def _on_item_evicted(self, item: HistoryItem) -> None:
        """History dropped an item — release anything keyed to it."""
        if item.thumb_path and self._flyout is not None:
            self._flyout.forget_thumb(item.thumb_path)
        task = self._ocr_tasks.pop(item.id, None)
        if task is not None and not task.done():
            task.cancel()
        for key in [k for k in self._transform_tasks if k[0] == item.id]:
            stale = self._transform_tasks.pop(key)
            if not stale.done():
                stale.cancel()

    # -------------------------------------------------------------------- OCR
    def _schedule_ocr(self, item: HistoryItem) -> None:
        """Extract text from an image *now*, so pasting it later is instant."""
        if not (self._settings.ocr_enabled and self._settings.ocr_on_capture):
            return
        if item.kind != "image":
            return
        if item.ocr_state == "pending" or item.id in self._ocr_tasks:
            return
        if item.ocr_state == "done":
            if not self._needs_reread(item):
                return
            # Consume the one retry here, where the re-read is actually about to
            # happen — _needs_reread is also used as a plain filter below.
            self._ocr_upgraded.add(item.id)
            logger.info(
                "Re-reading clip %s: stored by %s, now serving %s",
                item.id[:8],
                item.ocr_engine or "an unknown backend",
                self._ocr.preferred_backend(),
            )
        self._history.mark_ocr_pending(item.id)
        self._ocr_tasks[item.id] = asyncio.ensure_future(self._run_ocr(item))

    def _needs_reread(self, item: HistoryItem) -> bool:
        """Whether a finished OCR result is worth redoing on a better backend.

        Results are kept forever, so a clip read by easyocr keeps its misread
        characters long after the Windows engine becomes available — the user
        sees an upgrade that did nothing. Re-read it once, and only once: the
        stamp records what *ran*, so if the preferred backend keeps failing over
        to the weaker one the two never agree and this would loop.
        """
        return (
            item.ocr_engine != self._ocr.preferred_backend()
            and item.id not in self._ocr_upgraded
        )

    def _schedule_pending_ocr(self) -> None:
        for item in self._history:
            if item.kind != "image":
                continue
            if item.ocr_state in ("none", "failed") or self._needs_reread(item):
                self._schedule_ocr(item)

    async def _run_ocr(self, item: HistoryItem) -> None:
        t0 = time.monotonic()
        try:
            image = item.load_image()
            if image is None:
                self._history.set_ocr_result(item.id, "", "failed")
                return
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, self._ocr.extract, image)
            self._history.set_ocr_result(
                item.id,
                result.text,
                "done" if result.text else "failed",
                result.engine,
            )
            logger.info(
                "capture OCR: %.0fms (%d chars, %s)",
                (time.monotonic() - t0) * 1000,
                len(result.text),
                result.engine,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Capture-time OCR failed")
            self._history.set_ocr_result(item.id, "", "failed")
        finally:
            self._ocr_tasks.pop(item.id, None)
            if self._flyout is not None and not self._closing:
                try:
                    self._flyout.refresh_if_visible()
                except RuntimeError:
                    # Qt destroyed the widget underneath us during shutdown.
                    logger.debug("Flyout gone; skipping refresh", exc_info=True)

    # ------------------------------------------------------------------ hotkey
    def _pretty_hotkey(self) -> str:
        return self._settings.hotkey.replace("<", "").replace(">", "").title()

    def _start_hotkey(self) -> None:
        if self._hotkey_listener is not None:
            self._hotkey_listener.stop()
            self._hotkey_listener = None
        try:
            self._hotkey_listener = keyboard.GlobalHotKeys(
                {self._settings.hotkey: self._bridge.fire}
            )
            self._hotkey_listener.start()
            self._active_hotkey = self._settings.hotkey
            logger.info("Hotkey registered: %s", self._settings.hotkey)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to register hotkey %s", self._settings.hotkey)

    def _open_flyout(self, target_hwnd: int) -> None:
        if not self._settings.enabled:
            return
        self._target_hwnd = target_hwnd
        # Resolve the window context here rather than at paste time: it calls
        # into psutil, which is far too slow to sit on the paste path.
        self._target_ctx = describe_hwnd(target_hwnd, self._settings.app_kind_overrides)
        self._flyout.show_at_cursor()

    # ----------------------------------------------------------------- pipeline
    def _context(self) -> WindowContext:
        if self._target_ctx is None:
            self._target_ctx = describe_hwnd(
                self._target_hwnd, self._settings.app_kind_overrides
            )
        return self._target_ctx

    def _should_clean(self, item: HistoryItem) -> bool:
        """Whether this clip should go through the LLM at all.

        OCR output genuinely benefits from cleanup — it has real artifacts to
        repair. Text the user copied deliberately does not: there any rewrite is
        corruption, and a clipboard that quietly edits your text is worse than
        one that does nothing.
        """
        if not self._transformer.available:
            return False
        return item.kind == "image" or self._settings.clean_text_clips

    def _prefetch_item(self, item: HistoryItem) -> None:
        """Start the LLM cleanup for a highlighted item, ahead of the click.

        The user spends a few hundred milliseconds reading the flyout and
        aiming the mouse. Spending that time on the transform is what lets the
        eventual paste be immediate rather than merely fast.
        """
        if not self._settings.enabled or not self._should_clean(item):
            return
        if item.kind == "image" and item.ocr_state != "done":
            return  # nothing to transform yet
        source = item.paste_text()
        if not source:
            return
        key = (item.id, self._context().app_kind)
        if key in self._transform_tasks:
            return
        self._transform_tasks[key] = asyncio.ensure_future(
            self._transform_with_budget(source, key)
        )

    async def _transform_with_budget(self, source: str, key: tuple[str, str]) -> str:
        """Background transform. Nothing blocks on this; it caps its own runtime."""
        try:
            return await asyncio.wait_for(
                self._transformer.transform(source, self._context()),
                timeout=self._settings.transform_budget_ms / 1000,
            )
        except asyncio.TimeoutError:
            logger.info(
                "Prefetch transform exceeded %dms budget", self._settings.transform_budget_ms
            )
            return source
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Prefetch transform failed")
            return source

    def _paste_item(self, item: HistoryItem, raw: bool) -> None:
        """Flyout callback (Qt thread). Schedule the async pipeline."""
        asyncio.ensure_future(self._run_pipeline(item, raw))

    async def _run_pipeline(self, item: HistoryItem, raw: bool) -> None:
        target = self._target_hwnd
        t_start = time.monotonic()
        source_text = ""
        try:
            # Start the focus handover immediately so it overlaps everything
            # below instead of being tacked on at the end.
            clipboard_manager.restore_focus(target)

            source_text = await self._resolve_text(item)
            t_resolve = time.monotonic()
            logger.info("resolve/OCR: %.0fms", (t_resolve - t_start) * 1000)
            if not source_text:
                logger.info("Nothing to paste (empty source text)")
                return

            skip_cleanup = raw or not self._should_clean(item)
            final = source_text if skip_cleanup else await self._cleaned(item, source_text)
            t_transform = time.monotonic()
            logger.info("transform: %.0fms", (t_transform - t_resolve) * 1000)

            await self._deliver(final, target)
            logger.info(
                "paste: %.0fms | total: %.0fms",
                (time.monotonic() - t_transform) * 1000,
                (time.monotonic() - t_start) * 1000,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Pipeline failed; attempting raw fallback")
            # item.text is None for image clips, so fall back to whatever text
            # we did manage to resolve.
            fallback = source_text or item.paste_text()
            if fallback:
                try:
                    await self._deliver(fallback, target)
                except Exception:  # noqa: BLE001
                    logger.exception("Raw fallback paste failed")

    async def _deliver(self, text: str, target: int) -> None:
        """Put ``text`` on the clipboard and press Ctrl+V in the target window."""
        self._echo.expect(text)
        if not clipboard_manager.set_text(text):
            self._echo.cancel()
            return
        await clipboard_manager.await_foreground(
            target, max_wait=self._settings.paste_settle_max_s
        )
        clipboard_manager.send_paste()

    async def _cleaned(self, item: HistoryItem, source_text: str) -> str:
        """Return the transformed text, waiting only briefly for a prefetch.

        Three cases, all bounded:
          * prefetch already finished  -> instant;
          * prefetch still running     -> wait up to ``transform_wait_ms``;
          * Ollama known unreachable   -> return immediately, no network call.
        """
        if not self._transformer.available:
            return source_text

        key = (item.id, self._context().app_kind)
        task = self._transform_tasks.get(key)
        if task is None:
            task = asyncio.ensure_future(self._transform_with_budget(source_text, key))
            self._transform_tasks[key] = task

        if task.done():
            return self._task_result(task, source_text)

        try:
            return await asyncio.wait_for(
                asyncio.shield(task), timeout=self._settings.transform_wait_ms / 1000
            )
        except asyncio.TimeoutError:
            # Let it finish in the background — the result stays cached in case
            # the same clip is pasted again — but don't make the user wait.
            logger.info(
                "Transform not ready within %dms; pasting un-cleaned text",
                self._settings.transform_wait_ms,
            )
            return source_text
        except Exception:  # noqa: BLE001
            logger.exception("Transform failed; pasting un-cleaned text")
            return source_text

    @staticmethod
    def _task_result(task: asyncio.Task[str], fallback: str) -> str:
        if task.cancelled():
            return fallback
        exc = task.exception()
        if exc is not None:
            logger.warning("Cached transform failed (%s)", exc.__class__.__name__)
            return fallback
        return task.result() or fallback

    async def _resolve_text(self, item: HistoryItem) -> str:
        """Get the text to paste: the item's text, or OCR of its image.

        With capture-time OCR this is normally a dictionary lookup. It only
        falls back to running OCR inline if the capture-time pass was disabled,
        never ran, or is still in flight.
        """
        if item.kind == "text":
            return item.text or ""

        if not self._settings.ocr_enabled:
            logger.info("Image item but OCR disabled; skipping")
            return ""

        if item.ocr_state == "done" and item.ocr_text:
            return item.ocr_text

        pending = self._ocr_tasks.get(item.id)
        if pending is not None:
            # Capture-time OCR is already running; join it rather than starting
            # a second, competing pass over the same image.
            try:
                await asyncio.shield(pending)
            except Exception:  # noqa: BLE001
                logger.debug("Joined OCR task failed", exc_info=True)
            return item.ocr_text or ""

        image = item.load_image()
        if image is None:
            return ""
        # easyocr is blocking; run it off the event loop.
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self._ocr.extract, image)
        self._history.set_ocr_result(
            item.id, result.text, "done" if result.text else "failed", result.engine
        )
        return result.text

    # ------------------------------------------------------------------ settings
    def _apply_settings(self) -> None:
        """Re-apply settings that changed via the tray menu or config.json."""
        self._transformer.update(
            base_url=self._settings.ollama_base_url,
            model=self._settings.ollama_model,
            timeout=self._settings.request_timeout,
            keep_alive=self._settings.ollama_keep_alive,
            probe_interval=self._settings.ollama_probe_interval_s,
        )
        self._ocr.reconfigure(
            languages=self._settings.ocr_languages,
            max_side=self._settings.ocr_max_side,
            min_confidence=self._settings.ocr_min_confidence,
            backend=self._settings.ocr_backend,
        )
        self._history.set_limit(self._settings.history_limit)
        if self._settings.hotkey != self._active_hotkey:
            self._start_hotkey()
        if self._settings.ocr_enabled:
            self._schedule_pending_ocr()

    # ---------------------------------------------------------------------- life
    def quit(self) -> None:
        logger.info("Shutting down")
        self._closing = True
        if self._hotkey_listener is not None:
            self._hotkey_listener.stop()
        for task in list(self._ocr_tasks.values()) + list(self._transform_tasks.values()):
            if not task.done():
                task.cancel()
        self._history.close()
        self._app.quit()


def main() -> int:
    # Before anything else, and before any window exists: a second copy must not
    # register the hotkey. The one already running would keep serving pastes —
    # including from a build predating whatever this launch was meant to fix.
    guard = single_instance.acquire()
    if guard is None:
        logger.info("Another ClipSmart instance is already running; exiting")
        return 1

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)  # tray app: no visible main window

    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    # Must stay referenced for the lifetime of the loop: Qt holds only a weak
    # reference to the object behind a bound-method slot, so letting this be
    # collected would silently disconnect the hotkey.
    clip_app = ClipSmartApp(app)
    app.setProperty("clipsmart_app", clip_app)
    # Same reason, different failure: dropping the mutex handle releases the
    # guard and lets a second instance in while this one is still running.
    app.setProperty("clipsmart_guard", guard)

    with loop:
        return loop.run_forever()


if __name__ == "__main__":
    sys.exit(main() or 0)
