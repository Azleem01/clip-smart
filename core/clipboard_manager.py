"""Read/write the Windows clipboard and synthesize a paste.

Reading distinguishes between text (CF_UNICODETEXT) and image (CF_DIB) content
using ``PIL.ImageGrab.grabclipboard``. Writing sets Unicode text. Pasting does
the delicate "focus dance": the flyout steals focus when shown, so before
sending Ctrl+V we must restore the window that was active when the user invoked
the hotkey — otherwise the paste lands in our own popup.

The focus dance used to be a flat ``time.sleep(0.08)`` on the Qt GUI thread.
It is now split into two awaitable halves — :func:`restore_focus` (fire it as
early as possible, so focus travels while text is still being prepared) and
:func:`await_foreground` (poll until the target really is frontmost) — which
typically costs 5-15ms instead of a fixed 80ms and never blocks the GUI thread.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageGrab

import win32api
import win32clipboard
import win32con
import win32gui

logger = logging.getLogger(__name__)

ClipKind = Literal["text", "image", "empty"]

# Retry pacing when another process momentarily owns the clipboard. Windows
# releases it in single-digit milliseconds; 50ms was three times slower than
# necessary on a path we are trying to keep imperceptible.
_CLIPBOARD_RETRIES = 4
_CLIPBOARD_RETRY_S = 0.01

# How often to re-check whether focus has landed on the target window.
_FOREGROUND_POLL_S = 0.004

_VK_V = 0x56
_KEYEVENTF_KEYUP = 0x0002

# Modifiers that must not be held when we synthesize Ctrl+V. The hotkey itself
# is Ctrl+Alt+V, so if the user is still holding the chord when the paste fires,
# the target application would receive Ctrl+Alt+V (or Ctrl+Shift+V) instead of a
# plain paste.
_MODIFIERS_TO_CLEAR = (
    win32con.VK_MENU,     # Alt
    win32con.VK_LMENU,
    win32con.VK_RMENU,
    win32con.VK_SHIFT,
    win32con.VK_LSHIFT,
    win32con.VK_RSHIFT,
    win32con.VK_LWIN,
    win32con.VK_RWIN,
)


@dataclass
class ClipContent:
    """A snapshot of what is currently on the clipboard."""

    kind: ClipKind
    text: str | None = None
    image: Image.Image | None = None


class EchoGuard:
    """Suppresses the clipboard change we cause ourselves when pasting.

    Writing the text to paste raises WM_CLIPBOARDUPDATE, which our own monitor
    then records as a brand-new clip — so every smart paste used to push its
    own output back into history and evict a real clip.

    The suppression is time-bounded rather than one-shot because
    ``EmptyClipboard`` followed by ``SetClipboardData`` can raise more than one
    update, and it expires so that a user genuinely re-copying the same text a
    moment later is still recorded.
    """

    def __init__(self, window_s: float = 2.0) -> None:
        self._window_s = window_s
        self._text: str | None = None
        self._until: float = 0.0

    def expect(self, text: str, *, now: float | None = None) -> None:
        """Declare that we are about to write ``text`` to the clipboard."""
        self._text = text
        self._until = (time.monotonic() if now is None else now) + self._window_s

    def cancel(self) -> None:
        self._text = None
        self._until = 0.0

    def is_echo(self, text: str, *, now: float | None = None) -> bool:
        """True if ``text`` is the write we just made, within the window."""
        if self._text is None or text != self._text:
            return False
        if (time.monotonic() if now is None else now) > self._until:
            self._text = None
            return False
        return True


def read_clipboard() -> ClipContent:
    """Inspect the clipboard and return its text or image payload.

    Images take priority is intentional only when no text is present; most
    "copy text" operations also expose CF_UNICODETEXT which we prefer.
    """
    text = _read_text()
    if text:
        return ClipContent(kind="text", text=text)

    image = _read_image()
    if image is not None:
        return ClipContent(kind="image", image=image)

    return ClipContent(kind="empty")


def _read_text() -> str | None:
    """Return clipboard Unicode text, or ``None`` if unavailable."""
    for _ in range(_CLIPBOARD_RETRIES):  # clipboard can be briefly locked
        try:
            win32clipboard.OpenClipboard()
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                    data = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
                    return data or None
            finally:
                win32clipboard.CloseClipboard()
            return None
        except Exception:  # noqa: BLE001
            time.sleep(_CLIPBOARD_RETRY_S)
    logger.debug("Could not read clipboard text after retries")
    return None


def _read_image() -> Image.Image | None:
    """Return a clipboard image (from CF_DIB or a copied image file)."""
    try:
        grabbed = ImageGrab.grabclipboard()
    except Exception:  # noqa: BLE001
        logger.debug("grabclipboard failed", exc_info=True)
        return None

    if isinstance(grabbed, Image.Image):
        return grabbed
    if isinstance(grabbed, list) and grabbed:
        # A list of file paths was copied; try to open the first image.
        # Image.open is lazy and keeps the file handle open until the data is
        # read, so copy the pixels out and let the handle close.
        try:
            with Image.open(grabbed[0]) as handle:
                return handle.copy()
        except Exception:  # noqa: BLE001
            logger.debug("Copied file was not an openable image", exc_info=True)
    return None


def set_text(text: str) -> bool:
    """Write ``text`` to the clipboard as CF_UNICODETEXT. Returns success."""
    for _ in range(_CLIPBOARD_RETRIES):
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
            finally:
                win32clipboard.CloseClipboard()
            return True
        except Exception:  # noqa: BLE001
            time.sleep(_CLIPBOARD_RETRY_S)
    logger.warning("Failed to set clipboard text")
    return False


def restore_focus(target_hwnd: int | None) -> None:
    """Ask Windows to bring ``target_hwnd`` back to the foreground.

    Returns immediately — the switch is asynchronous. Call this at the *start*
    of the paste pipeline so focus travels while the text is still being
    resolved, then confirm with :func:`await_foreground` before typing.

    ``target_hwnd`` must be the window that was active *before* our flyout took
    focus. We capture it at hotkey time (see main.py) precisely for this.
    """
    if not target_hwnd:
        return
    try:
        win32gui.SetForegroundWindow(target_hwnd)
    except Exception:  # noqa: BLE001
        # SetForegroundWindow can fail if another app holds the focus lock; the
        # paste may still work into whatever is focused, so we continue.
        logger.debug("SetForegroundWindow(%s) failed", target_hwnd, exc_info=True)


async def await_foreground(target_hwnd: int | None, max_wait: float = 0.12) -> bool:
    """Wait (without blocking the event loop) until ``target_hwnd`` is frontmost.

    Returns True if focus landed. On timeout we return False but the caller
    still pastes — into whatever is focused — which preserves the previous
    fail-safe behaviour.
    """
    if not target_hwnd:
        return False
    deadline = time.monotonic() + max_wait
    while True:
        try:
            if win32gui.GetForegroundWindow() == target_hwnd:
                return True
        except Exception:  # noqa: BLE001
            logger.debug("GetForegroundWindow failed", exc_info=True)
            return False
        if time.monotonic() >= deadline:
            logger.debug("Focus did not return to hwnd %s within %.0fms",
                         target_hwnd, max_wait * 1000)
            return False
        await asyncio.sleep(_FOREGROUND_POLL_S)


def send_paste() -> None:
    """Synthesize a clean Ctrl+V into whatever window currently has focus.

    Uses ``keybd_event`` (SendInput under the hood) rather than pynput's
    ``Controller``: pynput shares keyboard state with the GlobalHotKeys listener
    we have running, and its context manager adds avoidable overhead on a path
    measured in milliseconds.
    """
    try:
        # Drop any modifier the user is physically still holding from the
        # hotkey chord, so the target sees Ctrl+V and not Ctrl+Alt+V.
        for vk in _MODIFIERS_TO_CLEAR:
            if win32api.GetAsyncKeyState(vk) & 0x8000:
                win32api.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)

        win32api.keybd_event(win32con.VK_CONTROL, 0, 0, 0)
        win32api.keybd_event(_VK_V, 0, 0, 0)
        win32api.keybd_event(_VK_V, 0, _KEYEVENTF_KEYUP, 0)
        win32api.keybd_event(win32con.VK_CONTROL, 0, _KEYEVENTF_KEYUP, 0)
    except Exception:  # noqa: BLE001
        logger.exception("Synthetic Ctrl+V failed")
