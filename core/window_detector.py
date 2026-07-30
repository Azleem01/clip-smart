"""Detect the active window and classify it into a context profile.

The classification drives how the semantic transformer reformats text: a chat
app wants concise casual prose, an editor wants raw/code-preserving output, a
word processor wants clean grammar, etc.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import psutil
import win32gui
import win32process

logger = logging.getLogger(__name__)

# hwnd -> process name. Constructing a psutil.Process costs tens of milliseconds
# and a window's owning process never changes, so resolve each handle once.
# Bounded because window handles are recycled over a long-running session.
_PROC_CACHE: dict[int, str] = {}
_PROC_CACHE_MAX = 256
_PROC_CACHE_LOCK = threading.Lock()

# app_kind values understood by engine/transformer.py
CHAT = "chat"
CODE = "code"
PROSE = "prose"
GENERIC = "generic"

# Lower-cased process name -> app_kind.
_PROCESS_MAP: dict[str, str] = {
    "slack.exe": CHAT,
    "discord.exe": CHAT,
    "teams.exe": CHAT,
    "ms-teams.exe": CHAT,
    "telegram.exe": CHAT,
    "whatsapp.exe": CHAT,
    "code.exe": CODE,
    "devenv.exe": CODE,
    "pycharm64.exe": CODE,
    "idea64.exe": CODE,
    "sublime_text.exe": CODE,
    "windowsterminal.exe": CODE,
    "cmd.exe": CODE,
    "powershell.exe": CODE,
    "winword.exe": PROSE,
    "notepad.exe": PROSE,
    "notepad++.exe": PROSE,
    "onenote.exe": PROSE,
    "outlook.exe": PROSE,
    "chrome.exe": PROSE,
    "msedge.exe": PROSE,
    "firefox.exe": PROSE,
}


@dataclass(frozen=True)
class WindowContext:
    """Snapshot of the foreground window and its inferred purpose."""

    hwnd: int
    title: str
    process_name: str
    app_kind: str


def get_foreground_hwnd() -> int:
    """Return the handle of the current foreground window (0 if none)."""
    try:
        return int(win32gui.GetForegroundWindow())
    except Exception:  # noqa: BLE001
        logger.exception("GetForegroundWindow failed")
        return 0


def _process_name_for_hwnd(hwnd: int) -> str:
    with _PROC_CACHE_LOCK:
        cached = _PROC_CACHE.get(hwnd)
    if cached is not None:
        return cached

    name = ""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid:
            name = psutil.Process(pid).name()
    except Exception:  # noqa: BLE001
        logger.debug("Could not resolve process for hwnd %s", hwnd, exc_info=True)

    with _PROC_CACHE_LOCK:
        if len(_PROC_CACHE) >= _PROC_CACHE_MAX:
            _PROC_CACHE.clear()
        _PROC_CACHE[hwnd] = name
    return name


def classify(process_name: str, overrides: dict[str, str] | None = None) -> str:
    """Map a process name to an app_kind, honouring user overrides."""
    key = process_name.lower()
    if overrides and key in overrides:
        return overrides[key]
    return _PROCESS_MAP.get(key, GENERIC)


def describe_hwnd(hwnd: int, overrides: dict[str, str] | None = None) -> WindowContext:
    """Build a :class:`WindowContext` for a specific window handle."""
    title = ""
    try:
        title = win32gui.GetWindowText(hwnd) if hwnd else ""
    except Exception:  # noqa: BLE001
        logger.debug("GetWindowText failed for hwnd %s", hwnd, exc_info=True)
    proc = _process_name_for_hwnd(hwnd)
    return WindowContext(
        hwnd=hwnd,
        title=title,
        process_name=proc,
        app_kind=classify(proc, overrides),
    )


def get_active_window(overrides: dict[str, str] | None = None) -> WindowContext:
    """Describe the current foreground window."""
    return describe_hwnd(get_foreground_hwnd(), overrides)
