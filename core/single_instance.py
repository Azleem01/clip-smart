"""Single-instance guard.

Autostart plus a manual launch is enough to leave two copies of the app running
at once, and the symptom is not "two tray icons" — it is that whichever copy
registered the hotkey first keeps serving pastes. A copy started before an
upgrade goes on running its *old* code from memory indefinitely, so a fixed bug
appears not to be fixed. (That is exactly how a stale easyocr-only build kept
serving pastes for two days after the Windows OCR backend landed.)

A named mutex rather than a lock file: Windows drops the handle when the process
dies for any reason, including a kill, so there is no stale-lock case to detect
and no recovery path to get wrong.
"""

from __future__ import annotations

import hashlib
import logging

from config import APP_NAME, app_data_dir

logger = logging.getLogger(__name__)


def _mutex_name() -> str:
    """A name scoped to the data directory this instance would use.

    Keyed to ``app_data_dir()`` rather than being a constant so that a second
    checkout, a portable install, or a test run under ``CLIPSMART_HOME`` gets
    its own guard instead of being refused startup by the copy already running.
    ``Local\\`` keeps it to the current session; ``Global\\`` would need
    privileges we have no reason to ask for.
    """
    digest = hashlib.md5(str(app_data_dir()).lower().encode("utf-8")).hexdigest()
    return f"Local\\{APP_NAME}-{digest[:16]}"


def acquire() -> object | None:
    """Claim the single-instance slot.

    Returns an opaque handle the caller must keep referenced for the lifetime of
    the process, or ``None`` if another instance already holds it. Returns a
    handle if the guard itself cannot run (no pywin32): failing open costs a
    duplicate instance, while failing closed would refuse to start at all.
    """
    try:
        import win32api
        import win32event
        import winerror
    except ImportError:  # pragma: no cover - pywin32 is a hard dependency
        logger.warning("pywin32 unavailable; skipping single-instance guard")
        return _Unguarded()

    try:
        handle = win32event.CreateMutex(None, False, _mutex_name())
        # CreateMutex returns a valid handle even when the mutex already
        # exists; the last error is the only thing telling the two apart, so it
        # has to be read before anything else can overwrite it.
        already_running = win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS
    except Exception:  # noqa: BLE001 - never block startup on the guard
        logger.exception("Could not create the single-instance mutex")
        return _Unguarded()

    return None if already_running else handle


class _Unguarded:
    """Placeholder handle used when the guard could not be established."""
