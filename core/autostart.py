"""Manage launch-at-login via the HKCU Run registry key.

Uses ``HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Run``
which requires no administrator rights. The registered command launches the app
with ``pythonw.exe`` (no console window) when running from source, or the frozen
executable when packaged.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import winreg

from config import APP_NAME

logger = logging.getLogger(__name__)

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def _launch_command() -> str:
    """Build the command string written to the Run key."""
    if getattr(sys, "frozen", False):
        # PyInstaller / packaged build: sys.executable IS the app.
        return f'"{sys.executable}"'

    # Running from source: prefer pythonw.exe so no console window flashes.
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    interpreter = pythonw if pythonw.exists() else exe
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    return f'"{interpreter}" "{main_py}"'


def is_enabled() -> bool:
    """Return True if the app is registered to start at login."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, APP_NAME)
            return bool(value)
    except FileNotFoundError:
        return False
    except Exception:  # noqa: BLE001
        logger.debug("is_enabled check failed", exc_info=True)
        return False


def enable() -> bool:
    """Register the app to start at login. Returns success."""
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE
        ) as key:
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, _launch_command())
        logger.info("Autostart enabled")
        return True
    except Exception:  # noqa: BLE001
        logger.exception("Failed to enable autostart")
        return False


def disable() -> bool:
    """Remove the autostart registration. Returns success (True if absent)."""
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE
        ) as key:
            winreg.DeleteValue(key, APP_NAME)
        logger.info("Autostart disabled")
        return True
    except FileNotFoundError:
        return True
    except Exception:  # noqa: BLE001
        logger.exception("Failed to disable autostart")
        return False


def sync(desired: bool) -> None:
    """Make the registry match the desired autostart state."""
    if desired and not is_enabled():
        enable()
    elif not desired and is_enabled():
        disable()
