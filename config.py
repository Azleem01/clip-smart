"""Application configuration.

A small typed settings object persisted as JSON under
``%APPDATA%\\ClipSmart\\config.json``. All fields have sane defaults so a
fresh install works with zero configuration.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

logger = logging.getLogger(__name__)

APP_NAME = "ClipSmart"

# Tests (and anyone wanting a portable install) can redirect all app state by
# setting this before import.
_HOME_ENV = "CLIPSMART_HOME"


def app_data_dir() -> Path:
    """Return (and create) the per-user data directory for the app."""
    override = os.environ.get(_HOME_ENV)
    if override:
        path = Path(override)
    else:
        base = os.environ.get("APPDATA") or str(Path.home())
        path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_path() -> Path:
    """Path of the settings file. Resolved lazily so ``CLIPSMART_HOME`` works."""
    return app_data_dir() / "config.json"


@dataclass
class Settings:
    """User-tunable settings for the smart clipboard."""

    hotkey: str = "<ctrl>+<alt>+v"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2"
    ocr_enabled: bool = True
    ocr_languages: list[str] = field(default_factory=lambda: ["en"])
    # Downscale cap before OCR inference (storage cap is separate). Shrinking
    # too aggressively is what makes the recognizer misread small body text, so
    # this is generous — capture-time OCR runs in the background anyway.
    ocr_max_side: int = 2600
    # Which OCR engine to use: "auto" prefers the built-in Windows engine and
    # falls back to easyocr; "windows" / "easyocr" force one.
    ocr_backend: str = "auto"
    # easyocr only (Windows OCR reports no per-word confidence). This DISCARDS
    # text — every dropped box is a word missing from the paste — so it is not a
    # quality knob. Measured confidences for perfectly legible words ran as low
    # as 0.41, so keep this far below that; it exists only to drop obvious noise.
    ocr_min_confidence: float = 0.10
    autostart: bool = True
    history_limit: int = 25
    enabled: bool = True
    request_timeout: float = 20.0
    ollama_keep_alive: str = "30m"  # keep the model resident between pastes

    # ------------------------------------------------------------ latency knobs
    # OCR images when they are *copied* rather than when they are pasted, so the
    # text is already sitting in history by the time you press the hotkey. This
    # is what makes pasting a screenshot instant.
    ocr_on_capture: bool = True
    # Cap on a *background* (prefetch) transform. Nothing waits on this.
    transform_budget_ms: int = 8000
    # How long a paste is willing to block on an in-flight transform before
    # giving up and pasting the un-cleaned text. Kept under the ~250ms
    # threshold where an interaction stops feeling immediate.
    transform_wait_ms: int = 250
    # After a connection failure, skip Ollama entirely for this long instead of
    # re-paying the connect timeout on every single paste.
    ollama_probe_interval_s: float = 60.0
    # Upper bound on waiting for focus to return to the target window before
    # synthesizing Ctrl+V. Polled, so the typical cost is far below this.
    paste_settle_max_s: float = 0.12

    # LLM cleanup earns its keep on OCR output (which really does contain
    # artifacts to repair) but not on text the user copied deliberately, where
    # any rewrite is corruption. Off by default; Shift-paste is still raw either
    # way.
    clean_text_clips: bool = False

    # Optional per-process context overrides, e.g. {"myeditor.exe": "code"}.
    app_kind_overrides: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Settings":
        """Load settings from disk, tolerating missing/extra/corrupt fields."""
        path = config_path()
        try:
            if path.exists():
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise TypeError(f"config root is {type(raw).__name__}, expected object")
                known = {f.name for f in fields(cls)}
                clean = {k: v for k, v in raw.items() if k in known}
                return cls(**clean)
        except Exception:  # noqa: BLE001 - never let bad config crash startup
            logger.exception("Failed to load config; using defaults")
        return cls()

    def save(self) -> None:
        """Persist settings to disk (atomically, so a crash can't truncate it)."""
        path = config_path()
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to save config")
            tmp.unlink(missing_ok=True)
