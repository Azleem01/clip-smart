"""Tests for window classification and the process-name cache."""

from __future__ import annotations

import core.window_detector as wd
from core.window_detector import CHAT, CODE, GENERIC, PROSE, classify


def test_known_processes_map_to_their_kind():
    assert classify("slack.exe") == CHAT
    assert classify("Code.exe") == CODE, "matching must be case-insensitive"
    assert classify("winword.exe") == PROSE


def test_unknown_process_is_generic():
    assert classify("something-unheard-of.exe") == GENERIC
    assert classify("") == GENERIC


def test_user_overrides_win():
    assert classify("myeditor.exe", {"myeditor.exe": CODE}) == CODE
    assert classify("slack.exe", {"slack.exe": CODE}) == CODE


def test_process_lookup_is_cached(monkeypatch):
    """psutil.Process costs tens of ms; it must not run on every paste."""
    wd._PROC_CACHE.clear()
    calls = []

    monkeypatch.setattr(
        wd.win32process, "GetWindowThreadProcessId", lambda hwnd: (0, 4242)
    )

    class _FakeProcess:
        def __init__(self, pid):
            calls.append(pid)

        @staticmethod
        def name():
            return "slack.exe"

    monkeypatch.setattr(wd.psutil, "Process", _FakeProcess)

    assert wd._process_name_for_hwnd(99) == "slack.exe"
    assert wd._process_name_for_hwnd(99) == "slack.exe"
    assert wd._process_name_for_hwnd(99) == "slack.exe"
    assert calls == [4242], "process should be resolved exactly once per hwnd"

    wd._PROC_CACHE.clear()


def test_failed_lookup_is_cached_as_empty(monkeypatch):
    wd._PROC_CACHE.clear()

    def _boom(_hwnd):
        raise OSError("no such window")

    monkeypatch.setattr(wd.win32process, "GetWindowThreadProcessId", _boom)
    assert wd._process_name_for_hwnd(7) == ""
    assert classify(wd._process_name_for_hwnd(7)) == GENERIC
    wd._PROC_CACHE.clear()


def test_cache_is_bounded(monkeypatch):
    """Window handles are recycled; the cache must not grow without limit."""
    wd._PROC_CACHE.clear()
    monkeypatch.setattr(
        wd.win32process, "GetWindowThreadProcessId", lambda hwnd: (0, hwnd)
    )
    monkeypatch.setattr(
        wd.psutil, "Process", lambda pid: type("P", (), {"name": lambda self: "x.exe"})()
    )

    for hwnd in range(wd._PROC_CACHE_MAX + 10):
        wd._process_name_for_hwnd(hwnd)

    assert len(wd._PROC_CACHE) <= wd._PROC_CACHE_MAX
    wd._PROC_CACHE.clear()
