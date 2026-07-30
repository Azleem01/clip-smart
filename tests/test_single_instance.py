"""Tests for the single-instance guard.

The guard is what stops a second copy — typically an autostart launch alongside
a manual one — from registering the hotkey. A stale copy that keeps serving
pastes runs its *old* code, which is how an easyocr-only build went on serving
for two days after the Windows OCR backend landed.
"""

from __future__ import annotations

import pytest

from core import single_instance


def test_first_acquire_succeeds():
    handle = single_instance.acquire()
    try:
        assert handle is not None
    finally:
        del handle


def test_second_acquire_is_refused():
    first = single_instance.acquire()
    assert first is not None
    try:
        assert single_instance.acquire() is None
    finally:
        del first  # releasing the mutex frees the slot again


def test_a_different_data_dir_gets_its_own_slot(monkeypatch, tmp_path):
    """A portable install, a second checkout, or a test run must not be locked
    out by whatever copy is already running against %APPDATA%."""
    monkeypatch.setenv("CLIPSMART_HOME", str(tmp_path / "one"))
    first = single_instance.acquire()
    assert first is not None
    try:
        monkeypatch.setenv("CLIPSMART_HOME", str(tmp_path / "two"))
        second = single_instance.acquire()
        assert second is not None
    finally:
        del first


def test_the_name_is_session_local_and_stable(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIPSMART_HOME", str(tmp_path))
    name = single_instance._mutex_name()
    assert name.startswith("Local\\")  # Global\\ would need privileges
    assert name == single_instance._mutex_name()


def test_a_broken_guard_fails_open(monkeypatch):
    """Failing closed would refuse to start the app at all; failing open costs
    at most a duplicate instance."""

    def _boom(*_args, **_kwargs):
        raise OSError("no handles")

    monkeypatch.setattr("win32event.CreateMutex", _boom)
    assert single_instance.acquire() is not None


@pytest.mark.parametrize("missing", ["win32event", "win32api", "winerror"])
def test_acquire_never_raises(monkeypatch, missing):
    """However the guard fails, startup must continue."""
    import builtins

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == missing:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert single_instance.acquire() is not None
