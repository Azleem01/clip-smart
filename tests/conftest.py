"""Shared test fixtures.

Every test runs against a throwaway data directory so nothing here can read or
clobber the user's real ``%APPDATA%\\ClipSmart``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Point CLIPSMART_HOME at a per-test temp directory."""
    home = tmp_path / "ClipSmart"
    home.mkdir()
    monkeypatch.setenv("CLIPSMART_HOME", str(home))
    return home


@pytest.fixture
def store_dir(tmp_path):
    path = tmp_path / "store"
    path.mkdir()
    return path
