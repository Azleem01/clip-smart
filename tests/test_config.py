"""Tests for settings loading — it must never be able to crash startup."""

from __future__ import annotations

import json

import pytest

from config import Settings, config_path


def test_defaults_are_usable():
    s = Settings()
    assert s.hotkey == "<ctrl>+<alt>+v"
    assert s.ocr_on_capture is True
    # The paste is only ever allowed to block for a fraction of a second.
    assert 0 < s.transform_wait_ms <= 500
    assert 0 < s.paste_settle_max_s <= 0.5


def test_missing_file_yields_defaults():
    assert not config_path().exists()
    assert Settings.load() == Settings()


def test_round_trip():
    original = Settings(ollama_model="mistral", history_limit=7, transform_wait_ms=120)
    original.save()
    assert Settings.load() == original


def test_save_is_atomic():
    Settings().save()
    assert config_path().exists()
    assert not list(config_path().parent.glob("*.tmp"))


def test_unknown_keys_are_ignored():
    config_path().write_text(
        json.dumps({"ollama_model": "phi3", "removed_in_a_later_version": 1}),
        encoding="utf-8",
    )
    assert Settings.load().ollama_model == "phi3"


def test_partial_config_fills_in_defaults():
    config_path().write_text(json.dumps({"history_limit": 3}), encoding="utf-8")
    loaded = Settings.load()
    assert loaded.history_limit == 3
    assert loaded.hotkey == Settings().hotkey


@pytest.mark.parametrize("content", ["not json at all", "[1, 2, 3]", '"a string"', "null"])
def test_corrupt_config_falls_back_to_defaults(content):
    config_path().write_text(content, encoding="utf-8")
    assert Settings.load() == Settings()
