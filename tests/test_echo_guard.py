"""Tests for the self-paste echo guard.

Regression cover for: every smart paste wrote its own output back into history,
because setting the clipboard in order to paste fires the same dataChanged
signal we use to record new clips.
"""

from __future__ import annotations

from core.clipboard_manager import EchoGuard


def test_expected_text_is_suppressed():
    guard = EchoGuard()
    guard.expect("cleaned up text")
    assert guard.is_echo("cleaned up text") is True


def test_suppression_survives_a_repeated_clipboard_event():
    """EmptyClipboard + SetClipboardData can raise more than one update."""
    guard = EchoGuard()
    guard.expect("pasted")
    assert guard.is_echo("pasted") is True
    assert guard.is_echo("pasted") is True


def test_other_text_is_not_suppressed():
    guard = EchoGuard()
    guard.expect("pasted")
    assert guard.is_echo("something the user copied") is False


def test_nothing_is_suppressed_before_a_paste():
    assert EchoGuard().is_echo("anything") is False


def test_cancel_stops_suppressing():
    guard = EchoGuard()
    guard.expect("pasted")
    guard.cancel()
    assert guard.is_echo("pasted") is False


def test_suppression_expires_so_a_real_recopy_is_recorded():
    guard = EchoGuard(window_s=0.0)
    guard.expect("pasted", now=0.0)
    assert guard.is_echo("pasted", now=5.0) is False


def test_suppression_holds_inside_the_window():
    guard = EchoGuard(window_s=2.0)
    guard.expect("pasted", now=100.0)
    assert guard.is_echo("pasted", now=101.0) is True
