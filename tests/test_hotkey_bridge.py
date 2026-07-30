"""The hotkey fires on pynput's thread but must open the flyout on Qt's.

Regression cover for the cross-thread hop in main.py: the pynput listener runs
in its own thread, and touching a QWidget from there is undefined behaviour, so
``HotkeyBridge.triggered`` is connected with an explicit QueuedConnection. If
that connection silently fails to deliver, the hotkey does nothing at all.
"""

from __future__ import annotations

import threading

import pytest
from PySide6.QtCore import QCoreApplication, Qt, QTimer

from main import HotkeyBridge


@pytest.fixture
def qapp():
    app = QCoreApplication.instance() or QCoreApplication([])
    yield app


def _pump(app, predicate, timeout_ms=3000):
    """Spin the Qt event loop until ``predicate`` holds or we give up."""
    elapsed = {"ms": 0}

    def tick():
        elapsed["ms"] += 10
        if predicate() or elapsed["ms"] >= timeout_ms:
            app.quit()

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(10)
    app.exec()
    timer.stop()
    return predicate()


def test_queued_connection_delivers_to_a_plain_python_slot(qapp):
    """The slot is a bound method of a non-QObject; queued delivery must work."""
    received: list[int] = []
    bridge = HotkeyBridge()

    class _PlainReceiver:  # mirrors ClipSmartApp, which is not a QObject
        def on_triggered(self, hwnd: int) -> None:
            received.append(hwnd)

    # Held in a local, exactly as main() holds the ClipSmartApp instance: Qt
    # keeps only a weak reference to a bound method's object.
    receiver = _PlainReceiver()
    bridge.triggered.connect(
        receiver.on_triggered, Qt.ConnectionType.QueuedConnection
    )
    bridge.triggered.emit(4242)

    assert _pump(qapp, lambda: bool(received)), "queued signal was never delivered"
    assert received == [4242]


def test_delivery_happens_on_the_main_thread(qapp):
    """Emitting from a worker thread must still run the slot on the Qt thread."""
    main_thread = threading.current_thread().ident
    ran_on: list[int | None] = []
    bridge = HotkeyBridge()

    class _PlainReceiver:
        def on_triggered(self, _hwnd: int) -> None:
            ran_on.append(threading.current_thread().ident)

    receiver = _PlainReceiver()
    bridge.triggered.connect(
        receiver.on_triggered, Qt.ConnectionType.QueuedConnection
    )

    # pynput calls bridge.fire() from its own listener thread.
    worker = threading.Thread(target=lambda: bridge.triggered.emit(7))
    worker.start()
    worker.join()

    assert _pump(qapp, lambda: bool(ran_on)), "cross-thread signal was never delivered"
    assert ran_on == [main_thread], "slot must not run on the emitting thread"


def test_fire_captures_the_foreground_window(qapp, monkeypatch):
    import main as m

    monkeypatch.setattr(m, "get_foreground_hwnd", lambda: 31337)
    seen: list[int] = []
    bridge = HotkeyBridge()
    bridge.triggered.connect(seen.append, Qt.ConnectionType.QueuedConnection)

    bridge.fire()

    assert _pump(qapp, lambda: bool(seen))
    assert seen == [31337]
