"""Tests for the Ollama transformer's fallback and circuit-breaker behaviour.

No network and no Ollama: the OpenAI client is replaced with a stub so we can
assert exactly how many calls a paste would make.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from core.window_detector import GENERIC, WindowContext
from engine.transformer import SemanticTransformer

CTX = WindowContext(hwnd=1, title="t", process_name="notepad.exe", app_kind=GENERIC)


class _StubCompletions:
    def __init__(self, outcomes, finish_reason="stop"):
        self._outcomes = list(outcomes)
        self._finish_reason = finish_reason
        self.calls = 0

    async def create(self, **_kwargs):
        self.calls += 1
        outcome = self._outcomes.pop(0) if self._outcomes else self._last
        self._last = outcome
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=outcome),
                    finish_reason=self._finish_reason,
                )
            ]
        )


def _install_stub(
    transformer: SemanticTransformer, outcomes, finish_reason="stop"
) -> _StubCompletions:
    stub = _StubCompletions(outcomes, finish_reason)
    transformer._client = SimpleNamespace(chat=SimpleNamespace(completions=stub))
    return stub


def _connection_error() -> Exception:
    from openai import APIConnectionError

    return APIConnectionError(request=httpx.Request("POST", "http://localhost:11434/v1"))


def _make(**kwargs) -> SemanticTransformer:
    return SemanticTransformer(
        base_url="http://localhost:11434/v1", model="llama3.2", **kwargs
    )


# ------------------------------------------------------------------- happy path
@pytest.mark.asyncio
async def test_returns_transformed_text():
    t = _make()
    _install_stub(t, ["  cleaned up  "])
    assert await t.transform("messy", CTX) == "cleaned up"


@pytest.mark.asyncio
async def test_blank_input_never_calls_the_model():
    t = _make()
    stub = _install_stub(t, ["unused"])
    assert await t.transform("   ", CTX) == "   "
    assert stub.calls == 0


@pytest.mark.asyncio
async def test_empty_response_falls_back_to_the_original():
    t = _make()
    _install_stub(t, [""])
    assert await t.transform("original", CTX) == "original"


# ------------------------------------------------------------------ output guards
@pytest.mark.asyncio
async def test_truncated_response_falls_back_to_the_original():
    """A `length` finish means the tail of the clip was cut off mid-sentence."""
    t = _make()
    original = "a real paragraph of text that the model got halfway through"
    _install_stub(t, ["a real paragraph of text that the mo"], finish_reason="length")
    assert await t.transform(original, CTX) == original


@pytest.mark.asyncio
async def test_runaway_output_falls_back_to_the_original():
    t = _make()
    original = "A short line of copied text that should come back recognizable."
    _install_stub(t, ["padding " * 200])
    assert await t.transform(original, CTX) == original


@pytest.mark.asyncio
async def test_gutted_output_falls_back_to_the_original():
    t = _make()
    original = "A paragraph long enough for the length ratio to actually mean something."
    _install_stub(t, ["Sure!"])
    assert await t.transform(original, CTX) == original


@pytest.mark.asyncio
async def test_markdown_fences_are_stripped():
    t = _make()
    _install_stub(t, ["```\nprint('hi')\n```"])
    assert await t.transform("print('hi')", CTX) == "print('hi')"


@pytest.mark.asyncio
async def test_short_clips_skip_the_ratio_floor():
    """A 4x growth on a two-word clip is a legitimate fix, not a runaway."""
    t = _make()
    _install_stub(t, ["Hi there"])
    assert await t.transform("hi", CTX) == "Hi there"


# --------------------------------------------------------------- circuit breaker
@pytest.mark.asyncio
async def test_connection_failure_returns_the_original_text():
    t = _make()
    _install_stub(t, [_connection_error()])
    assert await t.transform("original", CTX) == "original"


@pytest.mark.asyncio
async def test_breaker_opens_and_later_pastes_skip_the_network():
    """The 800ms-per-paste bug: a dead Ollama must be paid for at most once."""
    t = _make(probe_interval=60.0)
    stub = _install_stub(t, [_connection_error()])

    assert t.available is True
    await t.transform("first", CTX)
    assert stub.calls == 1
    assert t.available is False

    for _ in range(5):
        assert await t.transform("later", CTX) == "later"
    assert stub.calls == 1, "no further connection attempts while the circuit is open"


@pytest.mark.asyncio
async def test_open_breaker_returns_immediately():
    t = _make(probe_interval=60.0)
    _install_stub(t, [_connection_error()])
    await t.transform("first", CTX)

    started = time.perf_counter()
    await t.transform("second", CTX)
    assert (time.perf_counter() - started) < 0.01


@pytest.mark.asyncio
async def test_breaker_reprobes_after_the_interval():
    t = _make(probe_interval=0.05)
    stub = _install_stub(t, [_connection_error(), "recovered"])

    await t.transform("a", CTX)
    assert t.available is False

    await asyncio.sleep(0.06)
    assert t.available is True
    assert await t.transform("b", CTX) == "recovered"
    assert stub.calls == 2


@pytest.mark.asyncio
async def test_success_closes_an_open_breaker():
    t = _make(probe_interval=0.01)
    _install_stub(t, [_connection_error(), "ok"])
    await t.transform("a", CTX)
    await asyncio.sleep(0.02)
    await t.transform("b", CTX)
    assert t.available is True


@pytest.mark.asyncio
async def test_warmup_failure_pretrips_the_breaker():
    """So the very first paste after launch is instant too."""
    t = _make(probe_interval=60.0)
    _install_stub(t, [_connection_error()])
    await t.warmup()
    assert t.available is False


@pytest.mark.asyncio
async def test_warmup_success_leaves_the_breaker_closed():
    t = _make()
    _install_stub(t, ["hi"])
    await t.warmup()
    assert t.available is True


@pytest.mark.asyncio
async def test_status_errors_do_not_trip_the_breaker():
    """A server that answers with 404 (model not pulled) is reachable."""
    from openai import NotFoundError

    t = _make()
    error = NotFoundError(
        "model not found",
        response=httpx.Response(
            404, request=httpx.Request("POST", "http://localhost:11434/v1")
        ),
        body=None,
    )
    _install_stub(t, [error, "cleaned"])

    assert await t.transform("a", CTX) == "a"
    assert t.available is True, "a responding server is not an outage"
    assert await t.transform("b", CTX) == "cleaned"


@pytest.mark.asyncio
async def test_unexpected_errors_fall_back_without_raising():
    t = _make()
    _install_stub(t, [ValueError("something odd")])
    assert await t.transform("original", CTX) == "original"


# ---------------------------------------------------------------- configuration
def test_client_is_built_with_retries_disabled():
    """SDK retries spend ~1.4s of backoff inside our latency budget."""
    t = _make()
    assert t._client.max_retries == 0


def test_update_rebuilds_the_client_and_clears_the_breaker():
    t = _make(probe_interval=60.0)
    t._down_until = time.monotonic() + 60
    assert t.available is False

    t.update(
        base_url="http://localhost:11434/v1",
        model="other",
        timeout=5.0,
        probe_interval=30.0,
    )
    assert t.available is True
    assert t._model == "other"
    assert t._client.max_retries == 0
