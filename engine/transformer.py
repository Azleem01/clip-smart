"""Semantic cleanup of text via a local Ollama model.

Ollama exposes an OpenAI-compatible endpoint at ``/v1``, so we drive it with the
async OpenAI SDK. The system prompt is strict and zero-fluff: the model must
return ONLY the transformed text, tuned to the target window's ``app_kind``.
Any failure (Ollama down, timeout, empty response) returns the original text so
the paste pipeline never breaks.

Latency matters more than completeness here, because a paste is waiting. Two
things protect it:

* ``max_retries=0`` — the SDK's default of two retries spends ~1.4s of backoff
  inside a budget measured in hundreds of milliseconds, and a local server that
  refused the first connection will refuse the retries too.
* a circuit breaker — after a connection failure, ``transform`` short-circuits
  for ``probe_interval`` seconds instead of re-paying the connect timeout on
  every paste. This is the difference between an 800ms and a ~0ms paste when
  Ollama simply isn't running.
"""

from __future__ import annotations

import logging
import time

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from core.window_detector import CHAT, CODE, GENERIC, PROSE, WindowContext

logger = logging.getLogger(__name__)

_BASE_RULES = (
    "You are a clipboard text transformer. The text usually comes from OCR of a "
    "screenshot, so it may contain misread characters and stray artifacts. "
    "Repair those, and fix obvious typos and spacing. "
    "PRESERVE the line and paragraph structure you are given — the line breaks "
    "are meaningful layout, not accidents. Do not merge separate lines. "
    "Preserve meaning and all factual content. Do NOT translate. "
    "Never invent content: if a word is unclear, leave it as-is. "
    "Output ONLY the transformed text — no preamble, no explanation, no "
    "quotation marks, no markdown fences."
)

_CONTEXT_RULES: dict[str, str] = {
    CHAT: (
        "Target is a chat/messaging app. Keep it natural and readable, but do "
        "not restructure or merge lines."
    ),
    CODE: (
        "Target is a code editor or terminal. Preserve code, indentation, and "
        "symbols exactly. Only fix clearly unintended artifacts (e.g. stray "
        "soft-wrap breaks or OCR noise). Never add prose or comments."
    ),
    PROSE: (
        "Target is a document or email. Produce clean, well-punctuated prose "
        "with correct grammar and paragraph structure."
    ),
    GENERIC: "Apply light, safe cleanup only.",
}

# Failures that mean "the backend isn't there" — worth tripping the breaker for.
# A 4xx/5xx from a server that answered is a different problem (bad model name,
# say) and shouldn't stop us trying again next time.
_UNREACHABLE = (APIConnectionError, APITimeoutError)

# Cleanup should return something recognizably the same text. A small model that
# has wandered off — summarized, answered the text as if it were a question,
# started repeating — shows up as a large length change, and pasting that is far
# worse than pasting the original.
_MIN_RATIO = 0.5
_MAX_RATIO = 2.5
# Ratios are meaningless on very short clips — "hi" -> "Hi there" is a 4x change
# and perfectly fine — so below this length only the absolute slack applies.
_RATIO_MIN_CHARS = 40
_SHORT_SLACK = 60  # chars a short clip may legitimately grow by


def _strip_fences(text: str) -> str:
    """Remove a wrapping ``` code fence the model added despite instructions."""
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


class SemanticTransformer:
    """Transforms text using a local Ollama model, with graceful fallback."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 20.0,
        keep_alive: str = "30m",
        probe_interval: float = 60.0,
    ) -> None:
        self._probe_interval = probe_interval
        self._down_until: float = 0.0
        self._configure(base_url, model, timeout, keep_alive)

    def _configure(
        self, base_url: str, model: str, timeout: float, keep_alive: str
    ) -> None:
        self._model = model
        self._timeout = timeout
        self._keep_alive = keep_alive
        # api_key is required by the SDK but ignored by Ollama.
        self._client = AsyncOpenAI(
            base_url=base_url, api_key="ollama", timeout=timeout, max_retries=0
        )

    def update(
        self,
        base_url: str,
        model: str,
        timeout: float,
        keep_alive: str = "30m",
        probe_interval: float | None = None,
    ) -> None:
        """Reconfigure the client (e.g. after settings change)."""
        if probe_interval is not None:
            self._probe_interval = probe_interval
        self._configure(base_url, model, timeout, keep_alive)
        # New endpoint or model: give it a fresh chance.
        self._down_until = 0.0

    # ------------------------------------------------------------------ breaker
    @property
    def available(self) -> bool:
        """False while the circuit is open (Ollama believed unreachable)."""
        return time.monotonic() >= self._down_until

    def _trip(self, exc: BaseException) -> None:
        first = self.available
        self._down_until = time.monotonic() + self._probe_interval
        if first:
            # Log once per outage, not once per paste.
            logger.info(
                "Ollama unreachable (%s); skipping cleanup for %.0fs. "
                "Pastes will use the un-cleaned text.",
                exc.__class__.__name__,
                self._probe_interval,
            )

    def _reset(self) -> None:
        if not self.available:
            logger.info("Ollama reachable again; cleanup re-enabled")
        self._down_until = 0.0

    async def warmup(self) -> None:
        """Fire a throwaway request so the model is loaded before first use.

        Ollama loads a model into memory on first request and unloads it
        after ``keep_alive`` idle time; without this, the *first* real paste
        pays that load cost on top of inference. Failures are expected (and
        silent) if Ollama isn't running — they simply pre-trip the breaker so
        the first paste doesn't have to discover the outage itself.
        """
        try:
            await self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
                extra_body={"keep_alive": self._keep_alive},
            )
            self._reset()
            logger.info("Ollama model %s warmed up", self._model)
        except _UNREACHABLE as exc:
            self._trip(exc)
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "Ollama warmup skipped (%s); will fall back to raw text at paste time",
                exc.__class__.__name__,
            )

    def _system_prompt(self, ctx: WindowContext) -> str:
        rule = _CONTEXT_RULES.get(ctx.app_kind, _CONTEXT_RULES[GENERIC])
        return f"{_BASE_RULES}\n\n{rule}"

    async def transform(self, text: str, ctx: WindowContext) -> str:
        """Return cleaned text, or the original on any failure.

        Returns in ~0ms (without touching the network) while the circuit is
        open, so a stopped Ollama costs a paste nothing.
        """
        if not text or not text.strip():
            return text
        if not self.available:
            return text
        try:
            # Cleanup shouldn't grow the text much; cap output so a chatty
            # model can't run long past the input length and blow the
            # caller's latency budget.
            max_tokens = max(64, min(2048, int(len(text) / 3) + 128))
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._system_prompt(ctx)},
                    {"role": "user", "content": text},
                ],
                temperature=0.2,
                max_tokens=max_tokens,
                extra_body={"keep_alive": self._keep_alive},
            )
            self._reset()
            choice = resp.choices[0]

            # A "length" finish means the reply was cut mid-sentence. Pasting
            # that silently loses the tail of the clip, so take the original.
            if getattr(choice, "finish_reason", None) == "length":
                logger.warning(
                    "Cleanup hit the %d-token cap and was truncated; pasting raw text",
                    max_tokens,
                )
                return text

            out = _strip_fences((choice.message.content or "").strip())
            if not out:
                return text
            ceiling = max(_MAX_RATIO * len(text), len(text) + _SHORT_SLACK)
            floor = _MIN_RATIO * len(text) if len(text) >= _RATIO_MIN_CHARS else 0
            if not floor <= len(out) <= ceiling:
                logger.warning(
                    "Cleanup returned %d chars for a %d-char clip; pasting raw text",
                    len(out),
                    len(text),
                )
                return text
            return out
        except _UNREACHABLE as exc:
            self._trip(exc)
            return text
        except APIStatusError as exc:
            # The server answered but rejected us (e.g. model not pulled).
            # Not an outage, so don't trip the breaker — but do say so loudly
            # enough to be actionable.
            logger.warning(
                "Ollama rejected the request (%s: %s); pasting raw text",
                exc.__class__.__name__,
                getattr(exc, "status_code", "?"),
            )
            return text
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Ollama transform failed (%s); pasting raw text", exc.__class__.__name__
            )
            return text
