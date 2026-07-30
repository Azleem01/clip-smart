# Clip Smart — Session Changes

---

# Session 2 — instant paste, and a bug sweep

## Pasting was taking 0.7–3.0 seconds

Measured from `run_output.log`: **741ms–2967ms** per paste. Three causes, all of
them work being done at the wrong moment.

**a. The LLM cleanup was charged for even when Ollama wasn't running.**
Ollama isn't installed on this machine, so every non-raw paste opened a
connection, failed, retried twice with backoff (the OpenAI SDK defaults to
`max_retries=2` — the log shows 0.41s and 0.98s of it), burned the full 800ms
budget, then **discarded the result and pasted the raw text anyway**. 818ms,
every time, for nothing.

- `engine/transformer.py` — `max_retries=0`, plus a circuit breaker: a
  connection failure marks the backend down for `ollama_probe_interval_s` (60s)
  and subsequent pastes return in ~0ms without touching the network. `warmup()`
  seeds the breaker, so even the first paste after launch is instant. A 4xx/5xx
  from a server that *did* answer (e.g. model not pulled) no longer trips it —
  that's a config problem, not an outage.

**b. OCR ran when you pasted an image, not when you copied it.** 656–2064ms of
easyocr inference sat directly between the click and the paste.

- `core/history_store.py`, `main.py` — `HistoryItem` now carries `ocr_text` /
  `ocr_state`, and images are OCR'd on a background thread the moment they enter
  history. Pasting is then a dictionary lookup. Verified live: a screenshot was
  OCR'd to 329 characters in the background before any paste happened.

**c. Focus restoration blocked the GUI thread for a flat 80ms.**
`send_paste` did `SetForegroundWindow` then `time.sleep(0.08)`.

- `core/clipboard_manager.py` — split into `restore_focus()` (fired first, so
  the handover overlaps text preparation) and `await_foreground()`, which polls
  every 4ms and returns as soon as the window is actually frontmost. Typically
  5–15ms, and it never blocks the event loop.

**Plus: the cleanup now runs before you click.** Highlighting a row in the
flyout starts the transform (`on_prefetch`), using the several hundred
milliseconds you spend reading the list and aiming the mouse. At click time a
finished result is used immediately; an unfinished one is waited on for at most
`transform_wait_ms` (250ms) and then abandoned in favour of the un-cleaned text.
A smart paste is never allowed to feel slow.

**Result:** measured end-to-end, **0.5ms** versus 741–2967ms before.

## Bugs fixed

1. **Logging raised on every call under `pythonw.exe`** — which is exactly how
   autostart launches the app. `logging.StreamHandler()` binds `sys.stderr`,
   which is `None` when there's no console, so every `emit()` failed internally.
   Only attached when a stream actually exists (`main.py`).
2. **Every smart paste wrote itself back into history.** Setting the clipboard in
   order to paste fires the same `dataChanged` we use to record new clips, so the
   transformed text became the newest history entry each time, evicting real
   clips. Added `EchoGuard` (`core/clipboard_manager.py`), time-bounded because
   `EmptyClipboard` + `SetClipboardData` can raise more than one update.
3. **A single bad entry in `history.json` wiped the entire history.** The whole
   parse loop shared one `try`, and `HistoryItem(**entry)` raised on any unknown
   key. Now parsed per entry with unknown fields filtered. Writes also go through
   a temp file + `os.replace`, so being killed mid-write can't truncate it.
4. **Full-resolution MD5 on the GUI thread for every clipboard event.** Dedup
   hashed `image.convert("RGB").tobytes()` — ~25MB of allocation per event on a
   4K screenshot, several events per copy. Replaced with a 256×256 fingerprint.
5. **`history.json` was rewritten synchronously on the GUI thread** on every
   clipboard change. Moved to a coalescing writer thread.
6. **Orphaned thumbnails accumulated forever** when `history_limit` was lowered.
   Unreferenced PNGs are now swept at startup, and `set_limit` cleans up as it
   shrinks.
7. **File handle leaked on every copied-file clip.** `Image.open()` is lazy and
   was never closed, leaving the file locked.
8. **Synthetic Ctrl+V was contaminated by held modifiers.** Pasting while still
   holding the Ctrl+Alt hotkey chord delivered Ctrl+Alt+V to the target app.
   Modifiers are released first, and the keystroke now goes through `SendInput`
   rather than pynput, which shares state with our own hotkey listener.
9. **The error fallback pasted nothing for images** — it used `item.text`, which
   is `None` for image clips.
10. **Tray toggles only half-applied.** `_apply_settings` reconfigured the
    transformer but never the OCR engine, the history limit, or the hotkey.
11. **The OCR model could be loaded twice.** Warmup and a capture-time OCR both
    run in the executor pool and raced in `_ensure_reader` — two torch model
    loads, twice the memory. Now serialized behind a lock. *(Found by the smoke
    test, which logged "Initializing easyocr Reader" twice.)*
12. **The flyout was crashing during shutdown**, refreshing itself from an OCR
    task after Qt had destroyed the widget. *(Also found by the smoke test.)*
13. **An empty history made the hotkey look broken** — the flyout returned
    without showing anything. It now says so.
14. **The flyout could size past the screen** with a full history, and mis-place
    itself on first open because `adjustSize()` ran while hidden.
15. **The thumbnail icon cache grew without bound** and kept icons for deleted
    files. It's now per-instance and pruned on eviction.
16. **`psutil.Process` on the paste path** (tens of ms, uncached) — the window
    context is now resolved when the hotkey fires and cached per hwnd.
17. Dead code: a no-op `.replace("+", "+")`, an unreachable `"🖼 Image"` branch
    (images now preview their OCR text), and `Settings.load` building a throwaway
    instance instead of using `dataclasses.fields`.

## Tests

There were none. Added 69 tests (`tests/`, `pytest`) covering history
persistence and eviction, image dedup, the circuit breaker, config tolerance,
the echo guard, the window-context cache, and the OCR engine lifecycle. They
stub out Ollama, easyocr and the clipboard, so no model or GPU is needed:

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Config also gained a `CLIPSMART_HOME` override so tests (and portable installs)
never touch the real `%APPDATA%\ClipSmart`.

---

# Session 1

## 1. Image OCR was silently returning nothing

**Symptom:** pasting an image from history never produced extracted text.

**Root cause:** two separate bugs stacked on top of each other.

- `core/history_store.py` — clipboard images were stored as **320×320
  thumbnails**, and that same shrunken copy was the only one kept, so OCR ran
  on a crushed, unreadable version of every screenshot.
  - Fix: raised the stored-image cap to 2000×2000 (large enough to preserve
    text legibility, still bounded so huge screenshots don't blow up disk
    usage).

- `vision/ocr_engine.py` (via `main.py`) — `easyocr`'s first-run model
  download prints a progress bar containing `█` characters. Windows consoles
  default `stdout` to `cp1252`, which can't encode that character, so the
  download crashed with `UnicodeEncodeError` **every single time**, before
  the model ever finished downloading. `extract_text()` swallowed the
  exception and returned `""`, so it looked like the app couldn't "see" the
  image at all.
  - Fix: force `stdout`/`stderr` to UTF-8 at startup in `main.py`, before
    logging or any dependency touches the console.

Verified directly: the model now downloads to 100% and OCR correctly
extracted text from a test screenshot.

## 2. Flyout UI redesign

`ui/flyout.py` and `ui/tray.py` — visual refresh in a Material-style
language (Google-blue accent, proper elevation/shadow, type hierarchy):

- Card: dark surface (`#292a2d`), 16px rounded corners, soft drop shadow via
  `QGraphicsDropShadowEffect`, Segoe UI type hierarchy (bold title + muted
  keyboard-hint caption).
- List items: pill-shaped hover/selection states, tighter padding, custom
  scrollbar styling.
- Image entries now show a real rounded-corner thumbnail preview instead of
  a 🖼 emoji; text entries get a minimalist document glyph.
- Tray icon redrawn as a flat Material clipboard glyph in Google blue
  (`#4285f4`).

## 3. Flyout wouldn't dismiss on click-away

**Symptom:** if you didn't press Enter/Shift+Enter, the flyout stayed open
and blocked further use.

**Root cause:** `self._list.setFocus()` gives keyboard focus to the child
`QListWidget`, not to the top-level `Flyout` widget — so the overridden
`focusOutEvent` (which only fires on the widget that actually loses focus)
never triggered.

**Fix:** dismiss on `QEvent.WindowDeactivate` instead, which fires when the
top-level window loses OS-level activation regardless of which child had
focus. Clicking away, switching apps, or Alt-Tabbing now closes it, same as
Escape already did.

## 4. Single click didn't paste

**Symptom:** clicking an item just selected it; you had to use the keyboard
(Enter / Shift+Enter) to actually paste.

**Root cause:** the list was wired to `itemActivated`, which only fires on
double-click or Enter — not a single click.

**Fix:** wired to `itemClicked` instead, so a single click pastes
immediately (Shift+Click for raw), matching the native Win+V flyout.

## 5. Screenshots created duplicate history entries

**Symptom:** taking one screenshot produced two (sometimes more) identical
entries in the clipboard history.

**Root cause:** Windows publishes a copied image in several clipboard
formats at once (CF_DIB, CF_DIBV5, ...). Each format triggers its own
`QClipboard.dataChanged` signal, so `_on_clipboard_changed` — and therefore
`HistoryStore.add_image` — ran multiple times for the same screenshot.
`add_text` already guarded against this kind of duplicate; `add_image` did
not.

**Fix:** `HistoryStore` now hashes each incoming image (MD5 of normalized
RGB pixel data) and skips it if it's pixel-identical to the last image
stored, mirroring the existing text-dedup logic.

## Files touched

- `main.py` — UTF-8 stdout/stderr fix.
- `core/history_store.py` — thumbnail resolution cap, image dedup hashing.
- `vision/ocr_engine.py` — (read/diagnosed only; the actual fix was the
  encoding fix in `main.py`).
- `ui/flyout.py` — redesign, click-to-paste, window-deactivate dismissal.
- `ui/tray.py` — redrawn tray icon.
