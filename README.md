# Multimodal Smart Semantic Clipboard

A background clipboard manager for **Windows 10/11** that *transforms* what you
paste. It reads whatever is on your clipboard — plain **text** or an **image**
(via local OCR) — cleans and reformats it with a local LLM (Ollama `llama3.2`)
tuned to the app you're pasting into, and pastes the result. Runs in the system
tray and **starts automatically at login**.

## How it works

Press **`Ctrl + Alt + V`** → a history flyout pops up next to your cursor.
Pick an item:

| Action | Result |
| --- | --- |
| **Enter** / click | **Smart paste** — OCR (if image) → context-aware LLM cleanup → paste |
| **Shift + Enter** / Shift-click | **Raw paste** — the original clip, no transform |
| **Esc** / click away | Dismiss |

LLM cleanup runs on **OCR'd image text only**. Text you copied yourself is pasted
verbatim, because there any rewrite is corruption rather than cleanup — set
`clean_text_clips` to `true` if you want it applied to text clips as well.

A quick `Ctrl+Alt+V` then `Enter` behaves like a one-shot smart paste of your
newest clip.

> **Note on Win+V:** Windows' native clipboard panel (Win+V) is a protected
> shell component with no public API for third parties to add items to it. Like
> every other clipboard manager, this app runs *beside* it on its own hotkey —
> your native Win+V keeps working unchanged.

## Pipeline

The expensive stages run *ahead* of the paste, not during it — that is what
makes pressing Enter feel immediate.

```
you copy an image ─▶ stored in history ─▶ easyocr in the background
                                              (text ready before you ever paste)

Ctrl+Alt+V ─▶ capture active window ─▶ flyout opens
                                          │
                                          ├─▶ highlighted row: Ollama cleanup
                                          │   starts now, while you're deciding
                                          ▼
                                      pick item
                                          ▼
              cleanup already done?  ──yes──▶ use it
                          │
                          no ─▶ wait ≤250ms, else paste un-cleaned
                                          ▼
                 set clipboard → focus already restored → synthetic Ctrl+V
```

Every stage fails safe: if OCR or Ollama is unavailable, it falls back to
pasting the raw clip rather than erroring. Nothing on the paste path is
allowed to block for long — if Ollama isn't running the paste doesn't wait for
it at all (a failed connection opens a circuit breaker for
`ollama_probe_interval_s`, so the cost is paid once per outage, not once per
paste).

## Setup

**Prerequisites**
- Python **3.11+**
- [Ollama](https://ollama.com) installed and running, with the model pulled:
  ```powershell
  ollama pull llama3.2
  ```

**Install**
```powershell
cd "clip smart"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

OCR uses the **built-in Windows engine** (`Windows.Media.Ocr`) by default: no
model download, no GPU, and typically tens of milliseconds per screenshot. It
recognizes the languages Windows has OCR data for — that follows your installed
display languages.

> `easyocr` is only a **fallback**, used when Windows has no engine for your
> languages. It pulls in **PyTorch** (hundreds of MB) and its first call
> initializes a model, so it is slow the first time. If the Windows engine
> covers you, delete the `easyocr` line from `requirements.txt` for a much
> leaner install — the app runs fine without it.

**Run**
```powershell
python main.py       # shows logs in the console
# or, no console window:
pythonw main.py
```

**Tests**
```powershell
pip install -r requirements-dev.txt
python -m pytest
```
The suite stubs out Ollama, easyocr and the clipboard, so it needs neither a
model nor a GPU and runs against a temporary data directory.
A tray icon appears. On first launch the app registers itself under
`HKCU\...\CurrentVersion\Run`, so it starts automatically at every login.

## Tray menu

- **Enabled** — turn the smart-paste hotkey on/off
- **Start with Windows** — toggle the login auto-start (Run key)
- **OCR for images** — enable/disable image → text extraction
- **Model:** — the Ollama model used for cleanup (read-only)
- **OCR:** — which backend is actually serving, `windows` or `easyocr`
  (read-only). `easyocr` here means the built-in Windows engine has no
  recognizer for your display languages: pastes will be slower and noticeably
  less accurate. Install the language pack under *Settings → Time & language →
  Language & region* to get the fast path.
- **Cleanup:** — whether LLM cleanup is running (read-only). `unavailable`
  means Ollama can't be reached, so pastes get raw OCR text with no repair.
- **Clear history** — wipe stored clips and thumbnails
- **Open config folder** — opens `%APPDATA%\ClipSmart`
- **Quit**

Both status lines are re-read each time the menu opens. Only one copy of the app
runs at a time; launching a second exits immediately and leaves the first
serving.

## Configuration

Settings live in `%APPDATA%\ClipSmart\config.json` (created on first run):

| Key | Default | Meaning |
| --- | --- | --- |
| `hotkey` | `<ctrl>+<alt>+v` | pynput hotkey to open the flyout |
| `ollama_base_url` | `http://localhost:11434/v1` | Ollama OpenAI-compatible endpoint |
| `ollama_model` | `llama3.2` | model used for cleanup |
| `ocr_enabled` | `true` | run OCR on image clips |
| `ocr_backend` | `auto` | `auto` prefers the built-in Windows engine and falls back to easyocr; `windows` / `easyocr` force one |
| `ocr_languages` | `["en"]` | easyocr language codes (the Windows engine follows your Windows display languages) |
| `ocr_max_side` | `2600` | downscale images to this before OCR inference. Lowering it speeds OCR up but shrinks small body text into the range where the recognizer misreads characters. |
| `ocr_min_confidence` | `0.10` | easyocr only. Discards boxes below this confidence — **this deletes words from the paste**, so keep it low; legible text can score as low as 0.41 |
| `clean_text_clips` | `false` | also send text clips (not just OCR'd images) through the LLM |
| `autostart` | `true` | register launch-at-login |
| `history_limit` | `25` | max clips kept |
| `app_kind_overrides` | `{}` | map `process.exe` → `chat`/`code`/`prose` |

Latency knobs — the defaults are tuned so a paste is imperceptible; raise them
only if you would rather wait than paste un-cleaned text:

| Key | Default | Meaning |
| --- | --- | --- |
| `ocr_on_capture` | `true` | OCR images when copied, not when pasted. Turning this off makes image pastes pay the full OCR cost inline. |
| `transform_wait_ms` | `250` | max time a paste will block on an in-flight LLM cleanup before pasting the un-cleaned text |
| `transform_budget_ms` | `8000` | cap on a *background* cleanup; nothing waits on this |
| `ollama_probe_interval_s` | `60` | how long to skip Ollama entirely after a connection failure |
| `paste_settle_max_s` | `0.12` | cap on waiting for focus to return to the target window (polled, so the usual cost is far lower) |
| `request_timeout` | `20.0` | HTTP timeout for Ollama requests |
| `ollama_keep_alive` | `"30m"` | how long Ollama keeps the model resident |

Setting `CLIPSMART_HOME` overrides `%APPDATA%\ClipSmart` for config, history,
thumbnails and logs — useful for a portable install.

## Project layout

```
main.py                 entrypoint: hotkey + qasync loop + pipeline
config.py               typed Settings, JSON persistence
core/
  window_detector.py    active window → context profile (pywin32 + psutil)
  clipboard_manager.py  read text/image, write text, synthetic paste
  history_store.py      bounded, disk-backed clip history
  autostart.py          HKCU Run-key register/unregister
vision/
  ocr_engine.py         backend selection + easyocr adapter
  windows_ocr.py        Windows.Media.Ocr backend (preferred)
  layout.py             rebuild lines/columns from boxes (pure)
engine/
  transformer.py        async Ollama cleanup via OpenAI SDK
ui/
  tray.py               system-tray config menu
  flyout.py             history popup
```

## Troubleshooting

- **Nothing pastes / pastes into the popup** — the app restores focus to your
  previous window before sending Ctrl+V; if an app aggressively holds focus,
  click into it first. Focus restoration is the most environment-sensitive part.
- **Text isn't cleaned up** — check Ollama is running (`ollama serve`) and the
  model is pulled. On failure it silently pastes the raw clip; see the log at
  `%APPDATA%\ClipSmart\clipsmart.log`, which reports the outage once per
  `ollama_probe_interval_s` rather than once per paste.
- **OCR does nothing** — first use downloads/initializes the model; watch the
  log. Ensure **OCR for images** is enabled in the tray. An image copied while
  the model is still downloading is OCR'd as soon as it is ready; the flyout row
  shows "reading text…" until then.
- **A paste came out un-cleaned** — the cleanup didn't finish within
  `transform_wait_ms`. Pasting the same clip again is usually instant, because
  the finished result stays cached. Cleanup is also skipped by design for text
  clips (see `clean_text_clips`), and deliberately declined when the model
  returns something truncated or wildly different in length from the input — the
  log says which.
- **OCR text runs words together or garbles characters** — check which engine
  you're on: the log says `Windows OCR engine available` at startup, or names the
  fallback. The Windows engine is substantially more accurate on screenshots
  because it returns word-level boxes; if you've been pushed onto easyocr,
  Windows likely has no OCR data for your display language. Do **not** raise
  `ocr_min_confidence` to clean up noise — it deletes words instead.

## Timing

The log records each stage, so you can see where a paste actually goes:

```
resolve/OCR: 0ms
transform: 0ms
paste: 6ms | total: 6ms
```
