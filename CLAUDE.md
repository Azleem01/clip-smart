# CLAUDE.md

Guidance for Claude Code working in this repo. `README.md` documents *what the
app does* and every config key — read it first and don't duplicate it here. This
file covers what isn't obvious from the code or the README.

## Commands

```powershell
.\.venv\Scripts\Activate.ps1
python main.py       # run with console logs
pythonw main.py      # run with no console window
python -m pytest     # full suite; stubs Ollama, easyocr and the clipboard
```

Tests need neither a GPU, a model, nor Ollama. `tests/conftest.py` points
`CLIPSMART_HOME` at a temp directory, so running them never touches
`%APPDATA%\ClipSmart`.

## The invariant that matters

**Nothing on the paste path may mangle the clip. Every stage either improves the
text or hands back exactly what it was given.**

This is a clipboard. A paste that is merely un-cleaned is a non-event; a paste
that silently drops a line, truncates a tail, or rewrites a word is a data-loss
bug the user may not notice until much later. Concretely:

- `OcrEngine.extract_text` returns `""` on any failure — never a partial read.
  An OCR backend returning `None` means "could not run, try the other one"; `[]`
  means "ran, found no text". Collapsing those two would either paste an empty
  clip or pointlessly re-run a second engine.
- `SemanticTransformer.transform` returns the **original** text on connection
  failure, timeout, HTTP error, a `finish_reason == "length"` truncation, or an
  output whose length is implausible for the input. It has no other exits.
- `_run_pipeline` in `main.py` falls back to `item.paste_text()` if the pipeline
  itself raises.

When adding a stage, ask what it returns when it half-works. If the answer isn't
"the input, unchanged", it's wrong.

## Two OCR backends, one layout stage

`vision/windows_ocr.py` (`Windows.Media.Ocr`) is preferred; easyocr is the
fallback. Both reduce to `TextBox` and share `reconstruct_from_boxes` in
`vision/layout.py`, which is pure — no torch, no WinRT — and therefore cheap to
test.

**Why Windows OCR wins, and it isn't just accuracy: it returns *word-level*
boxes.** easyocr hands back multi-word chunks like `"long word is a"`, and a
missing space *inside* a chunk is produced by its recognizer before our layout
stage ever sees it. That is how "is a" became "isa", and no gap heuristic
downstream can repair it. Measured on the same screenshot, easyocr also inserted
a stray `=`, dropped the standalone word "a", and turned `,`→`;` and `.`→`:`;
Windows OCR was character-perfect in 27ms against easyocr's 656–2064ms.

Do not try to fix easyocr with parameters — that was measured and it is at its
ceiling. `decoder='beamsearch'` is *worse* than greedy (90.4% vs 95.1%
similarity), and 2x pre-upscaling dropped two more words.

**The Windows engine handles exactly one recognition at a time.** A second,
overlapping `recognize_async` does not queue — it fails immediately with
`OSError: Another RecognizeAsync operation is already running!`. OCR runs on the
default executor pool and several images are routinely in flight at once (two
quick copies, or a history re-read), so `_recognize_lock` in `windows_ocr.py`
serializes them. Without it the failure is near-silent and *actively harmful*:
each rejection returns `None`, which correctly means "try the other backend", so
the clip is quietly demoted to easyocr and comes out with easyocr's misreads.
Recognition is ~20ms and off the paste path, so the queueing is free.

Rules pinned by tests:

- **Every threshold is a multiple of the median box height**, never an absolute
  pixel count — otherwise the logic breaks at a different resolution or font size.
- **Gluing two boxes without a separator depends on the backend.** With Windows
  word boxes the populations separate cleanly — pieces of one token (`my` `_`
  `list`) measure -0.02..+0.07 box-heights while real word gaps never fall below
  +0.29 — so that path passes `glue_gap=WORD_BOX_GLUE_GAP`. easyocr's boxes have
  no such gap (real word boundaries measure as low as -0.20), so it passes
  `glue_gap=None` and never glues. Getting this wrong merges every word on a line.
- **Confidence filtering deletes words; it is not a quality knob.** Legible text
  measured as low as 0.41 confidence, so `ocr_min_confidence` is 0.10 and exists
  only to drop obvious noise. It applies to easyocr only — Windows OCR reports no
  per-word confidence. Raising it silently removes words from pastes.
- **Leading indent is measured in characters, not box-heights** — the one
  deliberate exception to the rule above, because an indent *is* a character
  count. `_char_width` takes the median of `width/len(text)` across the boxes.
  The `_INDENT_MIN_CHARS` dead zone is load-bearing: without it, a ragged left
  edge puts stray spaces in front of ordinary paragraphs. Every pre-existing
  layout test uses uniformly-aligned input, so if any of them start failing the
  dead zone has been narrowed too far. Expect ±1 character on a line; the code
  reproduces measured geometry and deliberately does *not* snap to an inferred
  tab width, since inventing structure is the failure mode this repo avoids.
- **`reconstruct_from_boxes` must not end with `.strip()`.** That strips the
  first line's *leading* whitespace, so a block whose first line is indented
  relative to a later one loses its indent while every other line keeps theirs.
  `_trim` drops blank edge lines and trailing whitespace only.

`ocr_max_side` is generous (2600) for the easyocr path: shrinking a 4K screenshot
to 1600px puts body text near 6px, where the recognizer starts inventing
characters. OCR runs at *capture* time in a background executor, so latency
doesn't land on the paste.

## An OCR result records which backend produced it

`HistoryItem.ocr_engine` is stamped from `OcrResult.engine` — what *ran*, not
what settings preferred, because a preferred backend that fails to run hands the
image to the other one. It exists because results are cached forever:
`_schedule_ocr` skips anything already `done`, so before the stamp, every clip
read by easyocr kept its misread characters permanently and an engine upgrade
appeared to do nothing.

`_needs_reread` re-reads a clip whose stamp disagrees with
`OcrEngine.preferred_backend()`, **at most once per process** (`_ocr_upgraded`).
The bound is not optional: the stamp records what ran, so if the preferred
backend keeps failing over to the weaker one the two never agree, and every call
to `_schedule_pending_ocr` would re-OCR the whole history.

## One instance, or the fix you just shipped doesn't run

`core/single_instance.py` takes a named mutex before `QApplication` exists.
Autostart plus a manual launch is enough to get two copies, and the symptom is
not two tray icons — whichever copy registered the hotkey first keeps serving
pastes *from its own memory image*, so an upgrade silently has no effect. This is
not hypothetical: a pre-Windows-OCR build served easyocr pastes for two days
after the new backend landed.

The mutex name is keyed to `app_data_dir()`, so a portable install or a test run
under `CLIPSMART_HOME` gets its own slot instead of being refused startup. The
guard fails *open* — a duplicate instance is a smaller harm than not starting.
The handle must stay referenced (`app.setProperty`) for the same reason
`clipsmart_app` does: dropping it releases the mutex.

## LLM cleanup applies to OCR text only

`ClipSmartApp._should_clean` gates it. OCR output has genuine artifacts to
repair; text the user copied deliberately does not, and there any rewrite is
corruption. `clean_text_clips` (default `false`) opts text clips back in.
Shift+Enter / Shift-click forces raw regardless — keep that escape hatch working.

The prompt in `engine/transformer.py` must keep telling the model to preserve
line structure. An earlier version instructed it to "collapse unnecessary line
breaks", which fought directly against the layout reconstruction above.

## Preview text and paste text are different things

`HistoryItem.preview()` collapses whitespace and ellipsizes — it is for the
flyout row label and **must never reach the clipboard**. `HistoryItem.paste_text()`
is the real payload (`text` for text clips, `ocr_text` for images). Keep them
separate; a bug that pastes the preview looks exactly like a formatting bug.

## Async and Qt

One event loop: qasync drives Qt and asyncio together, so `main.py` may `await`
directly in Qt slots. Consequences:

- Blocking work (OCR, torch import, psutil) must go through
  `loop.run_in_executor`. `easyocr`/`torch` are imported lazily inside
  `_ensure_reader`, and only when the easyocr path is actually reached — a
  machine served by Windows OCR never imports torch at all, so don't "simplify"
  that back to a module-level import. `windows_ocr` blocks on
  `recognize_async(...).get()`, which is correct *because* it runs on an
  executor thread; do not introduce a second event loop for it.
- `main()` stores the `ClipSmartApp` on the QApplication as a property. Qt holds
  only a weak reference to the object behind a bound-method slot, so dropping
  that reference silently disconnects the hotkey. Don't "clean it up".
- Cancel tasks on eviction and shutdown; `_on_item_evicted` and `quit()` do this.

## Other things worth knowing

- `EchoGuard` (`core/clipboard_manager.py`) suppresses our own paste bouncing
  back in as a new clip. Any new code path that writes to the clipboard must call
  `expect()` first, or history will fill with duplicates.
- Only `CF_UNICODETEXT` is read and written. There is no encode/decode step on
  the text path — if text looks corrupted, the cause is upstream in OCR or the
  LLM, not the clipboard I/O.
- `Settings.load` drops unknown keys and tolerates a corrupt file, so adding a
  field is backward compatible and an old `config.json` upgrades silently. Add
  new keys to the README's config table too.
- State lives in `%APPDATA%\ClipSmart` (`config.json`, `history.json`, `thumbs/`,
  `clipsmart.log`); `CLIPSMART_HOME` overrides the whole directory.
- The git repository is rooted at the user's home directory, not this folder, so
  `git status` here is noisy. Scope git commands to this path.
