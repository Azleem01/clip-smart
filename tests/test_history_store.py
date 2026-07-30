"""Tests for the disk-backed clipboard history."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from core.history_store import HistoryItem, HistoryStore, fingerprint


def _store(store_dir, **kwargs) -> HistoryStore:
    return HistoryStore(data_dir=store_dir, **kwargs)


def _image(color=(255, 0, 0), size=(64, 48)) -> Image.Image:
    return Image.new("RGB", size, color)


# ------------------------------------------------------------------- text clips
def test_add_text_skips_blanks_and_consecutive_duplicates(store_dir):
    store = _store(store_dir)
    assert store.add_text("hello") is not None
    assert store.add_text("hello") is None, "consecutive duplicate should be dropped"
    assert store.add_text("   ") is None
    assert store.add_text("") is None
    assert store.add_text("world") is not None
    assert len(store) == 2
    store.close()


def test_iteration_is_newest_first(store_dir):
    store = _store(store_dir)
    store.add_text("first")
    store.add_text("second")
    assert [i.text for i in store] == ["second", "first"]
    store.close()


# --------------------------------------------------------------------- eviction
def test_eviction_unlinks_thumb_and_notifies(store_dir):
    evicted: list[HistoryItem] = []
    store = _store(store_dir, limit=2, on_evict=evicted.append)

    first = store.add_image(_image((255, 0, 0)))
    assert first is not None
    thumb = store_dir / "thumbs" / f"{first.id}.png"
    assert thumb.exists()

    store.add_text("b")
    store.add_text("c")  # pushes the image out

    assert len(store) == 2
    assert not thumb.exists(), "evicted thumbnail should be deleted"
    assert [i.id for i in evicted] == [first.id]
    store.close()


def test_set_limit_shrinks_and_cleans_up(store_dir):
    store = _store(store_dir, limit=5)
    for n in range(5):
        store.add_text(f"clip {n}")
    store.set_limit(2)
    assert [i.text for i in store] == ["clip 4", "clip 3"]
    assert store.limit == 2
    store.close()


# ---------------------------------------------------------------------- images
def test_identical_image_is_deduplicated(store_dir):
    """One copy publishes several clipboard formats; only store it once."""
    store = _store(store_dir)
    assert store.add_image(_image((0, 128, 255))) is not None
    assert store.add_image(_image((0, 128, 255))) is None
    assert len(store) == 1
    store.close()


def test_different_images_are_both_stored(store_dir):
    store = _store(store_dir)
    assert store.add_image(_image((0, 0, 0))) is not None
    assert store.add_image(_image((255, 255, 255))) is not None
    assert len(store) == 2
    store.close()


def test_fingerprint_distinguishes_size_and_content():
    assert fingerprint(_image((10, 20, 30))) == fingerprint(_image((10, 20, 30)))
    assert fingerprint(_image((10, 20, 30))) != fingerprint(_image((30, 20, 10)))
    assert fingerprint(_image(size=(64, 48))) != fingerprint(_image(size=(48, 64)))


def test_image_dedup_survives_restart(store_dir):
    """The last-image hash is restored from disk, so a reboot can't duplicate."""
    store = _store(store_dir)
    store.add_image(_image((7, 7, 7)))
    store.flush()
    store.close()

    reopened = _store(store_dir)
    assert len(reopened) == 1
    assert reopened.add_image(_image((7, 7, 7))) is None
    reopened.close()


def test_load_image_releases_the_file_handle(store_dir):
    store = _store(store_dir)
    item = store.add_image(_image((3, 4, 5)))
    assert item is not None
    loaded = item.load_image()
    assert loaded is not None
    assert loaded.size == (64, 48)
    # A leaked handle would keep the PNG locked on Windows.
    store.clear()
    assert not (store_dir / "thumbs" / f"{item.id}.png").exists()
    store.close()


# ------------------------------------------------------------------------- OCR
def test_ocr_result_round_trips_to_disk(store_dir):
    store = _store(store_dir)
    item = store.add_image(_image())
    assert item is not None
    assert store.set_ocr_result(item.id, "extracted words", "done") is True
    store.flush()
    store.close()

    reopened = _store(store_dir)
    restored = reopened.get(item.id)
    assert restored is not None
    assert restored.ocr_text == "extracted words"
    assert restored.ocr_state == "done"
    assert restored.paste_text() == "extracted words"
    reopened.close()


def test_ocr_engine_stamp_round_trips(store_dir):
    """Which backend read a clip has to survive a restart — it is what tells a
    later launch the text predates a better engine and is worth redoing."""
    store = _store(store_dir)
    item = store.add_image(_image())
    assert item is not None
    store.set_ocr_result(item.id, "words", "done", "easyocr")
    store.flush()
    store.close()

    reopened = _store(store_dir)
    restored = reopened.get(item.id)
    assert restored is not None and restored.ocr_engine == "easyocr"
    reopened.close()


def test_history_written_before_the_stamp_existed_loads(store_dir):
    """An entry from an older version has no ocr_engine key; it must load as
    unknown rather than being dropped."""
    store = _store(store_dir)
    item = store.add_image(_image())
    assert item is not None
    store.set_ocr_result(item.id, "words", "done", "windows")
    store.flush()
    store.close()

    path = store_dir / "history.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    for entry in entries:
        entry.pop("ocr_engine", None)
    path.write_text(json.dumps(entries), encoding="utf-8")

    reopened = _store(store_dir)
    restored = reopened.get(item.id)
    assert restored is not None
    assert restored.ocr_engine is None
    assert restored.ocr_text == "words"
    reopened.close()


def test_pending_ocr_is_reset_on_load(store_dir):
    """A restart mid-OCR must leave the item retryable, not stuck 'pending'."""
    store = _store(store_dir)
    item = store.add_image(_image())
    assert item is not None
    store.mark_ocr_pending(item.id)
    store.flush()
    store.close()

    reopened = _store(store_dir)
    restored = reopened.get(item.id)
    assert restored is not None and restored.ocr_state == "none"
    reopened.close()


def test_set_ocr_result_reports_eviction(store_dir):
    store = _store(store_dir, limit=1)
    item = store.add_image(_image())
    assert item is not None
    store.add_text("pushes the image out")
    assert store.set_ocr_result(item.id, "text", "done") is False
    store.close()


def test_preview_prefers_ocr_text():
    plain = HistoryItem(id="1", kind="image", timestamp=0.0)
    assert plain.preview() == "Image"

    plain.ocr_state = "pending"
    assert "reading text" in plain.preview()

    plain.ocr_state = "done"
    plain.ocr_text = "hello  from\nthe screenshot"
    assert plain.preview() == "hello from the screenshot"


def test_preview_truncates_long_text():
    item = HistoryItem(id="1", kind="text", timestamp=0.0, text="x" * 200)
    preview = item.preview(limit=10)
    assert preview == "x" * 10 + "…"


# ------------------------------------------------------------------ persistence
def test_save_is_atomic_and_leaves_no_temp_file(store_dir):
    store = _store(store_dir)
    store.add_text("persisted")
    store.flush()
    assert (store_dir / "history.json").exists()
    assert not list(store_dir.glob("*.tmp")), "temp file should be renamed away"
    store.close()


def test_corrupt_history_json_does_not_crash(store_dir):
    (store_dir / "history.json").write_text("{ this is not json", encoding="utf-8")
    store = _store(store_dir)
    assert len(store) == 0
    assert store.add_text("still works") is not None
    store.close()


def test_one_bad_entry_does_not_discard_the_whole_history(store_dir):
    """Regression: a single unparseable entry used to wipe every clip."""
    payload = [
        {"id": "a", "kind": "text", "timestamp": 1.0, "text": "keep me"},
        "not an object at all",
        {"id": "b", "kind": "text", "timestamp": 2.0},  # missing text
        {"id": "c", "kind": "text", "timestamp": 3.0, "text": "keep me too"},
    ]
    (store_dir / "history.json").write_text(json.dumps(payload), encoding="utf-8")

    store = _store(store_dir)
    assert [i.text for i in store] == ["keep me too", "keep me"]
    store.close()


def test_unknown_fields_from_a_newer_version_are_ignored(store_dir):
    payload = [
        {
            "id": "a",
            "kind": "text",
            "timestamp": 1.0,
            "text": "hi",
            "some_future_field": {"nested": True},
        }
    ]
    (store_dir / "history.json").write_text(json.dumps(payload), encoding="utf-8")

    store = _store(store_dir)
    assert [i.text for i in store] == ["hi"]
    store.close()


def test_image_entry_without_its_thumb_is_dropped(store_dir):
    payload = [
        {
            "id": "gone",
            "kind": "image",
            "timestamp": 1.0,
            "thumb_path": str(store_dir / "thumbs" / "missing.png"),
        }
    ]
    (store_dir / "history.json").write_text(json.dumps(payload), encoding="utf-8")

    store = _store(store_dir)
    assert len(store) == 0
    store.close()


def test_orphan_thumbs_are_swept_on_load(store_dir):
    thumbs = store_dir / "thumbs"
    thumbs.mkdir(exist_ok=True)
    orphan = thumbs / "orphan.png"
    _image().save(orphan)

    store = _store(store_dir)
    assert not orphan.exists(), "unreferenced thumbnail should be swept"
    store.close()


def test_referenced_thumbs_survive_the_sweep(store_dir):
    store = _store(store_dir)
    item = store.add_image(_image())
    assert item is not None
    store.flush()
    store.close()

    reopened = _store(store_dir)
    assert (store_dir / "thumbs" / f"{item.id}.png").exists()
    assert len(reopened) == 1
    reopened.close()


@pytest.mark.parametrize("root", ["{}", '"a string"', "42"])
def test_non_list_history_root_is_rejected(store_dir, root):
    (store_dir / "history.json").write_text(root, encoding="utf-8")
    store = _store(store_dir)
    assert len(store) == 0
    store.close()
