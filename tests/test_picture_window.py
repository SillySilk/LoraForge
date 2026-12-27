"""The picture window: what each box says, what MOSS trains on, following a run, and boxes
edited in Forge's MOSS Layout coming back."""
import copy
import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from core import forge_api, layout_edits as le, moss_captions, named_captions as nc, whos_who as ww
from core.moss_layout import validate_draft
from tests.test_looks_match import _window
from tests.test_whos_who import _NoFaces, _set
from ui import box_view

_app = QApplication.instance() or QApplication([])
PAIR = "Jack-Janet_001_Character.png"
DRAFT = {
    "width": 1280, "height": 960, "bbox_coord_space": "abs", "bbox_format": "xyxy",
    "summary": {"meta": ["photo"], "canvas": "single",
                "caption": "A room.\nJack: a suit.\nJanet: a dress."},
    "items": [
        {"label": "character", "caption": "Jack waves", "bbox": [0, 0, 600, 960]},
        {"label": "character", "caption": "Janet sits", "bbox": [640, 0, 1280, 960]},
        {"label": "text", "text": '"EXIT"', "caption": "A sign", "bbox": [0, 0, 128, 96]}]}


@pytest.fixture
def folder(tmp_path):
    f = _set(tmp_path, "Jack_001_Character.png", "Janet_001_Character.png", PAIR)
    ww.scan(f, _NoFaces())
    job = next(j for j in ww.layout_jobs(f) if Path(j["image"]).name == PAIR)
    assert validate_draft(DRAFT) == ""
    who = le.who_from(DRAFT, ["Jack", "Janet"], [])
    Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
    ww.write_layout(f, _pid(f), {"image": job["image"], "people": job["mark"], "who": who,
                                 "draft": copy.deepcopy(DRAFT)})
    Path(job["image"]).with_suffix(".txt").write_text("Jack waves at Janet.", encoding="utf-8")
    return f


def _pid(folder):
    return ww.picture_id(str(Path(folder) / PAIR))


def _open(folder):
    w, d = _window(folder)
    assert d._pid == _pid(folder)
    return w, d


def _due(folder):
    return [Path(p).name for p in nc.outdated(folder)]


def _jobs(folder, **kw):
    return [Path(j["image"]).name for j in ww.layout_jobs(folder, **kw)]


def test_a_click_reads_the_smallest_box_in_full(folder):
    w, d = _open(folder)
    pic = d._picture
    shown = pic.pixmap()
    left, top = (pic.width() - shown.width()) / 2, (pic.height() - shown.height()) / 2
    at = lambda x, y: pic.mark_at(left + x * shown.width(), top + y * shown.height())
    d._pick(at(0.02, 0.02))
    assert d._box_text.toPlainText() == 'Exact words: "EXIT"\n\nA sign'
    d._pick(at(0.3, 0.5))
    assert d._box_text.toPlainText() == "Jack waves"
    assert at(0.485, 0.5) == -1
    d._pick(-1)
    assert d._box_text.toPlainText().startswith("A room.")
    w.close()


def test_what_moss_trains_on_is_what_the_run_writes(folder):
    from ui.image_editor import TRAINED
    w, _d = _open(folder)
    w._view(TRAINED)
    text = w._trained.toPlainText()
    assert "Person: Jack waves" in text and 'Text "EXIT": A sign' in text
    assert "Jack waves at Janet." in text
    w._raw.setChecked(True)
    image = Path(folder) / PAIR
    moss_captions._write_one(image, folder, 1024)
    assert w._trained.toPlainText().split() == \
        image.with_suffix(moss_captions.EXT).read_text(encoding="utf-8").split()
    w.close()


def test_a_run_locks_the_window_and_follow_moves_it(folder):
    w, d = _open(folder)
    w._only.setChecked(False)
    w.set_running(True)
    w._only.setChecked(True)
    w._follow.setChecked(True)
    assert len(w._items) == 3               # every picture of the run can be followed
    w._follow.setChecked(False)
    assert not d._fetch.isEnabled() and not d._again.isEnabled() and w._caption_edit.isReadOnly()
    w.follow("Janet_001_Character.png")
    here = w.image_name()
    w.show_image("", True)
    other = next(n for n in ("Jack_001_Character.png", PAIR) if n != here)
    txt = (Path(folder) / other).with_suffix(".txt")
    txt.write_text("Fresh from the run.", encoding="utf-8")
    w.follow(other)
    assert w.image_name() == other and w._caption_edit.toPlainText() == "Fresh from the run."
    w._go(1)
    assert not w._follow.isChecked()
    w.set_running(False)
    assert not w._caption_edit.isReadOnly()
    w.close()
    assert txt.read_text(encoding="utf-8") == "Fresh from the run."


def test_an_untouched_caption_is_never_written_over_a_newer_one(folder):
    w, _d = _open(folder)
    txt = (Path(folder) / PAIR).with_suffix(".txt")
    txt.write_text("newer", encoding="utf-8")
    w._go(1)
    w.close()
    assert txt.read_text(encoding="utf-8") == "newer"


def test_a_binned_picture_leaves_the_window(folder):
    w, _d = _open(folder)
    w._only.setChecked(False)
    gone = w._items[w._index]
    Path(gone["image_path"]).unlink()
    Path(gone["txt_path"]).unlink(missing_ok=True)
    w.drop_picture(Path(gone["image_path"]).name)
    assert len(w._items) == 2 and gone not in w._items
    w.close()
    assert not Path(gone["txt_path"]).exists()


def test_changes_are_told_in_words():
    assert le.changes(DRAFT, json.loads(json.dumps(DRAFT))) == []
    new = copy.deepcopy(DRAFT)
    new["items"][0]["bbox"] = [40, 0, 640, 960]
    new["items"][1]["caption"] = "Janet stands"
    new["items"][2] = {"label": "object", "caption": "A lamp", "bbox": [0, 0, 90, 90]}
    assert le.changes(DRAFT, new) == ["Jack waves: moved", "Janet stands: new caption",
                                      'Removed: "EXIT"', "Added: A lamp"]
    assert le.problem(new, DRAFT) == ""
    assert "shape" in le.problem({**new, "width": 1600}, DRAFT)
    assert le.problem([], DRAFT)


def _bring(monkeypatch, d, new, yes=True):
    monkeypatch.setattr(forge_api, "read_layout", lambda _url, path: (new, ""))
    monkeypatch.setattr(box_view.QMessageBox, "exec",
                        lambda _s: QMessageBox.Yes if yes else QMessageBox.No)
    d._bring_back()


def test_edits_come_back_and_stay(folder, monkeypatch):
    nc.record(str(Path(folder) / PAIR), ww.raw_layout(folder, _pid(folder))["who"])
    assert _due(folder) == []
    w, d = _open(folder)
    new = copy.deepcopy(DRAFT)
    new["items"][2]["caption"] = "A green sign"
    _bring(monkeypatch, d, new, yes=False)
    assert ww.raw_layout(folder, _pid(folder))["draft"] == DRAFT
    _bring(monkeypatch, d, new)
    raw = ww.raw_layout(folder, _pid(folder))
    assert raw["draft"]["items"][2]["caption"] == "A green sign" and d.state() == "edited"
    assert _due(folder) == []                       # nobody moved: the description stands
    assert PAIR not in _jobs(folder) and PAIR not in _jobs(folder, redo=True)
    _bring(monkeypatch, d, new)
    assert "same as this one" in d._note.text()
    w.close()


def test_swapped_people_have_only_that_description_redone(folder, monkeypatch):
    nc.record(str(Path(folder) / PAIR), ww.raw_layout(folder, _pid(folder))["who"])
    w, d = _open(folder)
    new = copy.deepcopy(DRAFT)
    new["items"][0]["caption"], new["items"][1]["caption"] = "Janet waves", "An unknown man sits"
    _bring(monkeypatch, d, new)
    who = ww.read_layout(folder, _pid(folder))["who"]
    assert [(p["name"], p["label"], p["unknown"]) for p in who] == [
        ("Janet", "", False), ("", "unknown man", True)]
    assert who[0]["looks"] == "a dress."
    assert _due(folder) == [PAIR] and PAIR not in _jobs(folder)
    nc.record(str(Path(folder) / PAIR), who)
    assert _due(folder) == []
    # Asked for again, they are the app's to make once more.
    monkeypatch.setattr(box_view.QMessageBox, "question", lambda *_a: QMessageBox.Yes)
    d._redo()
    assert PAIR in _jobs(folder) and d.state() == "old"
    w.close()


def test_a_name_changed_after_an_edit_is_pointed_out(folder, monkeypatch):
    w, d = _open(folder)
    new = copy.deepcopy(DRAFT)
    new["items"][2]["caption"] = "A green sign"
    _bring(monkeypatch, d, new)
    data = ww.load(folder)
    ww.name_box(data, _pid(folder), [0, 0, 469, 1000], ww.UNKNOWN_MAN)
    ww.save(folder, data)
    d.show_picture(d._path)
    assert d.state() == "renamed" and "has changed since" in d._state.text()
    w.close()


def test_sending_uses_the_sets_own_folder(folder, monkeypatch):
    calls = []
    monkeypatch.setattr(forge_api, "_post", lambda _u, path, body, *a, **k: (
        calls.append((path, body)) or {"path": body.get("path", "") + ".json"}))
    asked = []
    monkeypatch.setattr(forge_api, "_get", lambda _u, path, *a, **k: (
        asked.append(path) or {"content": json.dumps(DRAFT)}))
    w, d = _open(folder)
    d._send()
    saved = next(b for p, b in calls if p.endswith("/save"))
    assert saved["path"] == f"LoRA Forge/{Path(folder).name}/{Path(PAIR).stem}"
    assert d._note.text().startswith("Sent.")
    d._bring_back()
    assert "same as this one" in d._note.text() and "LoRA%20Forge/" in asked[0]
    w.close()


def test_the_gallery_opens_it_beside_a_run_and_in_front_otherwise(folder, monkeypatch):
    from ui.dataset_tab import DatasetTab
    from ui.image_editor import ImageEditorDialog
    t = DatasetTab()
    t.load_folder_path(folder)
    monkeypatch.setattr(t._runner, "is_running", lambda: True)
    t._active_chain = ["layout", "describe", "combine"]
    t._follow_run()
    ed = t._editor
    assert ed is not None and ed._follow.isChecked()
    t._on_runner_tick("Boxes", 1, 3, PAIR)
    assert ed.image_name() == PAIR
    opened = []
    monkeypatch.setattr(ImageEditorDialog, "exec", lambda s: opened.append(s._only.isChecked()))
    t.check_boxes()                       # Who's who waits for it, so it is never left beside
    assert opened == [True] and t._editor is None


def test_back_returns_to_a_picture_passed_too_soon(folder):
    w, d = _open(folder)                     # only the unchecked ones: passing it empties the list
    assert not w._back.isEnabled()
    d._confirm()
    assert not w._items and w._back.isEnabled()
    w._back.click()
    assert d._pid == _pid(folder) and w._stack.isEnabled() and not w._back.isEnabled()
    assert not ww.is_checked(folder, _pid(folder)) and _jobs(folder).count(PAIR) == 0
    w._only.setChecked(False)                # the same with every picture listed
    w.show_image(str(Path(folder) / PAIR))
    d._confirm()
    w._back.click()
    assert d._pid == _pid(folder) and len(w._items) == 3
    d._confirm()
    w.set_running(True)
    assert not w._back.isEnabled()
    w.set_running(False)
    w.drop_picture(str(Path(folder) / PAIR))
    assert not w._back.isEnabled()
    w.close()
