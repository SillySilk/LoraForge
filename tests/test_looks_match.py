"""Telling people apart without a face, unknown men and women, and the box-checking screen."""
import json
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from core import looks_match as lm, named_captions as nc, whos_who as ww
from tests.test_box_captions_run import _layout, script
from tests.test_whos_who import _NoFaces, _set

_app = QApplication.instance() or QApplication([])
SIZE, CANVAS = (640, 480), (1280, 960)
FOUND = [{"n": 1, "name": "Woman1", "bbox": [0, 0, 600, 960]},
         {"n": 2, "name": "Man1", "bbox": [640, 0, 1280, 960]}]


@pytest.fixture
def folder(tmp_path):
    f = _set(tmp_path, "Jack_001_Character.png", "Janet_001_Character.png",
             "Jack-Janet_001_Character.png")
    ww.scan(f, _NoFaces())
    return f


def _job(folder, name="Jack-Janet_001_Character.png"):
    return next(j for j in ww.layout_jobs(folder) if Path(j["image"]).name == name)


def _sees(pick):
    pick(FOUND)
    return {"summary": {"caption": "A room.\nJack: a suit.\nJanet: a dress."},
            "items": [{"label": "character", "caption": "Jack"}]}


def test_an_answer_that_depends_on_the_order_settles_nothing():
    crops = [Image.new("RGB", (50, 90))] * 2
    said = lambda *replies: (lambda _i, _p, _t, r=list(replies): r.pop(0))
    assert lm.which(said("2", "1"), crops, crops) == 1
    assert lm.which(said("Number 1.", "2"), crops, crops) == 0
    assert lm.which(said("1", "1"), crops, crops) is None
    assert lm.which(said("NONE"), crops, crops) is None
    assert lm.which(said("7"), crops, crops) is None


def test_a_box_two_people_claim_is_nobodys(monkeypatch, folder):
    image, solo = Image.new("RGB", SIZE), [str(Path(folder) / "Jack_001_Character.png")]
    boxes = {4: [0, 0, 300, 480], 7: [320, 0, 640, 480]}
    monkeypatch.setattr(lm, "which", lambda *_a: 1)
    assert lm.match(image, boxes, {"Jack": solo}, None, print) == {"Jack": 7}
    assert lm.match(image, boxes, {"Jack": solo, "Janet": solo}, None, print) == {}
    assert lm.match(image, boxes, {"Jack": []}, None, print) == {}


def test_two_people_without_faces_are_placed_by_looks(monkeypatch, folder):
    job = _job(folder)
    assert {n: [Path(p).name for p in v] for n, v in job["solos"].items()} == {
        "Jack": ["Jack_001_Character.png"], "Janet": ["Janet_001_Character.png"]}
    monkeypatch.setattr("core.moss_layout.canvas_size", lambda w, h: CANVAS)
    monkeypatch.setattr(lm, "match", lambda _i, boxes, people, *_a: dict(zip(people, [2, 1])))
    monkeypatch.setattr("core.moss_layout.layout_for", _layout([_sees])[0])
    draft, who = script.draft_for(job, None)
    assert draft and [(p["name"], p["looks_match"], p["looks"]) for p in who] == [
        ("Janet", True, "a dress."), ("Jack", True, "a suit.")]


class _Quiet:
    at_once = 1

    ask = close = staticmethod(lambda *_a: "")


def test_people_nobody_can_tell_apart_are_asked_about(monkeypatch, folder):
    job = _job(folder)
    monkeypatch.setattr("core.moss_layout.canvas_size", lambda w, h: CANVAS)
    monkeypatch.setattr(lm, "match", lambda *_a: {})
    monkeypatch.setattr("core.moss_layout.layout_for", _layout([_sees] * 3)[0])
    assert script.run([job], _Quiet, RuntimeError) == 0
    pid = ww.picture_id(job["image"])
    assert ww.read_layout(folder, pid) is None and len(ww.who_found(folder, pid)) == 2
    data = ww.scan(folder, _NoFaces())
    assert [u["name"] for u in data["pictures"][pid]["unseen"]] == [None, None]
    for who, name in zip(ww.who_found(folder, pid), ("Janet", "Jack")):
        ww.name_box(data, pid, who["box"], name)
    ww.save(folder, data)
    people = _job(folder)["people"]
    placed = ww.place(FOUND, people, SIZE, CANVAS)
    assert {n: p["name"] for n, p in placed.picks().items()} == {1: "Janet", 2: "Jack"}


def test_a_face_nobody_knew_goes_with_the_box_looks_settled():
    people = [{"name": "Jack", "description": "", "face": None}]
    placed = ww.place(FOUND, people, SIZE, CANVAS, [[100, 20, 150, 80], [450, 20, 500, 80]], 1)
    assert placed.missing() == ["Jack"]
    ruled = [{"box": [100, 20, 150, 80], "face": True}]
    assert list(ww.open_boxes(FOUND, placed, ruled, SIZE, CANVAS)) == [2]
    got = ww.claim(placed, {"Jack": 2})
    assert got.missing() == [] and got.owner == {0: 2, 1: 1} and len(got.faces) == 2
    assert ww.box_doubts(FOUND, got, CANVAS, 1) == []


def test_unknown_men_and_women_are_called_that(folder):
    data, job = ww.load(folder), _job(folder, "Jack_001_Character.png")
    pid, plain = ww.picture_id(job["image"]), job["mark"]
    ww.name_box(data, pid, [500, 0, 1000, 1000], ww.UNKNOWN_WOMAN)
    ww.save(folder, data)
    job = _job(folder, "Jack_001_Character.png")
    assert job["mark"] != plain and [p["name"] for p in job["people"]] == ["Jack"]
    pick = script.Picker(job, SIZE)
    pick.canvas = CANVAS
    assert {n: p["name"] for n, p in pick(FOUND).items()} == {1: "Jack", 2: "unknown woman"}
    who = pick.who({"summary": {"caption": "Room.\nJack: a suit.\nAn unknown woman has red hair."}})
    assert [(p["name"], p["label"], p["unknown"]) for p in who] == [
        ("Jack", "", False), ("", "unknown woman", True)]
    assert who[1]["looks"] == "An unknown woman has red hair."
    text = nc.prompt("Describe.", who)
    assert "- unknown woman:" in text and "someone unnamed" not in text
    assert ww.number_unknowns(["unknown man", "", "unknown man"]) == [
        "unknown man", "", "another unknown man"]


def test_an_unknown_picked_for_one_picture_still_has_their_looks_read():
    from core.moss_layout import _apply_picks, with_name
    names = {"a": "Man1", "b": "Woman1"}
    picks = {1: {"abbr": "", "name": "unknown man", "description": "", "unknown": True},
             2: {"abbr": "MM", "name": "Mandy", "description": ""}}
    known = _apply_picks(lambda _f: picks, names, {"a": [0, 0, 9, 9], "b": [9, 0, 19, 9]})
    assert names == {"a": "unknown man", "b": "(MM)"} and list(known) == ["b"]
    assert with_name("An unknown man waves.", "unknown man") == "An unknown man waves."
    assert with_name("He waves.", "unknown man") == "unknown man: He waves."


def _boxed(folder):
    job = _job(folder)
    who = [{"name": n, "label": "", "face": False, "box": b, "where": "", "looks": "Tall.",
            "looks_match": True} for n, b in (("Jack", [0, 0, 480, 1000]), ("Janet", [500, 0, 1000, 1000]))]
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    draft = {"width": 1280, "height": 960, "summary": {"caption": "x"}, "items": [
        {"label": "text", "text": '"EXIT"', "caption": "A sign", "bbox": [0, 0, 128, 96]}]}
    out.write_text(json.dumps({"people": job["mark"], "who": who, "draft": draft}), encoding="utf-8")
    return ww.picture_id(job["image"])


def _window(folder, only=True):
    from core.characters import DatasetCharacters
    from core.dataset_manager import scan_folder
    from ui.image_editor import ImageEditorDialog
    w = ImageEditorDialog(scan_folder(folder), 0, DatasetCharacters(), folder=folder,
                          resolution=1024, only_unchecked=only)
    return w, w._boxes


def test_the_box_screen_swaps_names_and_remembers_what_was_checked(folder):
    pid = _boxed(folder)
    w, d = _window(folder)
    assert len(w._items) == 1 and d._pid == pid
    assert [m[1] for m in d._picture._marks] == ['"EXIT"', "1  Jack", "2  Janet"]
    combo = d._combos[0]
    combo.setCurrentIndex(combo.findData("Janet"))
    combo.activated.emit(0)
    assert [c.currentData() for c in d._combos] == ["Janet", None]     # a name is in one place
    d._combos[1].setCurrentIndex(d._combos[1].findData("Jack"))
    d._combos[1].activated.emit(0)
    assert "next captioning run" in d._state.text() and not d._edit.isEnabled()
    spots = {p["name"]: p["spot"][0] for p in _job(folder)["people"]}
    assert spots == {"Janet": 0.0, "Jack": 320.0}
    d._confirm()
    assert ww.is_checked(folder, pid) and not w._items and not w._stack.isEnabled()
    w._only.setChecked(False)
    assert len(w._items) == 3 and w._stack.isEnabled()
    w.close()


def test_right_boxes_can_be_confirmed_or_made_again(folder):
    pid = _boxed(folder)
    waiting = lambda: any(ww.picture_id(j["image"]) == pid for j in ww.layout_jobs(folder))
    w, d = _window(folder)
    d._confirm()
    assert ww.is_checked(folder, pid) and not waiting()       # approved boxes stay
    w._only.setChecked(False)
    w.show_image(next(i["image_path"] for i in w._items if ww.picture_id(i["image_path"]) == pid))
    d._redo()
    assert not ww.is_checked(folder, pid)
    assert waiting() and "next captioning run" in d._state.text()
    w.close()


def test_the_caption_tab_draws_the_layout_on_the_picture(tmp_path, monkeypatch):
    from ui import caption_tab as ct
    tab = ct.CaptionTab()
    tab._style.setCurrentIndex(tab._style.findData(ct.LAYOUT_STYLE))
    draft = {"width": 1280, "height": 960}
    monkeypatch.setattr(ct, "check_layout_text", lambda t: (
        {**draft, "items": [{"label": "character", "caption": "Jack waves", "bbox": [0, 0, 640, 960]}]}
        if t else None, ""))
    tab._result.setPlainText("layout")
    assert tab._drop._marks[0][:2] == ((0, 0, 0.5, 1), "Jack waves")
    tab._result.setPlainText("")
    assert tab._drop._marks == []
