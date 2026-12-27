"""The picture window's "Rerun names": one picture looked at again for who is who."""
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QMessageBox

from core import caption_policy as cp, joycaption, looks_match as lm, whos_who as ww
from core.caption_runner import CaptionJob, plan_stages
from tests.test_picture_window import PAIR, _pid, folder  # noqa: F401  (a fixture)
from ui import dataset_tab as dt

_app = QApplication.instance() or QApplication([])
IMAGE = Image.new("RGB", (640, 480))
BOXES = {0: [0, 0, 300, 480], 1: [320, 0, 640, 480]}


def _people(folder, **change):
    raw = ww.raw_layout(folder, _pid(folder))
    for p in raw["who"]:
        p.update(change)
    ww.write_layout(folder, _pid(folder), raw)


@pytest.fixture
def solos(folder):
    return {n: [str(Path(folder) / f"{n}_001_Character.png")] for n in ("Jack", "Janet")}


def test_votes_name_only_a_clear_winner():
    both = {("Jack", 0): 4, ("Janet", 1): 4}
    assert lm.settle(both, both) == {"Jack": 0, "Janet": 1}
    split = {("Jack", 0): 2, ("Jack", 1): 2}
    assert lm.settle(split, split) == {}
    # Named only by the question that names strangers too.
    assert lm.settle({("Jack", 0): 4}, {}) == {}
    # Both look like box 0, but Janet far more so: Jack is not pushed into what is left.
    votes = {("Jack", 0): 2, ("Janet", 0): 6}
    assert lm.settle(votes, votes) == {"Janet": 0}


def test_a_hard_look_asks_both_ways_and_wants_steady_answers(solos):
    asked = []

    def steady(_image, prompt, _n):         # Jack is asked about first, then Janet, then boxes
        asked.append(prompt)
        return "12" [[0, 1, 1, 0, 0, 1, 1, 0][len(asked) - 1]]
    assert lm.look_hard(IMAGE, BOXES, solos, steady, print) == {"Jack": 0, "Janet": 1}
    assert len(asked) == 8 and "names are known" in asked[-1] and "names are known" not in asked[0]
    assert lm.look_hard(IMAGE, BOXES, solos, lambda *_a: "1", print) == {}   # always the first
    assert lm.look_hard(IMAGE, BOXES, solos, lambda *_a: "NONE", print) == {}
    assert lm.look_hard(IMAGE, BOXES, {"Jack": []}, steady, print) == {}


def test_only_unsure_names_are_looked_at_again(folder):
    image = str(Path(folder) / PAIR)
    assert ww.names_job(folder, image)["boxes"] == {}            # they were named with certainty
    _people(folder, looks_match=True)
    job = ww.names_job(folder, image)
    assert sorted(job["boxes"]) == [0, 1] and sorted(job["solos"]) == ["Jack", "Janet"]
    assert [Path(p).name for p in job["solos"]["Jack"]] == ["Jack_001_Character.png"]
    data = ww.load(folder)
    ww.name_box(data, _pid(folder), ww.raw_layout(folder, _pid(folder))["who"][0]["box"], "Jack")
    ww.save(folder, data)
    job = ww.names_job(folder, image)                            # the user's word stands
    assert sorted(job["boxes"]) == [1] and list(job["solos"]) == ["Janet"]


def test_the_script_writes_what_it_found(folder, solos):
    path = Path(__file__).resolve().parents[1] / "scripts" / "moss_names_run.py"
    spec = importlib.util.spec_from_file_location("names_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    job = json.loads(json.dumps({"image": str(Path(folder) / PAIR), "boxes": BOXES, "solos": solos}))
    replies = iter("12211221")
    out = Path(folder).parent / "out.json"
    mod.run([job, {**job, "image": "gone.png"}], out, lambda *_a: next(replies))
    assert json.loads(out.read_text(encoding="utf-8")) == [
        {"image": job["image"], "found": {"Jack": 0, "Janet": 1}},
        {"image": "gone.png", "found": {}}]


def test_one_pictures_run_touches_nothing_else(folder):
    image = str(Path(folder) / PAIR)
    job = CaptionJob(dataset_folder=folder, sdscripts_path="s", policy=cp.KEEP, only=[image],
                     chain=["layout", "describe", "combine"])
    assert plan_stages(job, cp.scan(folder)) == [("describe", [image]), ("combine", [image])]
    ww.redo_boxes(folder, _pid(folder))
    assert plan_stages(job, cp.scan(folder))[0] == ("layout", [image])
    args = joycaption.build_args("run.py", folder, redo_file="r.txt", only_redo=True)
    assert "--only_redo" in args and "--redo_file=r.txt" in args


class _Tab:
    """A Dataset tab with the picture open and every model run faked."""

    def __init__(self, folder, monkeypatch, found, yes=True):
        self.tab = t = dt.DatasetTab()
        t.load_folder_path(folder)
        t.set_sdscripts_path("s")
        self.looked, self.jobs, self.asked = [], [], []

        def look(_sd, jobs, *_a):
            self.looked += jobs
            t._names.found = {j["image"]: found for j in jobs} if found is not None else {}
            t._names.finished.emit(found is not None)
        monkeypatch.setattr(t._names, "start_names", look)
        monkeypatch.setattr(dt, "layout_model_problem", lambda _m: "")
        monkeypatch.setattr(t._runner, "start", lambda job: self.jobs.append(job) or True)
        monkeypatch.setattr(dt.QMessageBox, "exec", lambda box: (
            self.asked.append(box.text()) or (QMessageBox.Yes if yes else QMessageBox.No)))
        monkeypatch.setattr(dt.ImageEditorDialog, "exec", lambda _s: None)
        self.path = next(i["image_path"] for i in t._image_data
                         if Path(i["image_path"]).name == PAIR)
        t._open_image_editor(self.path)
        # exec() is over at once here, so put the window back as if it were still open.
        self.window = next(w for w in t.findChildren(dt.ImageEditorDialog))
        t._editor = self.window
        self.pane = self.window.boxes()


def test_found_names_are_agreed_to_then_only_that_picture_is_rewritten(folder, monkeypatch):
    _people(folder, looks_match=True)
    x = _Tab(folder, monkeypatch, {0: "Janet", 1: "Jack"})
    x.pane._names.click()
    assert "1  Janet\n2  Jack" in x.asked[0]
    assert [c.currentData() for c in x.pane._combos] == ["Janet", "Jack"]
    job, = x.jobs
    assert job.only == [x.path] and job.chain[0] == "layout" and "describe" in job.chain
    assert x.pane._names.text() == "Stop" and x.pane._names.isEnabled()
    x.tab._on_caption_finished(True)            # no "all steps complete" box for one picture
    assert len(x.asked) == 1 and "Done" in x.pane._note.text()
    assert x.pane._names.text() == "Rerun names" and x.tab._names_path == ""


def test_saying_no_changes_nothing(folder, monkeypatch):
    _people(folder, looks_match=True)
    before = (Path(folder) / ww.FILE).read_bytes()
    x = _Tab(folder, monkeypatch, {0: "Janet", 1: "Jack"}, yes=False)
    x.pane._names.click()
    assert not x.jobs and (Path(folder) / ww.FILE).read_bytes() == before
    assert "Nothing was changed" in x.pane._note.text()


def test_somebody_still_unknown_is_left_to_the_user(folder, monkeypatch):
    _people(folder, looks_match=True)
    x = _Tab(folder, monkeypatch, {})
    x.pane._names.click()
    assert not x.jobs and "Still can't tell which one is Jack or Janet" in x.pane._note.text()


def test_known_people_go_straight_to_the_description(folder, monkeypatch):
    x = _Tab(folder, monkeypatch, None)
    Path(x.path).with_suffix(".nl").write_text("Jack waves at Janet.", encoding="utf-8")
    x.pane._names.click()
    assert not x.looked and not x.asked and len(x.jobs) == 1
    x.tab._on_caption_finished(False)
    Path(x.path).with_suffix(".txt").write_text("my own words", encoding="utf-8")
    x.pane._names.click()
    assert "by hand" in x.asked[0]


def test_it_waits_its_turn_for_the_graphics_card(folder, monkeypatch):
    x = _Tab(folder, monkeypatch, {})
    x.tab.set_gpu_busy_check(lambda: "training is running")
    x.pane._names.click()
    assert not x.looked and not x.jobs and "training is running" in x.pane._note.text()


def _choose(x, monkeypatch, words):
    def pick(box):
        x.asked.append(box.text())
        x.button = next((b for b in box.buttons() if b.text() == words), None)
        return 0
    monkeypatch.setattr(dt.QMessageBox, "exec", pick)
    monkeypatch.setattr(dt.QMessageBox, "clickedButton", lambda _b: x.button)
    monkeypatch.setattr(dt.QMessageBox, "information",
                        lambda _p, _t, text, *_a: x.asked.append(text))
    x.tab._editor = None


@pytest.mark.parametrize("words", ["Keep and remake them now", "Keep, remake on the next run",
                                   "Don't keep"])
def test_a_whole_set_check_asks_before_it_keeps_anything(folder, monkeypatch, words):
    _people(folder, looks_match=True)
    before = (Path(folder) / ww.FILE).read_bytes()
    x = _Tab(folder, monkeypatch, {0: "Janet", 1: "Jack"})
    _choose(x, monkeypatch, words)
    ticks = []
    x.tab.caption_tick.connect(lambda *a: ticks.append(a))
    x.tab.check_names()
    x.tab._on_names_log(f"[Names] (1/1) {PAIR}: 2 of 2 found")
    assert ticks == [("Names", 0, 1), ("Names", 1, 1)]
    assert [Path(j["image"]).name for j in x.looked] == [PAIR]       # solo pictures are skipped
    assert f"{PAIR}: Janet, Jack" in x.asked[0]
    kept = words != "Don't keep"
    assert ((Path(folder) / ww.FILE).read_bytes() != before) == kept
    assert [j.only for j in x.jobs] == ([[x.path]] if "now" in words else [])
    if kept:
        data = ww.load(folder)
        assert ww.box_answers(data, _pid(folder), ww.who_found(folder, _pid(folder))) == [
            "Janet", "Jack"]
        assert any(j["image"] == x.path for j in ww.layout_jobs(folder))


def test_a_check_that_agrees_changes_nothing(folder, monkeypatch):
    _people(folder, looks_match=True)
    x = _Tab(folder, monkeypatch, {0: "Jack", 1: "Janet"})
    _choose(x, monkeypatch, "")
    x.tab.check_names()
    assert "no names to add or change" in x.asked[0]
    _people(folder, looks_match=False)
    x.tab.check_names()
    assert "nothing to check" in x.asked[1] and len(x.looked) == 1


def test_a_remake_leaves_typed_captions_and_failed_pictures(folder, monkeypatch):
    from core.caption_runner import CaptionRunner
    pair = str(Path(folder) / PAIR)
    a, b = (i for i in ww.pictures(folder) if i != pair)
    c = pair
    for i in (a, b, c):
        Path(i).with_suffix(".nl").write_text("words", encoding="utf-8")
        Path(i).with_suffix(".txt").write_text("words", encoding="utf-8")
    Path(a).with_suffix(".txt").write_text("mine", encoding="utf-8")
    job = CaptionJob(dataset_folder=folder, sdscripts_path="s", policy=cp.KEEP, only=[a, b, c],
                     keep_typed=True, chain=["layout", "describe", "combine"])
    plan = dict(plan_stages(job, None))
    assert pair not in plan["layout"] and plan["describe"] == plan["combine"] == [b, c]
    r = CaptionRunner()
    r._job, r._stages = job, [("describe", [b, c]), ("combine", [b, c])]
    assert r._settle_boxes() and r._stages == [("describe", [pair]), ("combine", [pair])]


def test_a_run_looks_harder_only_when_the_quick_look_fails(folder, monkeypatch, solos):
    from tests.test_box_captions_run import script
    tried = []
    monkeypatch.setattr(lm, "look_hard", lambda *_a: tried.append(1) or {"Jack": 0, "Janet": 1})
    monkeypatch.setattr("core.moss_layout.layout_for", lambda image, ask, pick=None, **_k: (
        got.append(pick.match(BOXES, ["Jack", "Janet"])) or None))
    job = {"image": str(Path(folder) / PAIR), "people": [], "solos": solos}
    got = []
    monkeypatch.setattr(lm, "match", lambda *_a: {"Jack": 0, "Janet": 1})
    script.draft_for(job, None)
    assert not tried
    monkeypatch.setattr(lm, "match", lambda *_a: {"Jack": 0})
    script.draft_for(job, None)
    assert tried and got[-1] == {"Jack": 0, "Janet": 1}
