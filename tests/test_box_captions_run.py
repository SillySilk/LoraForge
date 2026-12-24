"""Box captions through the overnight script, the caption chain, the queue and the screens."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QMessageBox

from core import caption_policy as cp, moss_layout, whos_who as ww
from core.batch import RunDefinition
from core.caption_runner import CaptionJob, CaptionRunner, plan_stages
from tests.test_whos_who import _Finder, _set

_app = QApplication.instance() or QApplication([])
_spec = importlib.util.spec_from_file_location(
    "moss_layout_set_run", Path(__file__).resolve().parents[1] / "scripts" / "moss_layout_set_run.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: QMessageBox.Ok)


@pytest.fixture
def folder(tmp_path):
    f = _set(tmp_path, "Jack_001_Character.png", "Jack_002_Character.png")
    for i in (1, 2):
        (tmp_path / f"Jack_00{i}_Character.txt").write_text("Jack, waving.", encoding="utf-8")
    ww.scan(f, _Finder())
    return f


class _Down(Exception):
    pass


class _Model:
    def __init__(self, log):
        self.log = log
        log.append("open")

    def ask(self, *_a):
        raise AssertionError("the layout is faked here")

    def close(self):
        self.log.append("close")


def _draft(name="Jack"):
    return {"summary": {"caption": f"{name}: They wear a suit."}, "items": [{"label": "character", "caption": name}]}


def _layout(answers):
    """A stand-in for layout_for: each call takes the next answer."""
    calls = []

    def fake(image, ask, omit=(), log=None, think_find=False, pick=None):
        calls.append(think_find)
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        if callable(a):
            return a(pick)
        return a
    return fake, calls


def _run(monkeypatch, folder, answers):
    fake, calls = _layout(answers)
    monkeypatch.setattr(moss_layout, "layout_for", fake)
    log = []
    made = script.run(ww.layout_jobs(folder), lambda: _Model(log), _Down)
    return made, calls, log


def test_every_picture_is_saved_as_it_finishes(monkeypatch, folder, capsys):
    made, _calls, log = _run(monkeypatch, folder, [_draft(), _draft()])
    assert made == 2 and log == ["open", "close"] and ww.layout_jobs(folder) == []
    from core.caption_progress import parse_progress
    ticks = [t for t in map(parse_progress, capsys.readouterr().out.splitlines()) if t]
    assert [(t.phase, t.done, t.total) for t in ticks] == [("Boxes", 1, 2), ("Boxes", 2, 2)]


def test_a_layout_that_loses_a_named_person_is_not_kept(monkeypatch, folder):
    away = lambda pick: pick([{"n": 1, "name": "Man", "bbox": [1200, 900, 1280, 960]}])
    made, calls, _ = _run(monkeypatch, folder, [away, away, _draft("Man"), _draft()])
    assert made == 1 and calls == [False, True, False, True]
    assert len(ww.layout_jobs(folder)) == 1


def test_a_stopped_model_is_loaded_again(monkeypatch, folder):
    made, _calls, log = _run(monkeypatch, folder, [_Down("gone"), _draft(), _draft()])
    assert made == 2 and log == ["open", "close", "open", "close"]


def test_a_model_that_keeps_stopping_ends_the_step(monkeypatch, folder):
    made, _calls, log = _run(monkeypatch, folder, [_Down("x")] * 9)
    assert made == 0 and log.count("open") <= script.MAX_RESTARTS + 1


def test_one_bad_picture_does_not_end_the_night(monkeypatch, folder):
    made, _calls, _ = _run(monkeypatch, folder, [ValueError("bad"), _draft()])
    assert made == 1


def test_text_keeps_its_box_only_when_it_is_really_there():
    draft = {"width": 640, "height": 480, "items": [
        {"label": "text", "text": '"KIMBERLY"', "bbox": [0, 0, 90, 40]},
        {"label": "text", "text": '"EXIT"', "bbox": [200, 0, 300, 40]},
        {"label": "character", "caption": "Jack", "bbox": [0, 0, 640, 480]}]}
    replies = ["NONE", "Exit"]
    got = script.real_text(Image.new("RGB", (640, 480)), draft, lambda *_a: replies.pop(0))
    assert [i.get("text") for i in got["items"]] == ['"EXIT"', None]


# ---- the caption chain and the queue ------------------------------------------

def _job(folder, policy):
    return CaptionJob(dataset_folder=folder, sdscripts_path="s", policy=policy,
                      chain=["describe", "combine", "layout"])


def test_a_captioned_set_still_gets_its_boxes(folder):
    stages = plan_stages(_job(folder, cp.KEEP), cp.scan(folder))
    assert [s for s, _ in stages] == ["layout"] and len(stages[0][1]) == 2
    stages = plan_stages(_job(folder, cp.OVERWRITE), cp.scan(folder))
    assert [s for s, _ in stages] == ["describe", "combine", "layout"]


def test_the_runner_hands_over_the_waiting_pictures(monkeypatch, folder):
    r = CaptionRunner()
    sent, ends = [], []
    monkeypatch.setattr(r._boxes, "start_set", lambda *a: sent.append(a))
    r.finished.connect(ends.append)
    assert r.start(_job(folder, cp.KEEP))
    assert [j["people"][0]["name"] for j in sent[0][1]] == ["Jack", "Jack"]
    r._boxes.finished.emit(True)
    assert ends == [True]


def test_a_model_that_cannot_place_boxes_is_refused(folder):
    r = CaptionRunner()
    ends = []
    r.finished.connect(ends.append)
    job = _job(folder, cp.KEEP)
    job.describe_model_id = "fancyfeast/llama-joycaption-beta-one-hf-llava"
    r.start(job)
    assert ends == [False]


def test_only_moss_runs_use_boxes():
    chain = lambda **kw: RunDefinition("n", "d", 3, **kw).to_caption_job("s", "", cp.KEEP).chain
    assert chain(model="moss", box_captions=True)[-1] == "layout"
    assert "layout" not in chain(model="moss")
    assert "layout" not in chain(model="anima", box_captions=True)
    assert RunDefinition.from_dict({"lora_name": "n", "dataset_folder": "d",
                                    "image_count": 1}).box_captions is False


# ---- the screens ---------------------------------------------------------------

def _wait(dialog):
    dialog._scan.wait()
    _app.processEvents()
    _app.processEvents()


def test_naming_a_face_is_saved_at_once(monkeypatch, tmp_path):
    from ui import whos_who_dialog as wd
    f = _set(tmp_path, "a.png", "b.png")
    monkeypatch.setattr(wd, "FaceFinder", lambda pack: _Finder())
    d = wd.WhosWhoDialog(f, "", False, "jck")
    _wait(d)
    assert len(d._tiles) == 2 and len(d._waiting) == 2
    combo = d._tiles[0]._combo
    combo.setCurrentIndex(combo.findData("jck"))
    combo.activated.emit(combo.currentIndex())
    assert not d._waiting                     # the other photo matched by itself
    assert ww.summary(ww.load(f))["named"] == 2
    seen = []
    d.boxes_toggled.connect(seen.append)
    d._switch.setChecked(True)
    assert seen == [True]
    d._remove(d._data["people"][0])
    assert ww.summary(ww.load(f))["named"] == 0
    d.close()


def test_home_shows_boxes_only_for_moss():
    from ui.main_window import MainWindow
    w = MainWindow()
    w._train_tab.set_model("moss")
    assert not w._home_tab._whos_who_btn.isHidden()
    assert w._home_tab._stage_chips["layout"].isHidden()
    w._train_tab.set_box_captions(True)
    assert not w._home_tab._stage_chips["layout"].isHidden()
    assert w._dataset_tab._build_process_chain()[-1] == "layout"
    w._train_tab.set_model("anima")
    assert w._home_tab._whos_who_btn.isHidden()
    assert "layout" not in w._dataset_tab._build_process_chain()
    w._train_tab.set_box_captions(False)


def test_home_stops_before_an_unattended_run_nobody_is_named_for(tmp_path):
    from ui.main_window import MainWindow
    w = MainWindow()
    w._train_tab.set_model("moss")
    w._train_tab.set_box_captions(True)
    w._dataset_tab.get_folder_path = lambda: _set(tmp_path, "a.png")
    assert w._boxes_ready() is False
    w._train_tab.set_box_captions(False)
    assert w._boxes_ready() is True
