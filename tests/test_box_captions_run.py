"""Box captions through the overnight script, the caption chain, the queue and the screens."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import importlib.util
import json
import types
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
    at_once = 1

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

    def fake(image, ask, omit=(), log=None, think_find=False, pick=None, hint="",
             at_once=1):
        assert think_find or len(calls) == 2     # only a last try skips the look-over
        calls.append(hint)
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
    made, calls, _ = _run(monkeypatch, folder, [away, away, away, _draft("Man"), _draft()])
    assert made == 1 and len(calls) == 5
    assert "earlier try" not in calls[0] and "no box was found" in calls[1]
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


def test_a_missed_stranger_gets_another_try_but_never_fails_the_picture(monkeypatch, folder):
    job = {**ww.layout_jobs(folder)[0], "strangers": [[500, 10, 550, 70]]}
    jack = [{"n": 1, "name": "Man1", "bbox": [0, 0, 640, 960]}]
    both = jack + [{"n": 2, "name": "Man2", "bbox": [700, 0, 1280, 960]}]

    def sees(found):
        def layout(pick):
            pick(found)
            return {"summary": {"caption": "A room.\nJack: They wear a suit.\nMan2 is bald."},
                    "items": [{"label": "character", "caption": "Jack"}]}
        return layout
    monkeypatch.setattr("core.moss_layout.canvas_size", lambda w, h: (1280, 960))
    fake, calls = _layout([sees(jack), sees(both)])
    monkeypatch.setattr(moss_layout, "layout_for", fake)
    _draft_, who = script.draft_for(job, None)
    assert [(p["name"], p["label"], p["face"]) for p in who] == [("Jack", "", True), ("", "Man2", True)]
    assert who[0]["looks"] == "They wear a suit." and who[1]["looks"] == "Man2 is bald."
    assert "no box of their own" in calls[1]
    fake, calls = _layout([sees(jack)] * 3)            # a face in a picture on the wall
    monkeypatch.setattr(moss_layout, "layout_for", fake)
    draft, who = script.draft_for(job, None)
    assert draft and [p["name"] for p in who] == ["Jack"] and len(calls) == 2


# ---- the caption chain and the queue ------------------------------------------

def _job(folder, policy):
    return CaptionJob(dataset_folder=folder, sdscripts_path="s", policy=policy,
                      chain=["layout", "describe", "combine"])


def test_a_captioned_set_still_gets_its_boxes(folder):
    stages = plan_stages(_job(folder, cp.KEEP), cp.scan(folder))
    assert [s for s, _ in stages] == ["layout"] and len(stages[0][1]) == 2
    stages = plan_stages(_job(folder, cp.OVERWRITE), cp.scan(folder))
    assert [s for s, _ in stages] == ["layout", "describe", "combine"]


def test_the_runner_hands_over_the_waiting_pictures(monkeypatch, folder):
    r = CaptionRunner()
    sent, ends = [], []
    monkeypatch.setattr(r._boxes, "start_set", lambda *a: sent.append(a))
    r.finished.connect(ends.append)
    assert r.start(_job(folder, cp.KEEP))
    assert [j["people"][0]["name"] for j in sent[0][1]] == ["Jack", "Jack"]
    for i in (1, 2):
        _save_layout(folder, f"Jack_00{i}_Character.png")
    r._boxes.finished.emit(True)
    assert ends == [True]


WHO = [{"name": "Jack", "label": "", "face": True, "box": [0, 0, 500, 1000],
        "where": "Left side of the image.", "looks": "They wear a suit."}]


def _save_layout(folder, name):
    job = next(j for j in ww.layout_jobs(folder) if Path(j["image"]).name == name)
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"people": job["mark"], "draft": _draft(), "who": WHO}), encoding="utf-8")


class _NoFace:
    def faces(self, image):
        return []


def _big_set(tmp_path, boxed, total=8, finder=_NoFace):
    names = [f"Jack_{i:03}_Character.png" for i in range(1, total + 1)]
    f = _set(tmp_path, *names)
    for n in names:
        (tmp_path / n).with_suffix(".txt").write_text("Jack.", encoding="utf-8")
    ww.scan(f, finder())
    for n in names[:boxed]:
        _save_layout(f, n)
    return f, [str(tmp_path / n) for n in names]


def _finish_boxes(monkeypatch, folder, unboxable, ok=True, bin_error=None):
    """Run the box step with a worker that reports `unboxable`; (ends, binned, removed)."""
    from core import recycle
    r = CaptionRunner()
    ends, binned, removed = [], [], []

    def to_bin(paths):
        if bin_error:
            raise bin_error
        for p in paths:
            binned.append(Path(p).name)
            Path(p).unlink()
    monkeypatch.setattr(recycle, "to_recycle_bin", to_bin)
    monkeypatch.setattr(r._boxes, "start_set", lambda *a: None)
    r.finished.connect(ends.append)
    r.pictures_removed.connect(removed.extend)
    assert r.start(_job(folder, cp.KEEP))
    r._boxes.unboxable = list(unboxable)
    r._boxes.finished.emit(ok)
    return ends, binned, removed


def test_a_retry_of_the_one_stuck_picture_bins_it_and_goes_on(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=7)
    ends, binned, removed = _finish_boxes(monkeypatch, folder, images[7:])
    assert ends == [True] and removed == images[7:]
    assert sorted(binned) == ["Jack_008_Character.png", "Jack_008_Character.txt"]
    assert ww.layout_jobs(folder) == []


def test_a_binned_picture_is_left_out_of_the_later_steps(monkeypatch, tmp_path):
    from core import recycle
    folder, images = _big_set(tmp_path, boxed=7)
    monkeypatch.setattr(recycle, "to_recycle_bin", lambda paths: [Path(p).unlink() for p in paths])
    r, job = CaptionRunner(), _job(folder, cp.OVERWRITE)
    monkeypatch.setattr(r._boxes, "start_set", lambda *a: None)
    monkeypatch.setattr(r._joy, "start", lambda **kw: None)
    assert r.start(job)
    r._boxes.unboxable = images[7:]
    r._boxes.finished.emit(True)
    assert [(s, len(i)) for s, i in r._stages] == [("describe", 7), ("combine", 7)]
    r.stop()


def test_a_picture_showing_everyone_named_is_never_binned(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=7, finder=_Finder)
    assert _finish_boxes(monkeypatch, folder, images[7:]) == ([True], [], [])
    assert len(ww.layout_jobs(folder)) == 1        # and the next run tries it again


def test_many_stuck_pictures_are_kept(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=5)
    assert _finish_boxes(monkeypatch, folder, images[5:]) == ([True], [], [])


def test_mostly_stuck_sets_still_stop_and_lose_nothing(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=2)
    assert _finish_boxes(monkeypatch, folder, images[2:]) == ([False], [], [])


def test_a_stopped_worker_bins_nothing(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=7)
    assert _finish_boxes(monkeypatch, folder, images[7:], ok=False) == ([False], [], [])


def test_a_picture_that_still_has_good_boxes_is_kept(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=7)
    ends, binned, removed = _finish_boxes(monkeypatch, folder, images[:1])
    assert (ends, binned, removed) == ([True], [], [])


def test_a_refused_bin_does_not_stop_the_run(monkeypatch, tmp_path):
    folder, images = _big_set(tmp_path, boxed=7)
    got = _finish_boxes(monkeypatch, folder, images[7:], bin_error=OSError("no"))
    assert got == ([True], [], []) and Path(images[7]).is_file()


def test_only_a_picture_the_model_answered_about_is_reported(monkeypatch, folder, capsys):
    from core.moss_cast import NO_BOXES
    said = lambda: [l for l in capsys.readouterr().out.splitlines() if l.startswith(NO_BOXES)]
    _run(monkeypatch, folder, [None, None, None, ValueError("bad")])
    assert len(said()) == 1
    _run(monkeypatch, folder, [_Down("x")] * 9)
    assert said() == []


def test_the_worker_collects_reported_pictures():
    from core.moss_cast import NO_BOXES
    from core.moss_layout_process import MossLayoutSetProcess
    p, lines = MossLayoutSetProcess(), []
    p.log_line.connect(lines.append)
    p._on_line(NO_BOXES + "C:/set/a b.png")
    p._on_line("[Boxes] hello")
    assert p.unboxable == ["C:/set/a b.png"] and lines == ["[Boxes] hello"]


def test_a_queued_run_counts_only_the_pictures_left():
    from core.batch import BatchRunner
    b = BatchRunner()
    b._runs, b._idx, b._running = [RunDefinition("n", "d", 8)], 0, True
    b._captioner.pictures_removed.emit(["d/a.png"])
    assert b._runs[0].image_count == 7


def test_the_gallery_drops_removed_pictures_without_reloading_settings(tmp_path):
    from ui.main_window import MainWindow
    w = MainWindow()
    f, images = _big_set(tmp_path, boxed=0, total=3)
    tab = w._dataset_tab
    tab._folder_path = f
    tab._load_images()
    w._train_tab._target_steps_spin.setValue(1234)
    loads = []
    tab.dataset_loaded.connect(lambda *a: loads.append(a))
    tab._runner.pictures_removed.emit(images[:1])
    assert Path(images[0]).name not in tab._cards_by_name and len(tab._cards) == 2
    assert w._train_tab._image_count == 2 and loads == []
    assert w._train_tab._target_steps_spin.value() == 1234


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
    assert chain(model="moss", box_captions=True)[0] == "layout"
    assert "layout" not in chain(model="moss")
    assert "layout" not in chain(model="anima", box_captions=True)
    assert RunDefinition.from_dict({"lora_name": "n", "dataset_folder": "d",
                                    "image_count": 1}).box_captions is False


# ---- the screens ---------------------------------------------------------------

def _wait(dialog):
    dialog._scan.wait()
    _app.processEvents()
    _app.processEvents()


def test_someone_boxed_without_a_face_can_be_named(monkeypatch, tmp_path):
    from ui import whos_who_dialog as wd
    f = _set(tmp_path, "Jack_001_Character.png")
    ww.scan(f, _Finder())
    job = ww.layout_jobs(f)[0]
    back = {"name": "", "label": "Man2", "face": False, "box": [500, 0, 1000, 1000],
            "where": "Right side of the image.", "looks": ""}
    out = Path(job["out"])
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"people": job["mark"], "draft": _draft(), "who": WHO + [back]}))
    assert ww.layout_jobs(f) == []
    monkeypatch.setattr(wd, "FaceFinder", lambda pack: _Finder())
    d = wd.WhosWhoDialog(f, "", True)
    _wait(d)
    d._data["people"].append({"name": "Janet", "description": ""})
    d.refresh()
    tile = next(t for t in d._tiles if t.kind == "unseen")
    assert d._waiting == {tile}
    tile._combo.setCurrentIndex(tile._combo.findData("Janet"))
    tile._combo.activated.emit(0)
    assert not d._waiting
    d.close()
    people = ww.layout_jobs(f)[0]["people"]            # so its boxes are made again
    assert [p["name"] for p in people] == ["Jack", "Janet"]
    assert people[1]["spot"] == [320.0, 0.0, 640.0, 480.0]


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
    assert w._dataset_tab._build_process_chain()[0] == "layout"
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


def test_text_from_a_dataset_is_never_shown_as_markup(tmp_path):
    from PySide6.QtCore import Qt
    from ui.main_window import MainWindow
    from ui.whos_who_dialog import WhosWhoDialog
    w, bad = MainWindow(), '<img src="//host/x.png"><b>hi</b>'
    for log in (w._dataset_tab._tagger_log, w._batch_tab._log):
        log.append(bad)
        assert bad in log.toPlainText()
    d = WhosWhoDialog(str(tmp_path), "", False)
    _wait(d)
    assert d._warning.textFormat() == d._status.textFormat() == Qt.PlainText
    d.close()


def test_the_whos_who_button_opens_the_window_with_the_face_files_found(tmp_path, monkeypatch):
    from core import face_match
    from ui import whos_who_dialog
    from ui.main_window import MainWindow
    pack = tmp_path / "models" / "insightface" / "models" / face_match.PACK
    pack.mkdir(parents=True)
    for name in (face_match.DETECTOR, face_match.RECOGNISER):
        (pack / name).write_bytes(b"x")
    opened = []

    class _Dialog:
        def __init__(self, folder, pack, *_):
            opened.append((folder, pack))
            self.boxes_toggled = types.SimpleNamespace(connect=lambda _slot: None)
            self.check_requested = types.SimpleNamespace(connect=lambda _slot: None)
            self.names_requested = self.check_requested

        def exec(self):
            opened.append("shown")

    monkeypatch.setattr(whos_who_dialog, "WhosWhoDialog", _Dialog)
    w, folder = MainWindow(), _set(tmp_path, "a.png")
    w._setup_tab._moss_dit_edit.setText(str(tmp_path / "models" / "dit" / "moss.safetensors"))
    w._dataset_tab.get_folder_path = lambda: folder
    w._home_tab._whos_who_btn.click()
    assert opened == [(folder, str(pack)), "shown"]


def test_a_big_cast_never_pushes_whos_whos_buttons_off_the_screen(tmp_path, monkeypatch):
    from ui import whos_who_dialog as wd
    f = _set(tmp_path, *[f"Person{i}_001_Character.png" for i in range(40)])
    monkeypatch.setattr(wd.WhosWhoDialog, "_start_scan", lambda _s: None)
    d = wd.WhosWhoDialog(f, "", True)
    d._data["people"] = [{"name": f"Person{i}", "description": ""} for i in range(40)]
    d._show_people()
    assert d.windowState() & wd.Qt.WindowMaximized
    assert d.minimumSizeHint().height() < 640
    d.close()


def test_everyone_matched_to_a_person_is_accepted_at_once(monkeypatch, tmp_path):
    from ui import whos_who_dialog as wd
    f = _set(tmp_path, *[f"Jack_00{i}_Character.png" for i in range(1, 5)], "x.png")
    monkeypatch.setattr(wd, "FaceFinder", lambda pack: _Finder())
    d = wd.WhosWhoDialog(f, "", True)
    _wait(d)
    before = ww.marks(f)
    assert "to check" in d._show.itemText(2) and d._accept.isHidden()
    d._show.setCurrentIndex(2)
    d._lay_out()
    shown = d._shown()
    assert len(shown) == 5 and d._accept.text() == "All 5 are Jack"
    combo = shown[-1]._combo                 # one is wrong: put right before accepting the rest
    combo.setCurrentIndex(combo.findData(ww.NOBODY))
    combo.activated.emit(0)
    assert len(d._shown()) == 4
    d._accept.click()
    assert all(t.how == ww.YOU for t in d._shown()) and d._accept.isHidden()
    assert d._show.currentText() == "Jack"
    after = ww.marks(f)
    assert sum(before[i] != after[i] for i in before) == 1     # agreeing never has boxes redone
    d._undo.click()
    assert all(t.how != ww.YOU for t in d._shown()) and len(d._shown()) == 4
    assert d._undo.isHidden()
    d.close()


def test_pictures_done_together_survive_the_one_the_model_stops_on(monkeypatch, tmp_path, capsys):
    f = _set(tmp_path, *[f"Jack_00{i}_Character.png" for i in range(1, 7)])
    ww.scan(f, _Finder())
    log, bad = [], "Jack_003_Character.png"

    def draft_for(job, _ask, at_once):
        assert at_once == 3
        script._say(f"start {Path(job['image']).name}")
        if Path(job["image"]).name == bad:
            raise _Down("gone")
        script._say(f"end {Path(job['image']).name}")
        return _draft(), WHO
    monkeypatch.setattr(script, "draft_for", draft_for)
    monkeypatch.setattr(_Model, "at_once", 3)
    assert script.run(ww.layout_jobs(f), lambda: _Model(log), _Down) == 5
    assert [Path(j["image"]).name for j in ww.layout_jobs(f)] == [bad]
    assert log.count("open") == log.count("close") <= 3
    said = capsys.readouterr().out.splitlines()
    for n in (1, 2, 4, 5, 6):               # each picture's lines stay together
        at = said.index(f"end Jack_00{n}_Character.png")
        assert said[at - 1] == f"start Jack_00{n}_Character.png" and "[Boxes]" in said[at + 1]
    assert sum("[Boxes] (" in line for line in said) == 6
