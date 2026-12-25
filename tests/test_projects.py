"""Saving and loading projects, and the pickers opening where the user last was."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from core import recent_folders as rf
from core.settings import AppSettings

_app = QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _fresh(tmp_path, monkeypatch):
    for key in (rf.DATASET, rf.PROJECT):
        AppSettings().set(key, "")
    monkeypatch.setattr(rf, "app_root", lambda: tmp_path / "app")
    yield
    for key in (rf.DATASET, rf.PROJECT):
        AppSettings().set(key, "")


def _pictures(tmp_path, name="pics"):
    folder = tmp_path / name
    folder.mkdir()
    Image.new("RGB", (8, 8)).save(folder / "a.png")
    return str(folder)


def _window():
    from ui.main_window import MainWindow
    return MainWindow()


def _dialog(monkeypatch, kind, answer):
    """Answer a file picker, and record where it opened."""
    opened = []

    def pick(_parent, _title, start="", *_):
        opened.append(start)
        return answer if kind == "getExistingDirectory" else (answer, "")
    monkeypatch.setattr(QFileDialog, kind, pick)
    return opened


def _click(monkeypatch, label):
    asked = []

    def run(box):
        asked.append(box.text())
        button = next((b for b in box.buttons() if b.text() == label), None)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _s: button)
        return 0
    monkeypatch.setattr(QMessageBox, "exec", run)
    return asked


def test_both_folder_pickers_open_at_the_last_folder_after_a_restart(tmp_path, monkeypatch):
    folder = _pictures(tmp_path)
    _window()._dataset_tab.load_folder_path(folder)
    opened = _dialog(monkeypatch, "getExistingDirectory", "")
    w = _window()
    w._home_tab._browse_folder()
    w._dataset_tab._load_folder()
    assert [Path(p) for p in opened] == [Path(folder)] * 2


def test_a_last_folder_that_is_gone_opens_the_nearest_one_left(tmp_path):
    rf.remember(rf.DATASET, str(tmp_path / "gone" / "deeper"))
    assert Path(rf.last(rf.DATASET)) == tmp_path


def test_projects_start_in_a_projects_folder_then_the_last_one_used(tmp_path, monkeypatch):
    home, folder, other = _window()._home_tab, _pictures(tmp_path), tmp_path / "other"
    other.mkdir()
    home._folder_edit.setText(folder)
    home._name_edit.setText("Ann: one")
    opened = _dialog(monkeypatch, "getSaveFileName", str(other / "Ann.forge.json"))
    home._save_project()
    projects = tmp_path / "app" / "projects"
    assert projects.is_dir() and Path(opened[0]) == projects / "Ann_ one.forge.json"
    assert json.loads((other / "Ann.forge.json").read_text(encoding="utf-8"))["folder"] == folder
    opened = _dialog(monkeypatch, "getOpenFileName", "")
    _window()._home_tab._load_project()
    assert Path(opened[0]) == other


def test_a_project_loads_and_a_file_that_is_not_one_says_so(tmp_path, monkeypatch):
    w, folder = _window(), _pictures(tmp_path)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, *_: warned.append(title))
    file = tmp_path / "x.json"
    for text, title in (('{"dataset_folder": "x"}', "Not a project"), ("{bad", "Not a project"),
                        (json.dumps({"folder": str(tmp_path / "gone")}), "Pictures not found")):
        file.write_text(text, encoding="utf-8")
        _dialog(monkeypatch, "getOpenFileName", str(file))
        w._home_tab._load_project()
        assert warned.pop() == title and not w._dataset_tab.get_folder_path()
    file.write_text(json.dumps({"folder": folder, "loraName": "Ann"}), encoding="utf-8")
    w._home_tab._load_project()
    assert w._dataset_tab.get_folder_path() == folder and not warned
    assert w._home_tab._name_edit.text() == "Ann"


def test_captioning_offers_to_save_once_and_not_before_training(tmp_path, monkeypatch):
    from core import quick_run
    w = _window()
    home = w._home_tab
    asked = _click(monkeypatch, "Save project")
    w._qr_caption_done(True)
    assert not asked                                 # no pictures loaded
    home._folder_edit.setText(_pictures(tmp_path))
    w._qr_caption_done(False)
    assert not asked                                 # captioning failed
    path = tmp_path / "p.forge.json"
    _dialog(monkeypatch, "getSaveFileName", str(path))
    w._qr_caption_done(True)
    assert len(asked) == 1 and path.is_file()
    w._dataset_tab.captions_built.emit()
    assert len(asked) == 1                           # saved already, nothing changed
    home._name_edit.setText("New name")
    w._dataset_tab.captions_built.emit()
    assert len(asked) == 2
    home._name_edit.setText("Another")
    monkeypatch.setattr(w._train_tab, "start_from_cockpit", lambda: None)
    w._qr_phases = [quick_run.CAPTION, quick_run.TRAIN]
    w._qr_caption_done(True)
    assert len(asked) == 2                           # training follows, so don't stop to ask


def test_not_now_saves_nothing(tmp_path, monkeypatch):
    home = _window()._home_tab
    home._folder_edit.setText(_pictures(tmp_path))
    _click(monkeypatch, "Not now")
    opened = _dialog(monkeypatch, "getSaveFileName", "")
    home.offer_to_save_project()
    assert not opened
