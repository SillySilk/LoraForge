"""Single-image Caption tab: staging, result reading, and the run job it builds."""
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ui import caption_tab as ct

_app = QApplication.instance() or QApplication([])


import pytest


@pytest.fixture(autouse=True)
def _default_style():
    """The tab reads and writes the real QSettings style; start every test from the default
    and put the real value back afterwards."""
    from PySide6.QtCore import QSettings
    from core.settings import SETTINGS_APP, SETTINGS_ORG
    store = QSettings(SETTINGS_ORG, SETTINGS_APP)
    saved = store.value(ct._KEY_STYLE, "prose+tags")
    store.setValue(ct._KEY_STYLE, "prose+tags")
    yield
    store.setValue(ct._KEY_STYLE, saved)   # leave the maintainer's own choice as it was


def _png(path: Path) -> Path:
    from PySide6.QtGui import QImage
    img = QImage(8, 8, QImage.Format_RGB32)
    img.fill(0)
    img.save(str(path))
    return path


def test_stage_copies_into_private_folder(tmp_path):
    src = _png(tmp_path / "a.png")
    folder = ct.stage_image(str(src))
    try:
        assert (Path(folder) / "a.png").is_file()
        assert Path(folder) != tmp_path
        assert ct.read_result(folder, str(src)) == ""
        (Path(folder) / "a.txt").write_text("  a cat  \n", encoding="utf-8")
        assert ct.read_result(folder, str(src)) == "a cat"
    finally:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)


def test_is_image():
    assert ct.is_image("x.PNG") and ct.is_image("x.webp")
    assert not ct.is_image("x.txt")


def test_load_shows_existing_caption_and_save_writes_it(tmp_path):
    src = _png(tmp_path / "b.png")
    (tmp_path / "b.txt").write_text("old caption", encoding="utf-8")
    tab = ct.CaptionTab()
    tab.load_image(str(src))
    assert tab._result.toPlainText() == "old caption"
    assert tab._run_btn.isEnabled()
    tab._result.setPlainText("new caption")
    tab._save()
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "new caption\n"


def test_start_refused_when_gpu_busy(tmp_path):
    tab = ct.CaptionTab()
    tab.set_sdscripts_path(str(tmp_path))
    tab.set_gpu_busy_check(lambda: "training is in progress")
    tab.load_image(str(_png(tmp_path / "c.png")))
    tab._start()
    assert not tab.is_busy()
    assert "training is in progress" in tab._status.text()


def test_start_builds_single_image_job(tmp_path, monkeypatch):
    seen = {}
    tab = ct.CaptionTab()
    monkeypatch.setattr(tab._runner, "start", lambda job: seen.setdefault("job", job) and True)
    tab.set_sdscripts_path(str(tmp_path))
    tab.load_image(str(_png(tmp_path / "d.png")))
    tab._style.setCurrentIndex(tab._style.findData("tags"))
    tab._name.setText("mira")
    tab._start()
    job = seen["job"]
    try:
        assert job.chain == ["tag", "combine"]
        assert job.trigger == "mira"
        assert list(p.name for p in Path(job.dataset_folder).iterdir()) == ["d.png"]
        assert not (tmp_path / "d.txt").exists(), "the image's own folder is untouched"
    finally:
        tab._cleanup()


def _mime_image():
    from PySide6.QtCore import QMimeData
    from PySide6.QtGui import QImage
    img = QImage(8, 8, QImage.Format_RGB32)
    img.fill(0xff0000)
    m = QMimeData()
    m.setImageData(img)
    return m


def test_paste_image_data_loads_it(tmp_path):
    tab = ct.CaptionTab()
    tab.paste_from_clipboard(_mime_image())
    try:
        assert tab._image and Path(tab._image).is_file() and tab._pasted
        assert tab._run_btn.isEnabled()
    finally:
        tab._drop_paste_dir()


def test_paste_copied_file_loads_that_file(tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    src = _png(tmp_path / "e.png")
    m = QMimeData()
    m.setUrls([QUrl.fromLocalFile(str(src))])
    tab = ct.CaptionTab()
    tab.paste_from_clipboard(m)
    assert Path(tab._image) == src and not tab._pasted


def test_paste_without_an_image_says_so():
    from PySide6.QtCore import QMimeData
    m = QMimeData()
    m.setText("just words")
    tab = ct.CaptionTab()
    tab.paste_from_clipboard(m)
    assert tab._image == "" and "no image" in tab._status.text().lower()


def test_ctrl_v_on_the_canvas_pastes(monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent, QKeySequence
    from PySide6.QtCore import QEvent
    tab = ct.CaptionTab()
    hit = []
    monkeypatch.setattr(tab, "paste_from_clipboard", lambda mime=None: hit.append(1))
    tab._drop.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_V, Qt.ControlModifier))
    assert hit == [1]


def test_save_pasted_image_writes_image_and_caption(tmp_path, monkeypatch):
    tab = ct.CaptionTab()
    tab.paste_from_clipboard(_mime_image())
    dest = tmp_path / "pasted_cat.png"
    monkeypatch.setattr(ct.QFileDialog, "getSaveFileName", lambda *a, **k: (str(dest), ""))
    tab._result.setPlainText("a red square")
    tab._save()
    assert dest.is_file()
    assert (tmp_path / "pasted_cat.txt").read_text(encoding="utf-8") == "a red square\n"
    assert Path(tab._image) == dest and not tab._pasted


# ---- MOSS Layout (JSON) style -------------------------------------------------

import json as _json

_DRAFT = {"width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
          "summary": {"caption": "A red square on black."},
          "items": [{"label": "object", "caption": "A red square.", "bbox": [100, 100, 400, 400]}]}


def _layout_tab():
    tab = ct.CaptionTab()
    tab._style.setCurrentIndex(tab._style.findData("moss-layout"))
    return tab


def _reset_style(tab):
    tab._style.setCurrentIndex(tab._style.findData("prose+tags"))  # QSettings is the real one


def test_layout_style_listed():
    tab = ct.CaptionTab()
    assert tab._style.findData("moss-layout") >= 0


def test_layout_save_writes_sidecar(tmp_path):
    src = _png(tmp_path / "f.png")
    tab = _layout_tab()
    try:
        tab.load_image(str(src))
        assert tab._save_btn.text() == "Save .layout.json next to image"
        tab._result.setPlainText(_json.dumps(_DRAFT))
        tab._save()
        saved = tmp_path / "f.layout.json"
        assert _json.loads(saved.read_text(encoding="utf-8")) == _DRAFT
        assert not (tmp_path / "f.txt").exists()
    finally:
        _reset_style(tab)


def test_layout_save_refuses_invalid_json(tmp_path):
    src = _png(tmp_path / "g.png")
    tab = _layout_tab()
    try:
        tab.load_image(str(src))
        tab._result.setPlainText("{not json")
        tab._save()
        assert not (tmp_path / "g.layout.json").exists()
        assert "Can't save" in tab._status.text()
    finally:
        _reset_style(tab)


def test_layout_refuses_joycaption(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "read_describe_defaults",
                        lambda: ("fancyfeast/llama-joycaption-beta-one-hf-llava", "", "Joy"))
    tab = _layout_tab()
    try:
        tab.set_sdscripts_path(str(tmp_path))
        tab.load_image(str(_png(tmp_path / "h.png")))
        tab._start()
        assert not tab.is_busy()
        assert "JoyCaption" in tab._status.text()
    finally:
        _reset_style(tab)


def test_send_button_only_for_layout_style(tmp_path):
    tab = ct.CaptionTab()
    tab.load_image(str(_png(tmp_path / "k.png")))
    assert tab._send_btn.isHidden()
    tab._style.setCurrentIndex(tab._style.findData("moss-layout"))
    try:
        assert not tab._send_btn.isHidden()
        assert not tab._send_btn.isEnabled()          # nothing to send yet
        tab._result.setPlainText(_json.dumps(_DRAFT))
        assert tab._send_btn.isEnabled()
    finally:
        _reset_style(tab)


def test_send_uses_forge_api(tmp_path, monkeypatch):
    sent = {}
    monkeypatch.setattr(ct.forge_api, "send_layout",
                        lambda url, draft, name, image="", **keep: sent.update(
                            url=url, draft=draft, name=name, image=image, keep=keep) or "")
    tab = _layout_tab()
    try:
        tab.load_image(str(_png(tmp_path / "m.png")))
        tab._result.setPlainText(_json.dumps(_DRAFT))
        tab._send()
        assert sent["name"] == "m" and sent["draft"] == _DRAFT
        assert sent["image"].startswith("data:image/jpeg;base64,")
        assert tab._status.text() == "Sent to MOSS Layout in Forge."
        assert sent["keep"] == {"keep_lora": False, "keep_characters": False}
        tab._keep_lora.setChecked(True)
        tab._send()
        assert sent["keep"] == {"keep_lora": True, "keep_characters": False}
        tab._keep_characters.setChecked(True)
        tab._send()
        assert sent["keep"] == {"keep_lora": True, "keep_characters": True}
    finally:
        tab._keep_lora.setChecked(False)
        tab._keep_characters.setChecked(False)
        _reset_style(tab)


def test_keep_switches_show_with_send_and_are_remembered():
    tab = ct.CaptionTab()
    assert tab._keep_lora.isHidden() and tab._keep_characters.isHidden()
    tab._style.setCurrentIndex(tab._style.findData("moss-layout"))
    try:
        assert not tab._keep_lora.isHidden() and not tab._keep_characters.isHidden()
        tab._keep_characters.setChecked(True)
        again = ct.CaptionTab()
        assert again._keep_characters.isChecked() and not again._keep_lora.isChecked()
    finally:
        tab._keep_characters.setChecked(False)
        _reset_style(tab)


def test_style_switch_reloads_that_styles_file(tmp_path):
    src = _png(tmp_path / "n.png")
    (tmp_path / "n.txt").write_text("training caption", encoding="utf-8")
    tab = _layout_tab()
    try:
        tab.load_image(str(src))
        tab._result.setPlainText(_json.dumps(_DRAFT))
        tab._style.setCurrentIndex(tab._style.findData("prose"))
        assert tab._result.toPlainText() == "training caption"
        tab._save()
        assert (tmp_path / "n.txt").read_text(encoding="utf-8") == "training caption\n"
    finally:
        _reset_style(tab)


def test_style_locked_while_busy(tmp_path, monkeypatch):
    tab = ct.CaptionTab()
    tab.load_image(str(_png(tmp_path / "p.png")))
    monkeypatch.setattr(tab._layout, "is_running", lambda: True)
    tab._refresh_buttons()
    assert not tab._style.isEnabled()
    assert not tab._omit_row.isEnabled()


def test_leave_out_boxes_replace_name_in_layout_mode(tmp_path, monkeypatch):
    tab = ct.CaptionTab()
    assert set(tab._omit_boxes) == {"style", "color", "lighting", "background", "text", "characters"}
    assert tab._omit_boxes["characters"].text() == "Physical features"
    assert all(not b.isChecked() for b in tab._omit_boxes.values())
    assert tab._omit_row.isHidden() and not tab._name.isHidden()
    tab._style.setCurrentIndex(tab._style.findData("moss-layout"))
    try:
        assert not tab._omit_row.isHidden() and tab._name.isHidden()
        seen = {}
        monkeypatch.setattr(ct, "read_describe_defaults", lambda: ("Qwen/Qwen3.5-4B", "", "Q"))
        monkeypatch.setattr(tab._layout, "start", lambda *a, **k: seen.update(k))
        tab.set_sdscripts_path(str(tmp_path))
        tab.load_image(str(_png(tmp_path / "q.png")))
        tab._omit_boxes["style"].setChecked(True)
        tab._omit_boxes["text"].setChecked(True)
        tab._start()
        assert seen["omit"] == {"style", "text"} and "name" not in seen
    finally:
        tab._cleanup()
        _reset_style(tab)


def test_browse_start_uses_saved_folder_or_nearest_parent(tmp_path):
    from ui.caption_tab import browse_start
    assert browse_start(str(tmp_path)) == str(tmp_path)
    assert browse_start(str(tmp_path / "gone" / "deeper")) == str(tmp_path)
    assert browse_start("") == ""


def test_recheck_text_hands_over_the_edited_layout_and_reports(tmp_path, monkeypatch):
    tab = _layout_tab()
    try:
        assert tab._recheck_btn.isHidden() is False and not tab._recheck_btn.isEnabled()
        seen = {}
        monkeypatch.setattr(ct, "read_describe_defaults", lambda: ("Qwen/Qwen3.5-4B", "", "Q"))
        monkeypatch.setattr(tab._layout, "start", lambda *a, **k: seen.update(k, out=a[2]))
        tab.set_sdscripts_path(str(tmp_path))
        tab.load_image(str(_png(tmp_path / "r.png")))
        tab._result.setPlainText("{broken")
        tab._recheck_text()
        assert "Can't recheck" in tab._status.text() and not seen
        tab._result.setPlainText(_json.dumps(_DRAFT))
        tab._recheck_text()
        assert _json.loads(ct.Path(seen["recheck"]).read_text(encoding="utf-8")) == _DRAFT
        fixed = {**_DRAFT, "items": _DRAFT["items"] + [
            {"label": "text", "caption": "White.", "text": '"HI"', "bbox": [0, 0, 100, 50]}]}
        ct.Path(seen["out"]).write_text(_json.dumps(fixed), encoding="utf-8")
        tab._on_layout_finished(True)
        assert _json.loads(tab._result.toPlainText()) == fixed
        assert tab._status.text().startswith("Text rechecked: 1 text box(es), was 0.")
        tab._recheck_text()
        tab._on_layout_finished(False)
        assert _json.loads(tab._result.toPlainText()) == fixed and "unchanged" in tab._status.text()
    finally:
        tab._cleanup()
        _reset_style(tab)


def test_canvas_choice_passed_and_remembered(tmp_path, monkeypatch):
    tab = ct.CaptionTab()
    assert tab._canvas.currentData() == "auto"
    tab._style.setCurrentIndex(tab._style.findData("moss-layout"))
    try:
        seen = {}
        monkeypatch.setattr(ct, "read_describe_defaults", lambda: ("Qwen/Qwen3.5-4B", "", "Q"))
        monkeypatch.setattr(tab._layout, "start", lambda *a, **k: seen.update(k))
        tab.set_sdscripts_path(str(tmp_path))
        tab.load_image(str(_png(tmp_path / "q.png")))
        tab._canvas.setCurrentIndex(tab._canvas.findData("collage"))
        tab._start()
        assert seen["canvas"] == "collage"
        assert ct.CaptionTab()._canvas.currentData() == "collage"
    finally:
        tab._canvas.setCurrentIndex(0)
        tab._cleanup()
        _reset_style(tab)


def test_who_is_who_off_names_nobody_and_opens_nothing(tmp_path, monkeypatch):
    tab = ct.CaptionTab()
    assert not tab._who.isChecked()
    monkeypatch.setattr(ct, "CastPickerDialog", lambda *a, **k: pytest.fail("no picker when off"))
    answers = []
    monkeypatch.setattr(tab._layout, "answer", answers.append)
    tab._layout.pick_needed.emit(str(tmp_path / "o.json.cast.json"))
    assert answers == [{}]
    assert tab._status.text() == ""


def test_who_is_who_switch_is_remembered():
    tab = ct.CaptionTab()
    try:
        tab._who.setChecked(True)
        assert ct.CaptionTab()._who.isChecked()
    finally:
        tab._who.setChecked(False)
    assert not ct.CaptionTab()._who.isChecked()


def test_who_is_who_opens_picker_and_answers(tmp_path, monkeypatch):
    import json
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QDialog
    from core.settings import SETTINGS_APP, SETTINGS_ORG
    found = tmp_path / "o.json.cast.json"
    found.write_text(json.dumps([{"n": 1, "name": "Woman1", "bbox": [0, 0, 10, 10]}]), encoding="utf-8")
    mandy = {"abbr": "MM", "name": "Mandy", "description": "Tall."}
    opened = {}

    class _Dialog:
        def __init__(self, image, f, url, last_file, parent=None):
            opened.update(found=f, last_file=last_file)

        def exec(self):
            return QDialog.Accepted

        def picks(self):
            return {1: mandy}

        def chosen_file(self):
            return "b.jbcast"

    tab = ct.CaptionTab()
    tab.load_image(str(_png(tmp_path / "q.png")))
    answers = []
    monkeypatch.setattr(ct, "CastPickerDialog", _Dialog)
    monkeypatch.setattr(tab._layout, "answer", answers.append)
    try:
        tab._who.setChecked(True)
        tab._layout.pick_needed.emit(str(found))
        assert opened["found"][0]["name"] == "Woman1"
        assert answers == [{1: mandy}]
        assert QSettings(SETTINGS_ORG, SETTINGS_APP).value("caption_tab/cast_file") == "b.jbcast"
        _Dialog.exec = lambda self: QDialog.Rejected
        tab._layout.pick_needed.emit(str(found))
        assert answers[-1] is None
    finally:
        tab._who.setChecked(False)
        tab._cleanup()
