"""The Who's who screen (ui/cast_picker.py)."""
from pathlib import Path

from PySide6.QtWidgets import QApplication

from ui import cast_picker as cp

_app = QApplication.instance() or QApplication([])

MANDY = {"abbr": "MM", "name": "Mandy McKay", "description": "Tall."}
FOUND = [{"n": 1, "name": "Woman1", "bbox": [10, 10, 200, 400]},
         {"n": 2, "name": "Man1", "bbox": None}]


def _png(path: Path) -> str:
    from PySide6.QtGui import QImage
    img = QImage(400, 300, QImage.Format_RGB32)
    img.fill(0x806040)
    img.save(str(path))
    return str(path)


def _stub(monkeypatch, files=(["a.jbcast", "b.jbcast"], ""), chars=([MANDY], "")):
    monkeypatch.setattr(cp.forge_api, "list_cast_files", lambda url: files)
    monkeypatch.setattr(cp.forge_api, "read_cast_file", lambda url, name: chars)


def test_picker_starts_unknown(tmp_path, monkeypatch):
    _stub(monkeypatch)
    dlg = cp.CastPickerDialog(_png(tmp_path / "p.png"), FOUND, "http://x", "b.jbcast")
    assert dlg.chosen_file() == "b.jbcast"
    assert dlg.picks() == {}
    row = dlg._rows[0]
    row.setCurrentIndex(row.findText("(MM) Mandy McKay"))
    assert dlg.picks() == {1: MANDY}
    for row in dlg._rows:
        row.setCurrentIndex(row.findText("Unknown man"))
    assert [p["name"] for p in dlg.picks().values()] == ["unknown man", "another unknown man"]


def test_picker_forge_down(tmp_path, monkeypatch):
    _stub(monkeypatch, files=([], "Forge isn't reachable at http://x."))
    dlg = cp.CastPickerDialog(_png(tmp_path / "p.png"), FOUND, "http://x", "")
    assert "isn't reachable" in dlg._message.text()
    assert dlg.picks() == {} and dlg.chosen_file() == ""
