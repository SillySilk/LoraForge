"""The "Who's who" screen: name the characters a MOSS layout found, from a cast file.

Shown while the layout waits, before anything is captioned. Every character starts as
Unknown and stays so unless the user picks someone (maintainer decision 2026-12-20).
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
                               QLabel, QVBoxLayout, QWidget)

from core import forge_api
from core.moss_layout import canvas_size
from core.whos_who import UNKNOWNS, number_unknowns
from utils.styles import INK, PEACH

UNKNOWN = "Unknown"
_VIEW_SIDE = 560      # the picture's longer side on screen, in pixels
_BOX = QColor(PEACH)


def _marked(image_path: str, found: list) -> QPixmap:
    """The picture scaled for the screen, with a numbered box around each found character."""
    src = QPixmap(image_path)
    if src.isNull():
        return src
    view = src.scaled(_VIEW_SIDE, _VIEW_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    cw, ch = canvas_size(src.width(), src.height())
    sx, sy = view.width() / cw, view.height() / ch
    painter = QPainter(view)
    painter.setRenderHint(QPainter.Antialiasing)
    font = QFont()
    font.setBold(True)
    font.setPointSize(12)
    painter.setFont(font)
    for f in found:
        if not f.get("bbox"):
            continue
        x1, y1, x2, y2 = f["bbox"]
        painter.setPen(QPen(_BOX, 3))
        painter.drawRect(int(x1 * sx), int(y1 * sy), int((x2 - x1) * sx), int((y2 - y1) * sy))
        tag = str(f["n"])
        painter.fillRect(int(x1 * sx), int(y1 * sy), 24, 22, _BOX)
        painter.setPen(QColor(INK))
        painter.drawText(int(x1 * sx), int(y1 * sy), 24, 22, Qt.AlignCenter, tag)
    painter.end()
    return view


class CastPickerDialog(QDialog):
    """Continue = go on with picks(); Stop (reject) = stop the layout."""

    def __init__(self, image_path: str, found: list, api_url: str, last_file: str = "",
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Who's who")
        self._found, self._api_url = found, api_url

        picture = QLabel()
        picture.setPixmap(_marked(image_path, found))
        picture.setAlignment(Qt.AlignCenter)

        self._file = QComboBox()
        self._message = QLabel()
        self._message.setWordWrap(True)
        files, problem = forge_api.list_cast_files(api_url)
        self._message.setText(problem or "Pick who each numbered character is, or leave them "
                                         "Unknown to have them described from the picture.")
        self._file.addItems(files)
        self._file.setEnabled(bool(files))
        if last_file in files:
            self._file.setCurrentText(last_file)

        form = QFormLayout()
        form.addRow("Cast file", self._file)
        self._rows = []
        for f in found:
            combo = QComboBox()
            combo.setMinimumWidth(260)
            self._rows.append(combo)
            form.addRow(f"{f['n']}. {f['name']}", combo)

        buttons = QDialogButtonBox()
        go = buttons.addButton("Continue", QDialogButtonBox.AcceptRole)
        go.setObjectName("btn_start")
        stop = buttons.addButton("Stop", QDialogButtonBox.RejectRole)
        stop.setObjectName("btn_stop")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.addWidget(self._message)
        side_layout.addLayout(form)
        side_layout.addStretch()
        side_layout.addWidget(buttons)
        layout = QHBoxLayout(self)
        layout.addWidget(picture)
        layout.addWidget(side, 1)

        self._file.currentTextChanged.connect(self._load_file)
        self._load_file(self._file.currentText())

    def _load_file(self, name: str):
        chars, problem = forge_api.read_cast_file(self._api_url, name) if name else ([], "")
        if problem:
            self._message.setText(problem)
        for combo in self._rows:
            combo.clear()
            combo.addItem(UNKNOWN, None)
            for kind in UNKNOWNS:
                combo.addItem(kind.capitalize(), {"unknown": kind})
            for c in chars:
                combo.addItem(f"({c['abbr']}) {c['name']}", c)

    def chosen_file(self) -> str:
        return self._file.currentText() if self._file.isEnabled() else ""

    def picks(self) -> dict:
        """{n: {"abbr", "name", "description"}} for the characters picked; Unknown left out.
        An unknown man or woman goes by just that, and is described from the picture."""
        chosen = {f["n"]: combo.currentData() for f, combo in zip(self._found, self._rows)
                  if combo.currentData()}
        unknown = [n for n, p in chosen.items() if p.get("unknown")]
        for n, name in zip(unknown, number_unknowns([chosen[n]["unknown"] for n in unknown])):
            chosen[n] = {"abbr": "", "name": name, "description": "", "unknown": True}
        return chosen
