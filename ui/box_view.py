"""See a picture's MOSS boxes drawn on it, and check them.

`BoxPicture` shows any picture with its boxes. `BoxCheckDialog` walks through a photo set,
opened from Who's who: each boxed person is shown with the name they were given, a wrong
name can be put right, and a picture whose boxes are no good can be sent round again.
"""
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from core import named_captions, whos_who as ww
from utils.styles import INK, OFF, PEACH, ROSE, TEAL

PEOPLE_COLOURS = (PEACH, "#7fd1ff", "#b6e36a", "#e59bff", "#ffe066", "#ff8fa3")
_PLAIN = {"object": OFF, "text": TEAL, "character": PEACH}
ASK, SOMEONE_ELSE = "Who is this?", "Someone else"


def name_choices(names: list) -> list:
    """[(shown, stored)] for a drop-down that says who somebody is."""
    return ([(ASK, None)] + [(n, n) for n in names]
            + [(n.capitalize(), n) for n in ww.UNKNOWNS] + [(SOMEONE_ELSE, ww.NOBODY)])


def draft_marks(draft: dict, only=None) -> list:
    """[(box 0 to 1, words, colour)] for a layout's boxes, or just those of the kinds in
    `only`."""
    out = []
    w, h = draft["width"], draft["height"]
    for item in draft["items"]:
        if only and item["label"] not in only:
            continue
        x1, y1, x2, y2 = item["bbox"]
        said = item["text"] if item.get("text") else item["caption"]
        words = said if len(said) <= 28 else said[:27].rstrip() + "…"
        out.append(((x1 / w, y1 / h, x2 / w, y2 / h), words, _PLAIN[item["label"]]))
    return out


def draw_marks(pixmap: QPixmap, marks: list) -> QPixmap:
    """A copy of the picture with its boxes and their words on it."""
    out = QPixmap(pixmap)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing)
    font = QFont(painter.font())
    font.setBold(True)
    font.setPixelSize(14)
    painter.setFont(font)
    size = QFontMetrics(font)
    for (x1, y1, x2, y2), words, colour in marks:
        box = QRectF(x1 * out.width(), y1 * out.height(), (x2 - x1) * out.width(),
                     (y2 - y1) * out.height()).adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setPen(QPen(QColor(colour), 3))
        painter.drawRect(box)
        if words:
            wide = min(size.horizontalAdvance(words) + 12, out.width())
            tag = QRectF(min(box.left(), out.width() - wide), box.top(), wide, 22)
            painter.fillRect(tag, QColor(colour))
            painter.setPen(QColor(INK))
            painter.drawText(tag, Qt.AlignCenter, words)
    painter.end()
    return out


class BoxPicture(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 320)
        self._pixmap, self._marks = QPixmap(), []

    def show_picture(self, path: str, marks: list):
        self._pixmap, self._marks = QPixmap(path), marks
        self._draw()

    def set_marks(self, marks: list):
        self._marks = marks
        self._draw()

    def _draw(self):
        if self._pixmap.isNull():
            self.setText("This picture can't be shown.")
            return
        self.setPixmap(draw_marks(self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation), self._marks))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._draw()


class BoxCheckDialog(QDialog):
    def __init__(self, folder: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check the boxes")
        self.resize(1180, 780)
        self._folder, self._data = folder, ww.load(folder)
        self._all = [(p, ww.picture_id(p)) for p in ww.pictures(folder)]
        self._all = [(p, pid) for p, pid in self._all
                     if pid in self._data["pictures"] and ww.who_or_draft(folder, pid)]
        self._shown, self._at = [], 0

        self._title = QLabel()
        self._title.setTextFormat(Qt.PlainText)
        self._title.setWordWrap(True)
        self._only = QCheckBox("Only ones I haven't checked")
        self._only.setChecked(True)
        self._only.toggled.connect(lambda _on: self._list_again())
        self._things = QCheckBox("Show objects and text too")
        self._things.toggled.connect(lambda _on: self._mark())
        top = QHBoxLayout()
        top.addWidget(self._title, 1)
        top.addWidget(self._things)
        top.addWidget(self._only)

        self._picture = BoxPicture()
        host = QWidget()
        self._side = QVBoxLayout(host)
        self._side.setAlignment(Qt.AlignTop)
        self._side.setSpacing(8)
        side = QScrollArea()
        side.setWidgetResizable(True)
        side.setFrameShape(QScrollArea.NoFrame)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side.setFixedWidth(370)
        side.setWidget(host)
        middle = QHBoxLayout()
        middle.addWidget(self._picture, 1)
        middle.addWidget(side)

        self._note = QLabel()
        self._note.setWordWrap(True)
        self._back = QPushButton("Back")
        self._back.clicked.connect(lambda: self._go(self._at - 1))
        self._next = QPushButton("Next")
        self._next.clicked.connect(lambda: self._go(self._at + 1))
        self._again = QPushButton("Make these boxes again")
        self._again.clicked.connect(self._redo)
        self._right = QPushButton("Looks right")
        self._right.setObjectName("btn_start")
        self._right.clicked.connect(self._confirm)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        foot = QHBoxLayout()
        for b in (self._back, self._next, self._again):
            foot.addWidget(b)
        foot.addWidget(self._note, 1)
        foot.addWidget(close)
        foot.addWidget(self._right)
        for b in (self._back, self._next, self._again, self._right, close):
            b.setAutoDefault(False)

        col = QVBoxLayout(self)
        col.setContentsMargins(22, 18, 22, 18)
        col.setSpacing(12)
        col.addLayout(top)
        col.addLayout(middle, 1)
        col.addLayout(foot)
        self._list_again()

    # ---- which picture ----
    def _list_again(self):
        self._shown = [x for x in self._all if not self._only.isChecked()
                       or not ww.is_checked(self._folder, x[1])]
        self._go(0)

    def _go(self, at: int):
        self._at = max(0, min(at, len(self._shown) - 1))
        self._show()

    def _show(self):
        while self._side.count():
            w = self._side.takeAt(0).widget()
            w.setParent(None)
            w.deleteLater()
        some = bool(self._shown)
        for b in (self._again, self._right):
            b.setEnabled(some)
        self._back.setEnabled(self._at > 0)
        self._next.setEnabled(self._at < len(self._shown) - 1)
        self._picture.setVisible(some)
        self._note.setText("")
        if not some:
            self._title.setText("Every picture with boxes has been checked." if self._all
                                else "No boxes have been made for this set yet.")
            return
        path, self._pid = self._shown[self._at]
        layout = ww.read_layout(self._folder, self._pid)
        self._draft = layout["draft"] if layout else None
        self._who = [p for p in ww.who_found(self._folder, self._pid) if p["box"]]
        self._title.setText(f"{self._at + 1} of {len(self._shown)}: {Path(path).name}")
        self._picture.show_picture(path, [])
        names = ww.person_names(self._data)
        self._combos = []
        for i, p in enumerate(self._who):
            self._side.addWidget(self._person(i, p, names))
        if not self._who:
            self._side.addWidget(self._words("No people were boxed in this picture."))
        if self._draft is None:
            self._side.addWidget(self._words(
                "Nobody could tell who is who here, so this picture has no box caption yet. "
                "Say who they are and the next run makes one.", ROSE))
        try:
            text = Path(path).with_suffix(".nl").read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text:
            self._side.addWidget(self._words("Description\n" + text))
        self._mark()
        self._waiting()

    def _words(self, text: str, colour: str = "") -> QLabel:
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        if colour:
            label.setStyleSheet(f"color: {colour};")
        return label

    def _person(self, i: int, p: dict, names: list) -> QWidget:
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 6)
        col.setSpacing(3)
        row = QHBoxLayout()
        swatch = QLabel(str(i + 1))
        swatch.setAlignment(Qt.AlignCenter)
        swatch.setFixedSize(30, 30)
        swatch.setStyleSheet(f"background: {self._colour(i)}; color: {INK}; font-weight: 700;")
        combo = QComboBox()
        for shown, stored in name_choices(names):
            combo.addItem(shown, stored)
        combo.activated.connect(lambda _n, i=i: self._name(i))
        self._combos.append(combo)
        row.addWidget(swatch)
        row.addWidget(combo, 1)
        col.addLayout(row)
        how = ("Matched by looks, no face to go by. Check this one." if p.get("looks_match") else
               "" if p["name"] else "Not named.")
        if how:
            col.addWidget(self._words(how, PEACH if p.get("looks_match") else ""))
        if p["looks"]:
            col.addWidget(self._words(p["looks"]))
        return box

    # ---- the boxes ----
    @staticmethod
    def _colour(i: int) -> str:
        return PEOPLE_COLOURS[i % len(PEOPLE_COLOURS)]

    def _mark(self):
        """Draw the boxes, and show each person's name as it is now."""
        if not self._shown:
            return
        answers, marks = ww.box_answers(self._data, self._pid, self._who), []
        if self._things.isChecked() and self._draft:
            marks = draft_marks(self._draft, ("object", "text"))
        for i, (p, name) in enumerate(zip(self._who, answers)):
            combo = self._combos[i]
            combo.setCurrentIndex(max(0, combo.findData(name)) if name is not None else 0)
            said = "?" if name is None else name or "someone else"
            marks.append((tuple(v / 1000 for v in p["box"]), f"{i + 1}  {said}", self._colour(i)))
        self._picture.set_marks(marks)

    def _waiting(self):
        if any(j["image"] == self._shown[self._at][0] for j in ww.layout_jobs(self._folder)):
            self._note.setText("The next captioning run makes this picture's boxes and "
                               "description again.")

    def _name(self, i: int):
        ww.name_box(self._data, self._pid, self._who[i]["box"], self._combos[i].currentData())
        ww.save(self._folder, self._data)
        self._mark()
        self._waiting()

    def _confirm(self):
        """Only noted with the boxes: writing the names down as answers would count as a
        change and have the approved boxes made again."""
        ww.set_checked(self._folder, self._pid, True)
        if self._only.isChecked():
            self._shown.pop(self._at)
            self._go(self._at)
        elif self._at < len(self._shown) - 1:
            self._go(self._at + 1)
        else:
            self._note.setText("Checked. That was the last one.")

    def _redo(self):
        ww.redo_boxes(self._folder, self._pid)
        named_captions.forget(self._folder, self._pid)
        self._waiting()
