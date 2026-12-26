"""A picture's MOSS boxes, drawn on it and in words.

`BoxPicture` shows any picture with its boxes. `BoxPane` sits beside it in the picture window
(ui/image_editor.py): what each box says, who each person is, and the round trip to the MOSS
Layout editor in Forge.
"""
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from core import forge_api, layout_edits, named_captions, whos_who as ww
from core.moss_layout import reference_data_url
from core.settings import AppSettings
from utils.styles import INK, OFF, PEACH, TEAL

PEOPLE_COLOURS = (PEACH, "#7fd1ff", "#b6e36a", "#e59bff", "#ffe066", "#ff8fa3")
_PLAIN = {"object": OFF, "text": TEAL, "character": PEACH}
ASK, SOMEONE_ELSE = "Who is this?", "Someone else"


def name_choices(names: list) -> list:
    """[(shown, stored)] for a drop-down that says who somebody is."""
    return ([(ASK, None)] + [(n, n) for n in names]
            + [(n.capitalize(), n) for n in ww.UNKNOWNS] + [(SOMEONE_ELSE, ww.NOBODY)])


def draft_marks(draft: dict) -> list:
    """[(box 0 to 1, words, colour)] for a layout's boxes."""
    out = []
    w, h = draft["width"], draft["height"]
    for item in draft["items"]:
        x1, y1, x2, y2 = item["bbox"]
        said = item["text"] if item.get("text") else item["caption"]
        words = said if len(said) <= 28 else said[:27].rstrip() + "…"
        out.append(((x1 / w, y1 / h, x2 / w, y2 / h), words, _PLAIN[item["label"]]))
    return out


def draw_marks(pixmap: QPixmap, marks: list, chosen: int = -1) -> QPixmap:
    """A copy of the picture with its boxes and their words on it; `chosen` stands out."""
    out = QPixmap(pixmap)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing)
    font = QFont(painter.font())
    font.setBold(True)
    font.setPixelSize(14)
    painter.setFont(font)
    size = QFontMetrics(font)
    tags = []
    for n, ((x1, y1, x2, y2), words, colour) in enumerate(marks):
        box = QRectF(x1 * out.width(), y1 * out.height(), (x2 - x1) * out.width(),
                     (y2 - y1) * out.height()).adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setPen(QPen(QColor(colour), 6 if n == chosen else 3))
        painter.drawRect(box)
        if words:
            wide = min(size.horizontalAdvance(words) + 12, out.width())
            tag = QRectF(min(box.left(), out.width() - wide), box.top(), wide, 22)
            while any(tag.intersects(t) for t, _w, _c in tags) and tag.bottom() < out.height():
                tag.translate(0, 23)         # two boxes from one corner: one name below the other
            tags.append((tag, words, colour))
    for tag, words, colour in tags:          # over every line, so no box crosses a name
        painter.fillRect(tag, QColor(colour))
        painter.setPen(QColor(INK))
        painter.drawText(tag, Qt.AlignCenter, words)
    painter.end()
    return out


class BoxPicture(QLabel):
    """A picture with its boxes. A click picks the smallest box under the pointer."""
    picked = Signal(int)      # the box's place in the list of marks, -1 for none

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 320)
        self._pixmap, self._marks, self._chosen = QPixmap(), [], -1

    def show_picture(self, path: str, marks: list):
        self._pixmap = QPixmap(path)
        self.set_marks(marks)

    def set_marks(self, marks: list, chosen: int = -1):
        self._marks, self._chosen = marks, chosen
        self._draw()

    def _draw(self):
        if self._pixmap.isNull():
            self.setText("This picture can't be shown.")
            return
        self.setPixmap(draw_marks(self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation), self._marks, self._chosen))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._draw()

    def mark_at(self, x: float, y: float) -> int:
        """The smallest box holding a point of this widget, -1 when none does."""
        shown = self.pixmap()
        if shown.isNull():
            return -1
        x = (x - (self.width() - shown.width()) / 2) / shown.width()
        y = (y - (self.height() - shown.height()) / 2) / shown.height()
        inside = [((b[2] - b[0]) * (b[3] - b[1]), n) for n, (b, _w, _c) in enumerate(self._marks)
                  if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(inside)[1] if inside else -1

    def mousePressEvent(self, event):
        self.picked.emit(self.mark_at(event.position().x(), event.position().y()))


_STATE = {
    "none": "This picture has no boxes yet. It trains on its ordinary caption only.",
    "asked": "Nobody could tell who is who here, so this picture has no box caption yet. Say who "
             "they are and the next captioning run makes one.",
    "old": "These boxes are out of date. The next captioning run makes them again.",
    "edited": "You edited these boxes. Captioning runs leave them alone.",
    "renamed": "You edited these boxes, but Who's who has changed since. Check the names, or make "
               "the boxes again.",
    "ok": "",
}


class BoxPane(QWidget):
    """Everything about one picture's boxes, beside the BoxPicture it draws them on."""
    changed = Signal()        # this picture's boxes or names changed
    confirmed = Signal()      # "Looks right"
    names_again = Signal(str) # the picture's path; pressed while it runs = stop

    def __init__(self, folder: str, picture: BoxPicture, parent=None):
        super().__init__(parent)
        self._folder, self._picture = folder, picture
        self._path = self._pid = ""
        self._draft, self._who, self._entries, self._combos = None, [], [], []
        self._chosen, self._running = -1, False
        self.reload_names()
        picture.picked.connect(self._pick)

        self._state = _words("", PEACH)
        self._things = QCheckBox("Show objects and text too")
        self._things.setChecked(True)
        self._things.toggled.connect(lambda _on: self._mark())
        self._box_title = _words("")
        self._box_title.setObjectName("label_field")
        self._box_text = QPlainTextEdit()
        self._box_text.setReadOnly(True)
        self._box_text.setMinimumHeight(130)

        host = QWidget()
        self._people = QVBoxLayout(host)
        self._people.setAlignment(Qt.AlignTop)
        self._people.setSpacing(8)
        side = QScrollArea()
        side.setWidgetResizable(True)
        side.setFrameShape(QScrollArea.NoFrame)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side.setWidget(host)

        self._edit = QPushButton("Edit in MOSS Layout")
        self._edit.setToolTip("Open this picture and its boxes in the MOSS Layout tab of the "
                              "running Forge. It replaces what is open there.")
        self._edit.clicked.connect(self._send)
        self._fetch = QPushButton("Bring back my edits")
        self._fetch.setToolTip("In Forge, press Save JSON and keep the name it offers. Then "
                               "press this to see what changed and keep it.")
        self._fetch.clicked.connect(self._bring_back)
        self._again = QPushButton("Make these boxes again")
        self._again.clicked.connect(self._redo)
        self._right = QPushButton("Looks right")
        self._right.setObjectName("btn_start")
        self._right.clicked.connect(self._confirm)
        self._names = QPushButton("Rerun names")
        self._names.setToolTip("Look at this picture again for nothing but who is who, against "
                               "everyone's solo pictures, then write its description again with "
                               "the names in it.")
        self._names.clicked.connect(lambda: self.names_again.emit(self._path))
        self._looking = False
        self._note = _words("")
        forge, foot = QHBoxLayout(), QHBoxLayout()
        forge.addWidget(self._edit)
        forge.addWidget(self._fetch)
        foot.addWidget(self._names)
        foot.addWidget(self._again)
        foot.addStretch()
        foot.addWidget(self._right)
        for b in (self._edit, self._fetch, self._names, self._again, self._right):
            b.setAutoDefault(False)

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)
        col.addWidget(self._state)
        col.addWidget(side, 2)
        col.addWidget(self._things)
        col.addWidget(self._box_title)
        col.addWidget(self._box_text, 1)
        col.addWidget(self._note)
        col.addLayout(forge)
        col.addLayout(foot)

    def reload_names(self):
        self._data = ww.load(self._folder)
        self._answers = ww.resolve(self._data)

    def set_running(self, on: bool):
        """A run writes boxes itself: only looking and naming are safe meanwhile."""
        self._running = on
        self._buttons()

    def set_looking(self, on: bool, note: str = ""):
        """"Rerun names" is at work on a picture."""
        self._looking = on
        self._buttons()
        self._note.setText(note)

    def people(self) -> list:
        return self._who

    def apply_names(self, found: dict):
        """{index in people(): name}, agreed to by the user."""
        self.reload_names()
        now = self._names_now()
        for i, name in found.items():
            if now[i] != name:
                ww.name_box(self._data, self._pid, self._who[i]["box"], name)
        ww.save(self._folder, self._data)
        self._read()
        self.changed.emit()

    # ---- the picture ----
    def show_picture(self, path: str):
        self._path, self._pid = path, ww.picture_id(path) if Path(path).is_file() else ""
        self._note.setText("")
        self._read()

    def _read(self):
        self.reload_names()
        raw = ww.raw_layout(self._folder, self._pid) if self._pid else {}
        self._draft = raw["draft"] if isinstance(raw.get("draft"), dict) else None
        self._who = [p for p in raw.get("who") or [] if p["box"]]
        self._chosen = -1
        self._entries = box_entries(self._draft, self._who)
        while self._people.count():
            w = self._people.takeAt(0).widget()
            w.setParent(None)
            w.deleteLater()
        self._combos = []
        names = ww.person_names(self._data)
        for i, p in enumerate(self._who):
            self._people.addWidget(self._person(i, p, names))
        if self._draft is not None and not self._who:
            self._people.addWidget(_words("No people were boxed in this picture."))
        self._mark()
        self._buttons()

    def state(self) -> str:
        return ww.box_state(self._folder, self._data, self._answers, self._pid) if self._pid \
            else "none"

    def _buttons(self):
        state, boxed = self.state(), self._draft is not None
        self._state.setText(_STATE[state])
        self._state.setVisible(bool(_STATE[state]))
        self._things.setEnabled(boxed)
        # Out-of-date boxes still carry the old names, so they aren't worth editing.
        self._edit.setEnabled(boxed and state != "old")
        self._fetch.setEnabled(boxed and state != "old" and not self._running)
        self._again.setEnabled((boxed or bool(self._who)) and state != "old" and not self._running)
        self._right.setEnabled((boxed or bool(self._who)) and not self._running)
        self._names.setText("Stop" if self._looking else "Rerun names")
        self._names.setEnabled(self._looking or (not self._running and
                                                 self._pid in self._data["pictures"]))

    def _person(self, i: int, p: dict, names: list) -> QWidget:
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 6)
        col.setSpacing(3)
        row = QHBoxLayout()
        swatch = QLabel(str(i + 1))
        swatch.setAlignment(Qt.AlignCenter)
        swatch.setFixedSize(30, 30)
        swatch.setStyleSheet(f"background: {_colour(i)}; color: {INK}; font-weight: 700;")
        combo = QComboBox()
        for shown, stored in name_choices(names):
            combo.addItem(shown, stored)
        combo.activated.connect(lambda _n, i=i: self._name(i))
        if self.state() in ("edited", "renamed"):
            combo.setEnabled(False)
            combo.setToolTip("These names come from your edit. Change them in MOSS Layout, or "
                             "make the boxes again.")
        elif self._pid not in self._data["pictures"]:
            combo.setEnabled(False)
            combo.setToolTip("Open Who's who on Home so it can look at this picture first.")
        self._combos.append(combo)
        row.addWidget(swatch)
        row.addWidget(combo, 1)
        col.addLayout(row)
        how = ("Matched by looks, no face to go by. Check this one." if p.get("looks_match") else
               "" if p["name"] or p.get("unknown") else "Not named.")
        if how:
            col.addWidget(_words(how, PEACH if p.get("looks_match") else ""))
        if p["looks"]:
            col.addWidget(_words(p["looks"]))
        return box

    # ---- the boxes ----
    def _names_now(self) -> list:
        if self._pid not in self._data["pictures"] or self.state() in ("edited", "renamed"):
            return [p["name"] or (p["label"] if p["label"] in ww.UNKNOWNS else None)
                    for p in self._who]
        return ww.box_answers(self._data, self._pid, self._who)

    def _mark(self):
        """Draw the boxes, and show each person's name as it is now."""
        names, marks, self._marked = self._names_now(), [], []
        for combo, name in zip(self._combos, names):
            combo.setCurrentIndex(max(0, combo.findData(name)) if name is not None else 0)
        for n, e in enumerate(self._entries):
            words, colour = e["words"], e["colour"]
            if e["who"] is not None:
                name, p = names[e["who"]], self._who[e["who"]]
                said = (p["label"] or "?") if name is None else name or "someone else"
                words, colour = f"{e['who'] + 1}  {said}", _colour(e["who"])
            elif not self._things.isChecked():
                continue
            marks.append((e["box"], words, colour))
            self._marked.append(n)
        self._picture.set_marks(marks, self._marked.index(self._chosen)
                                if self._chosen in self._marked else -1)
        self._read_out()

    def _pick(self, mark: int):
        self._chosen = self._marked[mark] if 0 <= mark < len(self._marked) else -1
        self._mark()

    def _read_out(self):
        """The box clicked, in full; the whole picture's caption when none is."""
        if self._chosen >= 0:
            e = self._entries[self._chosen]
            self._box_title.setText(e["title"])
            self._box_text.setPlainText(e["text"])
        else:
            self._box_title.setText("Whole picture (click a box to read its caption)"
                                    if self._draft else "")
            self._box_text.setPlainText(self._draft["summary"]["caption"] if self._draft else "")

    # ---- answers ----
    def _name(self, i: int):
        self.reload_names()      # Who's who may have saved since this picture was opened
        ww.name_box(self._data, self._pid, self._who[i]["box"], self._combos[i].currentData())
        ww.save(self._folder, self._data)
        self._answers = ww.resolve(self._data)
        self._mark()
        self._buttons()
        self.changed.emit()

    def _confirm(self):
        """Only noted with the boxes: writing the names down as answers would count as a
        change and have the approved boxes made again."""
        ww.set_checked(self._folder, self._pid, True)
        self.confirmed.emit()

    def _redo(self):
        if self.state() in ("edited", "renamed") and QMessageBox.question(
                self, "Make these boxes again",
                "You edited these boxes yourself. Making them again replaces your edits on the "
                "next captioning run.\n\nGo on?") != QMessageBox.Yes:
            return
        ww.redo_boxes(self._folder, self._pid)
        named_captions.forget(self._folder, self._pid)
        self._read()
        self.changed.emit()

    # ---- MOSS Layout in Forge ----
    def _scene(self) -> str:
        return forge_api.scene_path(Path(self._path).stem, Path(self._folder).name)

    def _send(self):
        try:
            image = reference_data_url(self._path, self._draft["width"], self._draft["height"])
        except OSError as e:
            self._note.setText(f"Can't send: the picture could not be read ({e})")
            return
        # Never with Keep LoRA or Keep characters: what is loaded there would come back as
        # part of this picture's training caption.
        error = forge_api.send_layout(AppSettings().get("forge_api_url"), self._draft,
                                      Path(self._path).stem, image,
                                      set_name=Path(self._folder).name)
        self._note.setText(error or "Sent. Change it in Forge, press Save JSON and keep the name "
                                    "it offers, then press Bring back my edits.")

    def _bring_back(self):
        new, why = forge_api.read_layout(AppSettings().get("forge_api_url"), self._scene())
        why = why or layout_edits.problem(new, self._draft)
        if why:
            self._note.setText(f"Nothing changed here: {why}")
            return
        found = layout_edits.changes(self._draft, new)
        if not found:
            self._note.setText("The layout saved in Forge is the same as this one. Did you press "
                               "Save JSON there, under the name it offered?")
            return
        more = [f"and {len(found) - 15} more"] if len(found) > 15 else []
        ask = QMessageBox(QMessageBox.Question, "Bring back my edits", "\n".join(
            [f"What changed in {Path(self._path).name}:", "", *found[:15], *more, "",
             "Keep these changes?"]), QMessageBox.Yes | QMessageBox.No, self)
        ask.setTextFormat(Qt.PlainText)
        if ask.exec() != QMessageBox.Yes:
            return
        mark = ww.picture_mark(ww.people_in(self._data, self._pid, self._answers),
                               ww.strangers_in(self._data, self._pid, self._answers))
        due = layout_edits.save(self._folder, self._pid, new, ww.person_names(self._data), mark)
        self._read()
        self._note.setText("Saved." + (" Who is where changed, so the next captioning run "
                                       "writes this picture's description again." if due else ""))
        self.changed.emit()


def _colour(i: int) -> str:
    return PEOPLE_COLOURS[i % len(PEOPLE_COLOURS)]


def _words(text: str, colour: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    if colour:
        label.setStyleSheet(f"color: {colour};")
    return label


def box_entries(draft, who: list) -> list:
    """Every box to draw: {"box" (0 to 1), "words", "colour", "title", "text" (its caption in
    full), "who" (whose it is in `who`, or None)}. People without a caption of their own (a
    panel page, a picture given up on) come last."""
    out, left = [], set(range(len(who)))
    marks = draft_marks(draft) if draft else []
    for item, (box, words, colour) in zip(draft["items"] if draft else [], marks):
        whose = None
        if item["label"] == "character":
            alike = {i: ww.box_overlap([v / 1000 for v in who[i]["box"]], box) for i in left}
            whose = max(alike, key=alike.get, default=None)
            if whose is not None and alike[whose] < 0.9:
                whose = None
            left.discard(whose)
        text = item["caption"]
        if item.get("text"):
            text = f"Exact words: {item['text']}\n\n{text}"
        if item.get("tags"):
            text += f"\n\nKeywords: {', '.join(item['tags'])}"
        out.append({"box": box, "words": words, "colour": colour, "text": text, "who": whose,
                    "title": {"character": "Person", "text": "Text"}.get(item["label"], "Object")})
    for i in sorted(left):
        out.append({"box": tuple(v / 1000 for v in who[i]["box"]), "words": "", "colour": PEACH,
                    "title": "Person", "text": who[i]["looks"] or "No caption for this one yet.",
                    "who": i})
    return out
