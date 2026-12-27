"""Who's who for a whole photo set: name each person in a few photos, check the rest.

Opened from Home's Caption pillar for MOSS runs, and holds the box-captions switch. The
faces are found on a worker thread; each answer re-matches every other face at once
(core/whos_who.py) and is saved straight away, so closing loses nothing.
"""
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea,
                               QSplitter, QVBoxLayout, QWidget)

from core import named_captions, whos_who as ww
from core.face_match import FaceFinder, FaceModelError
from ui.box_view import name_choices

THUMB = 132
NEEDS_ME, EVERYONE = "needs me", "everyone"
_HOW = {ww.YOU: "you named", ww.FROM_FILE: "from the file name", ww.MATCHED: "matched",
        ww.UNSURE: "needs you", ww.STRANGE: "someone else"}


class _Combo(QComboBox):
    """Scrolling the grid must not change an answer under the pointer."""

    def wheelEvent(self, event):
        event.ignore()


def _thumb(image, box, face: bool = True) -> QImage:
    """A square cut round the face with some of its surroundings, all of the box when it is
    not a face, or the whole picture."""
    if box and not face:
        image = image.crop(tuple(int(v) for v in box))
    elif box:
        x1, y1, x2, y2 = box
        half = max(x2 - x1, y2 - y1) * 0.9
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        image = image.crop((int(max(0, cx - half)), int(max(0, cy - half)),
                            int(min(image.width, cx + half)), int(min(image.height, cy + half))))
    image = image.convert("RGB")
    image.thumbnail((THUMB, THUMB))
    return QImage(image.tobytes(), image.width, image.height, 3 * image.width,
                  QImage.Format_RGB888).copy()


def _spots(pic: dict) -> list:
    """What a picture's tiles are about: each face, each person boxed without a face, or
    the whole picture when neither was found."""
    return ([("faces", i) for i in range(len(pic["faces"]))]
            + [("unseen", i) for i in range(len(pic.get("unseen", ())))]) or [("whole", 0)]


class _Scan(QThread):
    progress = Signal(int, int)
    thumbs = Signal(str, str, list)     # picture id, path, one QImage per tile, see _spots
    failed = Signal(str)

    def __init__(self, folder: str, pack: str, parent=None):
        super().__init__(parent)
        self._folder, self._pack = folder, pack

    def run(self):
        from PIL import Image
        try:
            data = ww.scan(self._folder, FaceFinder(self._pack),
                           tick=lambda n, total, _p: self.progress.emit(n, total),
                           stop=self.isInterruptionRequested)
            for path in ww.pictures(self._folder):
                if self.isInterruptionRequested():
                    return
                pid = ww.picture_id(path)
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    pic = data["pictures"][pid]
                    self.thumbs.emit(pid, path, [
                        _thumb(im, pic[kind][i]["box"] if kind != "whole" else None,
                               kind == "faces") for kind, i in _spots(pic)])
        except (FaceModelError, OSError, ValueError) as e:
            self.failed.emit(str(e))


class _Tile(QFrame):
    answered = Signal()

    def __init__(self, pid: str, spot: tuple, path: str, image: QImage):
        super().__init__()
        self.pid, (self.kind, self.index) = pid, spot
        self.name, self.how = None, ww.UNSURE     # as last shown
        self.setObjectName("af_card")
        col = QVBoxLayout(self)
        col.setContentsMargins(8, 8, 8, 8)
        col.setSpacing(4)
        picture = QLabel()
        picture.setPixmap(QPixmap.fromImage(image))
        picture.setAlignment(Qt.AlignCenter)
        picture.setMinimumHeight(THUMB)
        picture.setToolTip(path)
        self._combo = _Combo()
        self.setFixedWidth(THUMB + 32)
        self._combo.activated.connect(lambda _i: self.answered.emit())
        self._note = QLabel()
        self._note.setObjectName("af_eyebrow_mute")
        for w in (picture, self._combo, self._note):
            col.addWidget(w)

    def show_answer(self, names: list, name, how: str):
        """`name` None = nobody said yet."""
        self.name, self.how = name, how
        self._combo.clear()
        for shown, stored in name_choices(names):
            self._combo.addItem(shown, stored)
        self._combo.setCurrentIndex(max(0, self._combo.findData(name)) if name is not None else 0)
        self._note.setText(_HOW[how] + ("" if self.kind == "faces" else ", no face seen"))

    def answer(self):
        return self._combo.currentData()


class WhosWhoDialog(QDialog):
    boxes_toggled = Signal(bool)
    check_requested = Signal()      # show the picture window; returns once it is closed
    names_requested = Signal()      # look at every unsure name again; this screen closes first

    def __init__(self, folder: str, pack: str, boxes_on: bool, trigger: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Who's who")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(960, 700)            # the size it goes back to when it isn't full screen
        self.setWindowState(Qt.WindowMaximized)
        self._folder, self._trigger = folder, trigger.strip()
        self._data = ww.load(folder)
        self._tiles, self._waiting, self._columns = [], set(), 0

        self._switch = QCheckBox("Box captions: teach MOSS who is where in each picture")
        self._switch.setChecked(boxes_on)
        self._switch.toggled.connect(self.boxes_toggled)
        about = QLabel("Name each person in a few photos and the rest are matched by face. "
                       "Then pick each name under Show to check their matches in one go. "
                       "Someone listed in the file name with no face to go by is matched by "
                       "their looks. Anyone else is described from the picture, never guessed. "
                       "People the boxes find without a face show up here afterwards. Name one "
                       "and that picture's boxes and description are redone next time.")
        about.setObjectName("af_marker")
        about.setWordWrap(True)

        # Both halves scroll: a big cast must never push the buttons off the screen.
        cast = QWidget()
        self._people = QVBoxLayout(cast)
        self._people.setContentsMargins(0, 0, 8, 0)
        self._people.setSpacing(6)
        self._people.setAlignment(Qt.AlignTop)
        self._cast = QScrollArea()
        self._cast.setWidgetResizable(True)
        self._cast.setFrameShape(QFrame.NoFrame)
        self._cast.setWidget(cast)
        self._cast.verticalScrollBar().rangeChanged.connect(self._show_added)
        self._added = False
        add = QPushButton("Add a person")
        add.clicked.connect(self._add_person)
        self._warning = QLabel()
        self._warning.setWordWrap(True)
        self._warning.setTextFormat(Qt.PlainText)     # these show text from dataset files

        self._status = QLabel("Looking for faces…")
        self._status.setTextFormat(Qt.PlainText)
        self._bar = QProgressBar()
        self._bar.setTextVisible(False)
        self._show = _Combo()
        self._show.setMinimumWidth(260)
        self._show.setToolTip("Pick a person to see everyone matched to them side by side")
        self._show.activated.connect(lambda _i: self._lay_out())
        self._accept = QPushButton()
        self._accept.setAutoDefault(False)
        self._accept.clicked.connect(self._accept_all)
        self._undo = QPushButton("Undo")
        self._undo.setToolTip("Take back the last time you accepted everyone at once")
        self._undo.setAutoDefault(False)
        self._undo.clicked.connect(self._undo_all)
        self._accepted = []              # the tiles of the last "All of these are…"
        line = QHBoxLayout()
        line.addWidget(self._status, 1)
        line.addWidget(QLabel("Show"))
        line.addWidget(self._show)
        agree = QHBoxLayout()
        agree.addWidget(self._accept)
        agree.addWidget(self._undo)
        agree.addStretch()
        self._accept.hide()
        self._undo.hide()

        host = QWidget()
        self._grid = QGridLayout(host)
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._grid.setSpacing(10)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setWidget(host)
        photos = QWidget()
        right = QVBoxLayout(photos)
        right.setContentsMargins(8, 0, 0, 0)
        right.setSpacing(10)
        right.addLayout(line)
        right.addLayout(agree)
        right.addWidget(self._bar)
        right.addWidget(self._scroll, 1)
        self._halves = QSplitter(Qt.Horizontal)
        self._halves.addWidget(self._cast)
        self._halves.addWidget(photos)
        self._halves.setChildrenCollapsible(False)
        self._cast.setMinimumWidth(460)
        self._halves.setSizes([600, 900])
        self._halves.setStretchFactor(0, 2)
        self._halves.setStretchFactor(1, 3)
        self._halves.splitterMoved.connect(lambda *_a: self._fit())

        done = QPushButton("Done")
        done.setObjectName("btn_start")
        done.clicked.connect(self.accept)
        foot = QHBoxLayout()
        foot.addWidget(add)
        self._check = QPushButton("Check the boxes…")
        self._check.setToolTip("See each picture with its boxes drawn on it, and put wrong "
                               "names right")
        self._check.setAutoDefault(False)
        self._check.setEnabled(False)
        self._check.clicked.connect(self._check_boxes)
        foot.addWidget(self._check)
        self._names = QPushButton("Check the names")
        self._names.setToolTip("Go through the whole set for nothing but who is who. Names from "
                               "a face or from you are left alone. You see what it found before "
                               "anything is kept.")
        self._names.setAutoDefault(False)
        self._names.setEnabled(False)
        self._names.clicked.connect(self._check_names)
        foot.addWidget(self._names)
        foot.addStretch()
        foot.addWidget(done)

        col = QVBoxLayout(self)
        col.setContentsMargins(22, 18, 22, 18)
        col.setSpacing(10)
        col.addWidget(self._switch)
        col.addWidget(about)
        col.addWidget(self._warning)
        col.addWidget(self._halves, 1)
        col.addLayout(foot)
        add.setAutoDefault(False)
        done.setAutoDefault(False)

        self._fill_show()
        self._pack = pack
        self._start_scan()

    # ---- the scan ----
    def _start_scan(self):
        self._scan = _Scan(self._folder, self._pack, self)
        self._scan.progress.connect(self._on_progress)
        self._scan.thumbs.connect(self._on_thumbs)
        self._scan.failed.connect(self._on_failed)
        self._scan.finished.connect(self._on_scanned)
        self._ready = False
        self._check.setEnabled(False)
        self._bar.setVisible(True)
        self._scan.start()

    def _check_names(self):
        self.accept()
        self.names_requested.emit()

    def _check_boxes(self):
        """The other screen can name people too, so this one reads everything again after."""
        self.check_requested.emit()
        for tile in self._tiles:
            tile.setParent(None)
            tile.deleteLater()
        self._tiles, self._waiting, self._accepted = [], set(), []
        self._start_scan()

    def _on_progress(self, done: int, total: int):
        self._bar.setRange(0, total)
        self._bar.setValue(done)

    def _on_thumbs(self, pid: str, path: str, images: list):
        if not self._ready:              # the scan has saved; from here the screen owns the file
            self._ready = True
            self._data = ww.load(self._folder)
            if not self._data["people"] and self._trigger:
                self._data["people"].append({"name": self._trigger, "description": ""})
            self._show_people()
        for spot, image in zip(_spots(self._data["pictures"][pid]), images):
            tile = _Tile(pid, spot, path, image)
            tile.answered.connect(lambda t=tile: self._on_answer(t))
            self._tiles.append(tile)

    def _on_failed(self, why: str):
        self._status.setText(why)
        self._bar.setVisible(False)

    def _on_scanned(self):
        self._bar.setVisible(False)
        if self._ready:
            self.refresh()
            boxed = any(ww.who_or_draft(self._folder, pid) for pid in self._data["pictures"])
            self._check.setEnabled(boxed)
            self._names.setEnabled(boxed)

    # ---- people ----
    def _show_people(self):
        while self._people.count():
            row = self._people.takeAt(0).widget()
            row.setParent(None)
            row.deleteLater()
        for person in self._data["people"]:
            self._people.addWidget(self._person_row(person))

    def _person_row(self, person: dict) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        name = QLineEdit(person["name"])
        name.setPlaceholderText("Name (the word the LoRA learns)")
        name.setMaximumWidth(230)
        looks = QLineEdit(person.get("description", ""))
        looks.setPlaceholderText("Description, if you want one in every caption (optional)")
        gone = QPushButton("Remove")
        gone.setAutoDefault(False)
        name.editingFinished.connect(lambda: self._rename(person, name))
        looks.editingFinished.connect(lambda: self._describe(person, looks.text()))
        gone.clicked.connect(lambda: self._remove(person))
        h.addWidget(name)
        h.addWidget(looks, 1)
        h.addWidget(gone)
        return row

    def _add_person(self):
        if not self._ready:
            return
        taken, n = set(ww.person_names(self._data)), 1
        while f"Person {n}" in taken:
            n += 1
        self._data["people"].append({"name": f"Person {n}", "description": ""})
        self._show_people()
        self.refresh()
        edit = self._people.itemAt(self._people.count() - 1).widget().findChild(QLineEdit)
        edit.setFocus()
        edit.selectAll()

    def _rename(self, person: dict, edit: QLineEdit):
        new = " ".join(edit.text().split())
        if new == person["name"]:
            return
        if not new or new in ww.person_names(self._data):
            edit.setText(person["name"])
            return
        ww.rename_person(self._data, person["name"], new)
        self.refresh()

    def _describe(self, person: dict, text: str):
        if text.strip() != person.get("description", ""):
            person["description"] = text.strip()
            ww.save(self._folder, self._data)

    def _remove(self, person: dict):
        ww.remove_person(self._data, person["name"])
        self._show_people()
        self.refresh()

    # ---- faces ----
    def _on_answer(self, tile: _Tile):
        if tile in self._accepted:
            self._accepted.remove(tile)      # a newer answer: Undo leaves it alone
        self._put(tile, tile.answer())
        self.refresh()

    def _put(self, tile: _Tile, name):
        pic = self._data["pictures"][tile.pid]
        if tile.kind == "whole":
            pic["whole"] = name
        else:
            pic[tile.kind][tile.index]["name"] = name

    # ---- one person at a time ----
    def _to_accept(self, name) -> list:
        """What the app matched to a person by itself and the user hasn't confirmed."""
        return [t for t in self._tiles if name and t.name == name
                and t.how in (ww.MATCHED, ww.FROM_FILE)]

    def _fill_show(self):
        """Who can be shown, each with how many matches are left to look at."""
        now = self._show.currentData()
        self._show.clear()
        self._show.addItem("What needs me", NEEDS_ME)
        self._show.addItem("Everyone", EVERYONE)
        for name in ww.person_names(self._data):
            left = len(self._to_accept(name))
            self._show.addItem(f"{name} ({left} to check)" if left else name, (name,))
        self._show.setCurrentIndex(max(0, next(
            (i for i in range(self._show.count()) if self._show.itemData(i) == now), 0)))

    def _person(self):
        """The one person being shown, or None."""
        now = self._show.currentData()
        return now[0] if isinstance(now, (tuple, list)) else None

    def _shown(self) -> list:
        """The tiles to show; for one person, those still to check come first."""
        if self._show.currentData() == EVERYONE:
            return list(self._tiles)
        name = self._person()
        if name is None:
            return [t for t in self._tiles if t in self._waiting]
        return sorted((t for t in self._tiles if t.name == name), key=lambda t: t.how == ww.YOU)

    def _accept_all(self):
        name = self._person()
        self._accepted = self._to_accept(name)
        for t in self._accepted:
            self._put(t, name)
        self.refresh()

    def _undo_all(self):
        for t in self._accepted:
            self._put(t, None)
        self._accepted = []
        self.refresh()

    def refresh(self):
        """Save, match everyone again and show the answers."""
        ww.save(self._folder, self._data)
        answers, names = ww.resolve(self._data), ww.person_names(self._data)
        self._waiting = set()
        for t in self._tiles:
            pic = self._data["pictures"][t.pid]
            if t.kind == "unseen":
                name = pic["unseen"][t.index]["name"]
                how = ww.UNSURE if name is None else ww.YOU
            elif t.kind == "faces":
                a = answers[t.pid][t.index]
                name, how = (None if a.how == ww.UNSURE else a.name), a.how
            else:
                name, how = pic.get("whole"), ww.YOU
                listed = [n for n in (pic.get("file") or {}).get("people", ()) if n in names]
                if name is None:
                    name = listed[0] if len(listed) == 1 else None
                    how = ww.FROM_FILE if listed else ww.UNSURE
            if how == ww.UNSURE:
                self._waiting.add(t)
            t.show_answer(names, name, how)
        self._fill_show()
        n = ww.summary(self._data, answers)
        self._status.setText(f"{n['named']} named across {n['pictures']} pictures. "
                             + (f"{len(self._waiting)} need you." if self._waiting
                                else "Nothing needs you."))
        lost = self._trigger and names and self._trigger.lower() not in (x.lower() for x in names)
        warn = [f"Nobody here is called {self._trigger}, this LoRA's trigger word."] if lost \
            and len(names) == 1 else []
        check = named_captions.to_check(self._folder)
        if check:
            warn.append("Descriptions whose names may be wrong: "
                        + "; ".join(f"{n} ({why})" for n, why in check) + ".")
        self._warning.setText("\n".join(warn))
        self._warning.setVisible(bool(self._warning.text()))
        self._lay_out()

    def _across(self) -> int:
        """How many photos fit side by side."""
        return max(1, (self._scroll.viewport().width() - 12) // (THUMB + 32 + 10))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit()

    def _fit(self):
        if self._across() != self._columns:
            self._lay_out()

    def _show_added(self, _low, high):
        """A person just added sits at the end of the list."""
        if self._added:
            self._added = False
            self._cast.verticalScrollBar().setValue(high)

    def _lay_out(self):
        self._columns = self._across()
        while self._grid.count():
            self._grid.takeAt(0)
        for t in self._tiles:
            t.setVisible(False)
        for n, t in enumerate(self._shown()):
            self._grid.addWidget(t, n // self._columns, n % self._columns)
            t.setVisible(True)
        name = self._person()
        left = len(self._to_accept(name))
        self._accept.setText(f"All {left} are {name}" if left > 1 else f"Yes, this is {name}")
        self._accept.setToolTip("Put any wrong one right first, with the list under its picture")
        self._accept.setVisible(left > 0)
        self._undo.setVisible(bool(self._accepted))

    def done(self, result):
        self._scan.requestInterruption()
        self._scan.wait()
        super().done(result)
