"""The picture window: one dataset image large, with its boxes, its caption, and exactly
what a MOSS run trains on. Opened from an image card, from Who's who ("Check the boxes…"),
and by "Follow the run", which keeps it on the picture a captioning run just finished.

Decoupled from DatasetTab via signals: it mutates the shared DatasetCharacters
object in place and emits `caption_saved` / `cast_changed` so the tab can persist
and refresh the gallery card.
"""
import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
    QScrollArea, QStackedWidget, QTextEdit, QVBoxLayout, QWidget,
)

from core.caption_lint import format_warning, lint_caption
from core.dataset_manager import load_caption, save_caption
from core import characters as characters_mod
from core import moss_captions, whos_who as ww
from ui.box_view import BoxPane, BoxPicture
from ui.collapsible import CollapsibleBox

BOXES, CAPTION, TRAINED = range(3)


def trained_text(image: Path, folder: str, resolution: int, raw: bool) -> str:
    """The captions a MOSS run with box captions trains this picture on (core.moss_captions)."""
    boxes, plain = moss_captions.parts_for(image, folder, resolution)
    if raw:
        return f"\n{moss_captions.SEPARATOR}\n".join(p for p in (boxes, plain) if p)
    parts = []
    if boxes:
        said = json.loads(boxes)
        lines = ["1. THE BOXES", "", "Whole picture: " + said["summary"]["caption"]]
        if said["summary"].get("meta"):
            lines.append("Style words: " + ", ".join(said["summary"]["meta"]))
        for item in said["items"]:
            line = {"character": "Person", "text": "Text"}.get(item["label"], "Object")
            line += f" {item['text']}: " if item.get("text") else ": "
            line += item["caption"]
            if item.get("tags"):
                line += f" [{', '.join(item['tags'])}]"
            lines += ["", line]
        parts.append("\n".join(lines))
    else:
        parts.append("1. THE BOXES\n\nNone, so this picture trains on its ordinary caption only.")
    parts.append("2. THE ORDINARY CAPTION\n\n" + (plain or "None yet."))
    if boxes and plain:
        parts.insert(0, "With box captions on, the trainer picks one of these two at random "
                        "each time it sees the picture.")
    return "\n\n\n".join(parts)


class ImageEditorDialog(QDialog):
    caption_saved = Signal(str, str)     # (txt_path, text)
    cast_changed = Signal(str)           # (image_name)
    names_requested = Signal(str)       # look again at who is who in this picture
    recombine_requested = Signal(str)    # (image_path) — rebuild .txt from sidecars

    def __init__(self, items, index, characters, parent=None, folder="", resolution=0,
                 only_unchecked=False):
        """`folder` and `resolution` (the run's) turn on the box views; without a folder this
        is the plain caption editor. `only_unchecked` starts on the boxes nobody has checked."""
        super().__init__(parent)
        self._every = list(items or [])
        self._items = items or []
        self._folder, self._resolution = folder, resolution
        self._running = self._dirty = self._sidecars_dirty = False
        self._index = max(0, min(index, len(self._items) - 1)) if self._items else 0
        self._chars = characters
        self._cast_checks = []         # list[(token, QCheckBox)]
        self._approved = []            # pictures passed with "Looks right", the last one last

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self._flush_caption)

        self._sidecar_timer = QTimer(self)
        self._sidecar_timer.setSingleShot(True)
        self._sidecar_timer.setInterval(400)
        self._sidecar_timer.timeout.connect(self._flush_sidecars)

        self.setWindowTitle("Edit Image")
        self.setMinimumSize(1040, 680)
        self._build_ui()
        if folder:
            self.resize(1320, 820)
            if only_unchecked:
                self._only.setChecked(True)      # filters, then shows the first one
        if not only_unchecked:
            self._load_current()

    # ------------------------------------------------------------------
    def _current(self):
        return self._items[self._index] if self._items else None

    def image_name(self):
        c = self._current()
        return Path(c["image_path"]).name if c else ""

    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setSpacing(14)

        # ---- left: navigation + image ----
        left = QVBoxLayout()
        nav = QHBoxLayout()
        self._prev_btn = QPushButton("‹ Prev")
        self._prev_btn.clicked.connect(lambda: self._go(-1))
        self._counter = QLabel("")
        self._counter.setAlignment(Qt.AlignCenter)
        self._next_btn = QPushButton("Next ›")
        self._next_btn.clicked.connect(lambda: self._go(1))
        nav.addWidget(self._prev_btn)
        nav.addWidget(self._counter, 1)
        nav.addWidget(self._next_btn)
        left.addLayout(nav)

        self._picture = BoxPicture()
        self._picture.setObjectName("image_thumb")
        left.addWidget(self._picture, 1)

        self._name_label = QLabel("")
        self._name_label.setObjectName("image_filename")
        self._name_label.setAlignment(Qt.AlignCenter)
        left.addWidget(self._name_label)
        watch = QHBoxLayout()
        self._only = QCheckBox("Only boxes I haven't checked")
        self._only.toggled.connect(self._refilter)
        self._only.setVisible(bool(self._folder))
        self._follow = QCheckBox("Follow the run")
        self._follow.setToolTip("Show each picture as its boxes and its description are "
                                "finished. Going to another picture yourself switches it off.")
        self._follow.setVisible(False)
        self._follow.toggled.connect(lambda on: on and self._only.setChecked(False))
        watch.addWidget(self._only)
        watch.addWidget(self._follow)
        watch.addStretch()
        left.addLayout(watch)
        root.addLayout(left, 3)

        # ---- right: boxes | caption + cast | what a run trains on ----
        side = QVBoxLayout()
        self._views, self._stack = [], QStackedWidget()
        if self._folder:
            tabs = QHBoxLayout()
            tabs.setSpacing(0)
            for n, text in enumerate(("Boxes", "Caption", "What MOSS trains on")):
                b = QPushButton(text)
                b.setObjectName("af_segment")
                b.setCheckable(True)
                b.setAutoDefault(False)
                b.clicked.connect(lambda _c=False, n=n: self._view(n))
                self._views.append(b)
                tabs.addWidget(b)
            tabs.addStretch()
            side.addLayout(tabs)
            self._boxes = BoxPane(self._folder, self._picture)
            self._boxes.changed.connect(self._show_trained)
            self._boxes.confirmed.connect(self._on_confirmed)
            self._boxes.names_again.connect(self._ask_names)
            self._stack.addWidget(self._boxes)
        caption_page = QWidget()
        right = QVBoxLayout(caption_page)
        right.setContentsMargins(0, 0, 0, 0)
        self._stack.addWidget(caption_page)
        side.addWidget(self._stack, 1)
        cap_title = QLabel("Caption")
        cap_title.setObjectName("label_section")
        right.addWidget(cap_title)

        self._caption_edit = QTextEdit()
        self._caption_edit.setPlaceholderText("Caption…")
        self._caption_edit.textChanged.connect(self._on_caption_changed)
        right.addWidget(self._caption_edit, 1)

        # Soft conflict warning (e.g. "black hair" + "brown hair" in one caption).
        self._lint_label = QLabel("")
        self._lint_label.setWordWrap(True)
        self._lint_label.setObjectName("label_note")
        self._lint_label.setVisible(False)
        right.addWidget(self._lint_label)

        # Editable sidecar accordions — the pristine sources Combine rebuilds .txt from.
        # Edits autosave to the sidecar files; the .txt only changes on Rebuild.
        self._tags_box = CollapsibleBox("Tags · .tags")
        self._tags_edit = QTextEdit()
        self._tags_edit.setPlaceholderText("— none —")
        self._tags_edit.setFixedHeight(64)
        self._tags_edit.textChanged.connect(self._on_sidecar_changed)
        self._tags_box.content_layout().addWidget(self._tags_edit)
        right.addWidget(self._tags_box)

        self._nl_box = CollapsibleBox("Description · .nl")
        self._nl_edit = QTextEdit()
        self._nl_edit.setPlaceholderText("— none —")
        self._nl_edit.setFixedHeight(72)
        self._nl_edit.textChanged.connect(self._on_sidecar_changed)
        self._nl_box.content_layout().addWidget(self._nl_edit)
        right.addWidget(self._nl_box)

        recombine_row = QHBoxLayout()
        self._recombine_btn = QPushButton("Rebuild from description and tags")
        self._recombine_btn.setToolTip(
            "Make this picture's caption again from its saved description and tags, with the "
            "trigger word and prefix. This replaces what is typed above."
        )
        self._recombine_btn.clicked.connect(self._on_recombine_clicked)
        recombine_row.addWidget(self._recombine_btn)
        recombine_row.addStretch()
        right.addLayout(recombine_row)

        cast_title = QLabel("CHARACTERS IN THIS IMAGE")
        cast_title.setObjectName("label_section")
        right.addWidget(cast_title)

        self._cast_area = QScrollArea()
        self._cast_area.setWidgetResizable(True)
        self._cast_area.setFrameShape(QFrame.NoFrame)
        self._cast_area.setMaximumHeight(150)
        self._cast_host = QWidget()
        self._cast_layout = QVBoxLayout(self._cast_host)
        self._cast_layout.setContentsMargins(0, 0, 0, 0)
        self._cast_area.setWidget(self._cast_host)
        right.addWidget(self._cast_area)

        oneoff_row = QHBoxLayout()
        oneoff_row.addWidget(QLabel("One-off:"))
        self._oneoff_tok = QLineEdit()
        self._oneoff_tok.setPlaceholderText("token")
        self._oneoff_tok.setFixedWidth(140)
        self._oneoff_desc = QLineEdit()
        self._oneoff_desc.setPlaceholderText("recognition description")
        self._oneoff_tok.editingFinished.connect(self._commit_cast)
        self._oneoff_desc.editingFinished.connect(self._commit_cast)
        oneoff_row.addWidget(self._oneoff_tok)
        oneoff_row.addWidget(self._oneoff_desc, 1)
        right.addLayout(oneoff_row)

        close_row = QHBoxLayout()
        self._back = QPushButton("‹ Back to the last one I passed")
        self._back.setToolTip("Pressed Looks right too soon? This returns to that picture and "
                              "marks its boxes as not checked yet.")
        self._back.setAutoDefault(False)
        self._back.setEnabled(False)
        self._back.setVisible(bool(self._folder))
        self._back.clicked.connect(self._go_back)
        close_row.addWidget(self._back)
        close_row.addStretch()
        close_btn = QPushButton("Done")
        close_btn.setObjectName("btn_primary")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)

        if self._folder:
            trained = QWidget()
            t = QVBoxLayout(trained)
            t.setContentsMargins(0, 0, 0, 0)
            self._raw = QCheckBox("Show it exactly as the trainer reads it")
            self._raw.toggled.connect(lambda _on: self._show_trained())
            self._trained = QPlainTextEdit()
            self._trained.setReadOnly(True)
            t.addWidget(self._raw)
            t.addWidget(self._trained, 1)
            self._stack.addWidget(trained)
            self._view(BOXES)
        side.addLayout(close_row)
        root.addLayout(side, 2)

    # ---- the views ----
    def _view(self, n: int):
        self._stack.setCurrentIndex(n)
        for i, b in enumerate(self._views):
            b.setChecked(i == n)
        if n == TRAINED:
            self._flush_caption()
            self._show_trained()

    def _show_trained(self):
        if not self._folder or self._stack.currentIndex() != TRAINED:
            return
        c = self._current()
        if c and Path(c["image_path"]).is_file():
            self._trained.setPlainText(trained_text(
                Path(c["image_path"]), self._folder, self._resolution, self._raw.isChecked()))
        else:
            self._trained.setPlainText("")

    def _refilter(self):
        """Show every picture, or only those with boxes nobody has checked."""
        self._flush_caption()
        self._flush_sidecars()
        here = self._current()
        self._items = [i for i in self._every if Path(i["image_path"]).is_file() and
                       self._unchecked(i["image_path"])] if self._only.isChecked() else self._every
        self._index = self._items.index(here) if here in self._items else 0
        self._load_current()

    def _ask_names(self, path: str):
        self._flush_caption()
        self._flush_sidecars()
        self.names_requested.emit(path)

    def boxes(self) -> BoxPane:
        return self._boxes

    def _unchecked(self, path: str) -> bool:
        pid = ww.picture_id(path)
        return ww.who_or_draft(self._folder, pid) and not ww.is_checked(self._folder, pid)

    def _go_back(self):
        """Undo the last "Looks right" and show that picture again."""
        self._flush_caption()
        self._flush_sidecars()
        self._follow.setChecked(False)
        last = self._approved.pop()
        ww.set_checked(self._folder, ww.picture_id(last["image_path"]), False)
        if last not in self._items:          # "Only boxes I haven't checked" had dropped it
            self._items.insert(self._index, last)
        self._index = self._items.index(last)
        self._load_current()
        self._back_ready()

    def _back_ready(self):
        self._back.setEnabled(bool(self._approved) and not self._running)

    def _on_confirmed(self):
        self._approved.append(self._current())
        self._back_ready()
        if self._only.isChecked():
            at = self._index
            self._items = [i for n, i in enumerate(self._items) if n != at]
            self._index = max(0, min(at, len(self._items) - 1))
            self._load_current()
        elif self._index < len(self._items) - 1:
            self._go(1)

    # ---- a captioning run ----
    def set_running(self, on: bool):
        """A run writes these files itself, so meanwhile they can be read but not changed."""
        self._flush_caption()
        self._flush_sidecars()
        self._running = on
        for edit in (self._caption_edit, self._tags_edit, self._nl_edit):
            edit.setReadOnly(on)
        self._recombine_btn.setEnabled(not on)
        self._follow.setVisible(on)
        self._back_ready()
        if self._folder:
            self._boxes.set_running(on)
        if not on:
            self._follow.setChecked(False)
            self._from_disk()

    def show_image(self, path: str, follow: bool = False):
        """Go to a picture ("" = stay), or keep up with the run."""
        self._follow.setChecked(follow)
        if path:
            self._only.setChecked(False)
            self._index = next((n for n, i in enumerate(self._items)
                                if i["image_path"] == path), self._index)
            self._load_current()
        self.raise_()
        self.activateWindow()

    def follow(self, name: str):
        """The run just finished something for this picture."""
        if self._follow.isChecked():
            at = next((n for n, i in enumerate(self._items)
                       if Path(i["image_path"]).name == name), None)
            if at is None:
                return
            self._index = at
        elif name != self.image_name():
            return
        self._from_disk()

    def _from_disk(self):
        c = self._current()
        if c:
            c["caption"] = load_caption(c["txt_path"])
        self._load_current()

    def drop_picture(self, path: str):
        """The picture is gone: a run or the gallery sent it to the Recycle Bin."""
        gone = Path(path).name
        if self.image_name() == gone:
            self._save_timer.stop()          # its files must not be written back
            self._sidecar_timer.stop()
            self._dirty = self._sidecars_dirty = False
        here = self._current()
        self._every = [i for i in self._every if Path(i["image_path"]).name != gone]
        self._items = [i for i in self._items if Path(i["image_path"]).name != gone]
        self._approved = [i for i in self._approved if Path(i["image_path"]).name != gone]
        self._back_ready()
        self._index = self._items.index(here) if here in self._items else \
            max(0, min(self._index, len(self._items) - 1))
        self._load_current()

    def set_characters(self, characters):
        self._chars = characters
        self._rebuild_cast()

    # ------------------------------------------------------------------
    def _go(self, delta):
        if not self._items:
            return
        self._follow.setChecked(False)
        self._flush_caption()
        self._flush_sidecars()
        self._index = (self._index + delta) % len(self._items)
        self._load_current()

    def _load_current(self):
        c = self._current()
        self._stack.setEnabled(bool(c))
        self._picture.setVisible(bool(c))
        if not c:
            self._counter.setText("0 / 0")
            self._name_label.setText("Every picture with boxes has been checked."
                                     if self._only.isChecked() else "No pictures.")
            self._prev_btn.setEnabled(False)
            self._next_btn.setEnabled(False)
            return
        self._picture.show_picture(c["image_path"], [])
        if self._folder:
            self._boxes.show_picture(c["image_path"])
        name = self.image_name()
        self._name_label.setText(name)
        self._counter.setText(f"{self._index + 1} / {len(self._items)}")
        self._prev_btn.setEnabled(len(self._items) > 1)
        self._next_btn.setEnabled(len(self._items) > 1)
        # caption (block save while loading)
        self._caption_edit.blockSignals(True)
        self._caption_edit.setPlainText(c.get("caption", ""))
        self._caption_edit.blockSignals(False)
        self._dirty = False
        self._update_lint()
        self._load_sidecars(c["image_path"])
        self._rebuild_cast()
        self._show_trained()

    def _load_sidecars(self, image_path: str):
        stem = Path(image_path)
        for ext, edit in ((".tags", self._tags_edit), (".nl", self._nl_edit)):
            side = stem.with_suffix(ext)
            try:
                text = side.read_text(encoding="utf-8", errors="ignore").strip() if side.exists() else ""
            except OSError:
                text = ""
            edit.blockSignals(True)
            edit.setPlainText(text)
            edit.blockSignals(False)
        self._sidecars_dirty = False

    # ---- caption ----
    def _on_caption_changed(self):
        self._update_lint()
        self._dirty = True
        self._save_timer.start()

    def _flush_caption(self):
        """Save the caption if it was typed in. Text that wasn't touched is never written
        back: a run may have made a newer one since."""
        self._save_timer.stop()
        c = self._current()
        if not c or not self._dirty:
            return
        self._dirty = False
        text = self._caption_edit.toPlainText()
        c["caption"] = text
        save_caption(c["txt_path"], text)
        self.caption_saved.emit(c["txt_path"], text)

    def set_caption_text(self, text: str):
        """Push a disk-sourced caption (e.g. a fresh Rebuild) into the editor without
        triggering the debounced re-save of what was just read."""
        self._save_timer.stop()
        self._caption_edit.blockSignals(True)
        self._caption_edit.setPlainText(text)
        self._caption_edit.blockSignals(False)
        self._dirty = False
        c = self._current()
        if c:
            c["caption"] = text
        self._update_lint()

    def _update_lint(self):
        warning = format_warning(lint_caption(self._caption_edit.toPlainText()))
        self._lint_label.setText(warning)
        self._lint_label.setVisible(bool(warning))

    # ---- sidecars ----
    def _on_sidecar_changed(self):
        self._sidecars_dirty = True
        self._sidecar_timer.start()

    def _flush_sidecars(self):
        """Autosave .tags/.nl edits. A sidecar that never existed is not created for
        empty text — datasets captioned outside LoRA Forge stay sidecar-free."""
        self._sidecar_timer.stop()
        c = self._current()
        if not c or not self._sidecars_dirty:
            return
        self._sidecars_dirty = False
        stem = Path(c["image_path"])
        for ext, edit in ((".tags", self._tags_edit), (".nl", self._nl_edit)):
            side = stem.with_suffix(ext)
            text = edit.toPlainText()
            if not text.strip() and not side.exists():
                continue
            try:
                side.write_text(text, encoding="utf-8")
            except OSError:
                pass

    def _on_recombine_clicked(self):
        c = self._current()
        if not c:
            return
        self._flush_sidecars()   # combine reads from disk — edits must land first
        self.recombine_requested.emit(c["image_path"])

    # ---- cast ----
    def _rebuild_cast(self):
        while self._cast_layout.count():
            item = self._cast_layout.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self._cast_checks = []
        name = self.image_name()
        entry = self._chars.assignments.get(name, {"present": [], "oneoffs": []})
        present = set(entry.get("present", []))
        oneoffs = entry.get("oneoffs", [])

        if self._chars.roster:
            for ch in self._chars.roster:
                cb = QCheckBox(f"{ch.token}  —  {ch.description}" if ch.description else ch.token)
                cb.setChecked(ch.token in present)
                cb.toggled.connect(self._commit_cast)
                self._cast_layout.addWidget(cb)
                self._cast_checks.append((ch.token, cb))
        else:
            self._cast_layout.addWidget(QLabel("(No roster yet — add characters in the Dataset tab.)"))

        self._oneoff_tok.blockSignals(True)
        self._oneoff_desc.blockSignals(True)
        self._oneoff_tok.setText(oneoffs[0]["token"] if oneoffs else "")
        self._oneoff_desc.setText(oneoffs[0]["description"] if oneoffs else "")
        self._oneoff_tok.blockSignals(False)
        self._oneoff_desc.blockSignals(False)

    def _commit_cast(self, *_):
        name = self.image_name()
        if not name:
            return
        present = [tok for tok, cb in self._cast_checks if cb.isChecked()]
        oneoffs = []
        if self._oneoff_tok.text().strip():
            oneoffs.append({"token": self._oneoff_tok.text().strip(),
                            "description": self._oneoff_desc.text().strip()})
        self._chars.assignments[name] = {"present": present, "oneoffs": oneoffs}
        self.cast_changed.emit(name)

    # ------------------------------------------------------------------
    def reject(self):
        self._flush_caption()
        self._flush_sidecars()
        super().reject()

    def accept(self):
        self._flush_caption()
        self._flush_sidecars()
        super().accept()
