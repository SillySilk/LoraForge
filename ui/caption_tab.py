"""Caption tab ("The Scribe"): caption one image, no training.

A standalone tool, not a per-run control, so it doesn't break the Home-owns-controls
rule: nothing here also exists on Home. The image is copied into a private temp folder
and the normal CaptionRunner chain runs there, so the image's own folder is untouched
until the user presses Save.
"""
import json
import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QSettings, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout, QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.plain_log import PlainLog
from core import caption_policy as cp
from core import forge_api
from core.caption_rules import parse_rules
from core.caption_runner import CaptionJob, CaptionRunner, chain_for_style
from core.describe_models import read_describe_defaults
from ui.box_view import draft_marks, draw_marks
from ui.cast_picker import CastPickerDialog
from core.moss_layout import UNPLACED, reference_data_url, validate_draft
from core.moss_layout_process import (MossLayoutProcess, layout_model_problem,
                                      layout_model_warning)
from core.settings import SETTINGS_APP, SETTINGS_ORG, AppSettings
from core.tagger import TAGGER_MODELS, read_tagger_defaults

LAYOUT_STYLE = "moss-layout"   # Caption tab only; not a core.models caption style
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
_STYLE_LABELS = [("Prose + tags", "prose+tags"), ("Prose only", "prose"), ("Tags only", "tags"),
                 ("MOSS Layout (JSON)", LAYOUT_STYLE)]
# The "Leave out" boxes shown instead of Name in MOSS Layout mode (core.moss_layout.OMIT_KEYS).
# Not saved: they start unchecked every time (maintainer decision 2026-12-13).
_OMIT_LABELS = [("style", "Style"), ("color", "Color"), ("lighting", "Lighting"),
                ("background", "Background"), ("text", "Text"),
                ("characters", "Physical features")]
_KEY_DIR = "caption_tab/last_dir"
_KEY_STYLE = "caption_tab/style"
# Saved, unlike Leave out: it is a way of working being tried out, not a per-picture choice.
_KEY_THINK = "caption_tab/think_find"
_KEY_CANVAS = "caption_tab/canvas"
_KEY_WHO = "caption_tab/who_is_who"
_KEY_CAST_FILE = "caption_tab/cast_file"
# The Canvas choice in MOSS Layout mode: Auto asks the model first (core.moss_layout.layout_for).
_CANVAS_CHOICES = (("Auto", "auto"), ("Single", "single"), ("Panels", "multi_panel"),
                   ("Collage", "collage"))
_KEY_KEEP_LORA = "caption_tab/keep_lora"
_KEY_KEEP_CHARACTERS = "caption_tab/keep_characters"


def is_image(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def browse_start(saved: str) -> str:
    """The remembered folder, or its nearest parent still on disk when it was moved."""
    p = Path(saved) if saved else None
    while p is not None and not p.is_dir():
        p = p.parent if p.parent != p else None
    return str(p) if p is not None else ""


def stage_image(image_path: str) -> str:
    """Copy the image into a fresh temp folder; return that folder."""
    folder = tempfile.mkdtemp(prefix="af_caption_")
    shutil.copy2(image_path, Path(folder) / Path(image_path).name)
    return folder


def layout_result_path(image: str) -> Path:
    """Where an image's MOSS Layout draft lives: <stem>.layout.json beside it."""
    return Path(image).with_suffix(".layout.json")


def check_layout_text(text: str):
    """(draft, "") when the text is a layout the extension will load, else (None, reason)."""
    try:
        draft = json.loads(text)
    except ValueError as e:
        return None, f"the layout is not valid JSON ({e})"
    problem = validate_draft(draft)
    return (None, problem) if problem else (draft, "")


def text_boxes(draft: dict) -> list:
    """The words of a layout's text boxes."""
    return sorted(i["text"] for i in draft["items"] if i["label"] == "text")


def recheck_summary(before: list, after: list) -> str:
    if before == after:
        return "Text rechecked: nothing to change." if after else "Text rechecked: no text found."
    return f"Text rechecked: {len(after)} text box(es), was {len(before)}. Check them, then Save or Send."


def read_result(folder: str, image_name: str) -> str:
    txt = Path(folder) / Path(image_name).with_suffix(".txt").name
    try:
        return txt.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class DropZone(QLabel):
    """Image preview that takes a dropped image file, or a paste after a click."""
    image_dropped = Signal(str)
    paste_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 300)
        self.setObjectName("drop_area")
        self.setFocusPolicy(Qt.ClickFocus)   # click it, then Ctrl+V pastes
        self.setText("Drop an image here,\nclick and paste (Ctrl+V),\nor use Browse…")
        self._pm = QPixmap()
        self._marks = []

    def show_image(self, path: str):
        self._pm, self._marks = QPixmap(path), []
        self._rescale()

    def show_boxes(self, marks: list):
        """Draw a layout's boxes on the picture (ui.box_view.draft_marks)."""
        if marks != self._marks:
            self._marks = marks
            self._rescale()

    def _rescale(self):
        if self._pm.isNull():
            return
        view = self._pm.scaled(self.size() * 0.96, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(draw_marks(view, self._marks) if self._marks else view)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.Paste):
            self.paste_requested.emit()
            return
        super().keyPressEvent(e)

    def contextMenuEvent(self, e):
        menu = QMenu(self)
        menu.addAction("Paste image", self.paste_requested.emit)
        menu.exec(e.globalPos())

    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if urls and urls[0].isLocalFile() and is_image(urls[0].toLocalFile()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        path = e.mimeData().urls()[0].toLocalFile()
        if is_image(path):
            self.image_dropped.emit(path)


class CaptionTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._sdscripts_path = ""
        self._image = ""
        self._pasted = False      # True while the image came from the clipboard
        self._paste_dir = ""      # private temp folder holding a pasted image
        self._work_dir = ""
        self._gpu_busy_check = lambda: None
        self._runner = CaptionRunner(self)
        self._runner.log_line.connect(self._on_log)
        self._runner.finished.connect(self._on_finished)
        self._layout = MossLayoutProcess(self)
        self._layout.log_line.connect(self._on_log)
        self._layout.finished.connect(self._on_layout_finished)
        self._layout.pick_needed.connect(self._on_pick_needed)
        self._layout_out = ""
        self._unplaced = 0         # text the model read but could not place, this run
        self._recheck_was = None   # text boxes before a running recheck; None = not rechecking
        self._build_ui()

    # ---- public -----------------------------------------------------------

    def set_sdscripts_path(self, path: str):
        self._sdscripts_path = path or ""

    def set_gpu_busy_check(self, fn):
        """Injected by MainWindow: reason the GPU is busy elsewhere, or None."""
        self._gpu_busy_check = fn

    def is_busy(self) -> bool:
        return self._runner.is_running() or self._layout.is_running()

    def _is_layout(self) -> bool:
        return self._style.currentData() == LAYOUT_STYLE

    def _result_path(self, image: str) -> Path:
        return layout_result_path(image) if self._is_layout() else Path(image).with_suffix(".txt")

    def load_image(self, path: str, pasted: bool = False):
        if self.is_busy() or not is_image(path) or not Path(path).is_file():
            return
        if not pasted:
            self._drop_paste_dir()
        self._image = path
        self._pasted = pasted
        self._drop.show_image(path)
        self._path_label.setText(
            "Pasted image — Save asks where to keep it." if pasted else path)
        self._sync_style_ui()
        if not pasted:
            QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(_KEY_DIR, str(Path(path).parent))
        existing = self._result_path(path)
        self._result.setPlainText(
            existing.read_text(encoding="utf-8", errors="replace").strip()
            if existing.is_file() else "")
        self._status.setText("Existing caption loaded." if existing.is_file() else "")
        self._refresh_buttons()

    def paste_from_clipboard(self, mime=None):
        """Load a copied image file, or raw image data (a screenshot, "Copy image")."""
        if self.is_busy():
            return
        mime = mime or QGuiApplication.clipboard().mimeData()
        for url in (mime.urls() if mime.hasUrls() else []):
            if url.isLocalFile() and is_image(url.toLocalFile()):
                self.load_image(url.toLocalFile())
                return
        image = mime.imageData() if mime.hasImage() else None
        if image is None or image.isNull():
            self._status.setText("The clipboard has no image to paste.")
            return
        self._drop_paste_dir()
        self._paste_dir = tempfile.mkdtemp(prefix="af_paste_")
        path = str(Path(self._paste_dir) / "pasted.png")
        if not image.save(path, "PNG"):
            self._status.setText("Could not read the pasted image.")
            self._drop_paste_dir()
            return
        self.load_image(path, pasted=True)

    def _drop_paste_dir(self):
        if self._paste_dir:
            shutil.rmtree(self._paste_dir, ignore_errors=True)
            self._paste_dir = ""

    # ---- UI -----------------------------------------------------------------

    def _build_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(16)

        left = QVBoxLayout()
        self._drop = DropZone()
        self._drop.image_dropped.connect(self.load_image)
        self._drop.paste_requested.connect(lambda: self.paste_from_clipboard())
        left.addWidget(self._drop, 1)
        row = QHBoxLayout()
        browse = QPushButton("Browse…")
        browse.setObjectName("af_btn_ghost")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        self._path_label = QLabel("")
        self._path_label.setObjectName("af_eyebrow_mute")
        self._path_label.setWordWrap(True)
        row.addWidget(self._path_label, 1)
        left.addLayout(row)
        layout.addLayout(left, 1)

        right = QVBoxLayout()
        note = QLabel("Uses the tagger and describe model chosen in Setup. "
                      "Nothing is written next to the image until you press Save.")
        note.setObjectName("af_eyebrow_mute")
        note.setWordWrap(True)
        right.addWidget(note)

        opts = QHBoxLayout()
        opts.addWidget(QLabel("Style"))
        self._style = QComboBox()
        for label, key in _STYLE_LABELS:
            self._style.addItem(label, key)
        saved = QSettings(SETTINGS_ORG, SETTINGS_APP).value(_KEY_STYLE, "prose+tags")
        self._style.setCurrentIndex(max(0, self._style.findData(saved)))
        self._style.currentIndexChanged.connect(
            lambda: QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(
                _KEY_STYLE, self._style.currentData()))
        self._style.currentIndexChanged.connect(lambda: self._on_style_changed())
        opts.addWidget(self._style)
        opts.addSpacing(12)
        self._name_label = QLabel("Name")
        opts.addWidget(self._name_label)
        self._name = QLineEdit()
        self._name.setPlaceholderText("optional — what the caption calls the subject")
        opts.addWidget(self._name, 1)
        right.addLayout(opts)

        self._omit_row = QWidget()
        layout_opts = QVBoxLayout(self._omit_row)
        layout_opts.setContentsMargins(0, 0, 0, 0)
        omit_layout = QGridLayout()
        find_layout = QHBoxLayout()
        layout_opts.addLayout(omit_layout)
        layout_opts.addLayout(find_layout)
        omit_layout.addWidget(QLabel("Leave out"), 0, 0)
        self._omit_boxes = {}
        for key, label in _OMIT_LABELS:
            box = QCheckBox(label)
            box.setToolTip(f"Make the layout without any {label.lower()}" if key != "characters"
                           else "Characters keep their pose, actions and clothing but lose hair, "
                                "skin, eyes, face, build and age; boxes read Character 1, "
                                "Character 2… (left to right) for a preset's initials")
            self._omit_boxes[key] = box
            n = len(self._omit_boxes) - 1
            omit_layout.addWidget(box, n // 3, 1 + n % 3)
        omit_layout.setColumnStretch(4, 1)
        omit_layout.setHorizontalSpacing(16)
        self._think_find = QCheckBox("Think while finding boxes")
        self._think_find.setToolTip("The model first notes every character and piece of text, "
                                    "then places the boxes. Helps on busy pictures; a little slower.")
        self._think_find.setChecked(QSettings(SETTINGS_ORG, SETTINGS_APP).value(
            _KEY_THINK, False, type=bool))
        self._think_find.toggled.connect(
            lambda on: QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(_KEY_THINK, on))
        find_layout.addWidget(QLabel("Canvas"))
        self._canvas = QComboBox()
        for label, key in _CANVAS_CHOICES:
            self._canvas.addItem(label, key)
        self._canvas.setToolTip("Auto: the model first says whether this is a single scene, a "
                                "multi-panel comic page or a collage. Pick one to skip that check.")
        saved_canvas = self._canvas.findData(QSettings(SETTINGS_ORG, SETTINGS_APP).value(
            _KEY_CANVAS, "auto"))
        self._canvas.setCurrentIndex(max(0, saved_canvas))
        self._canvas.currentIndexChanged.connect(
            lambda: QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(
                _KEY_CANVAS, self._canvas.currentData()))
        find_layout.addWidget(self._canvas)
        find_layout.addSpacing(12)
        find_layout.addWidget(self._think_find)
        find_layout.addSpacing(12)
        self._who = self._switch(
            "Who's who", _KEY_WHO,
            "Stop once the characters are found, to pick who each one is from Forge's character "
            "sets. Off: everyone is described from the picture")
        find_layout.addWidget(self._who)
        find_layout.addStretch()
        right.addWidget(self._omit_row)

        run_row = QHBoxLayout()
        self._run_btn = QPushButton("Caption")
        self._run_btn.setObjectName("btn_start")
        self._run_btn.clicked.connect(self._start)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setObjectName("btn_stop")
        self._stop_btn.clicked.connect(self._stop)
        self._recheck_btn = QPushButton("Recheck text")
        self._recheck_btn.setObjectName("af_btn_ghost")
        self._recheck_btn.setToolTip("Look at the picture again for writing only, close up, and "
                                     "fix the layout's text boxes. Everything else stays as it is.")
        self._recheck_btn.clicked.connect(self._recheck_text)
        run_row.addWidget(self._run_btn)
        run_row.addWidget(self._recheck_btn)
        run_row.addWidget(self._stop_btn)
        self._status = QLabel("")
        self._status.setObjectName("af_eyebrow_mute")
        run_row.addWidget(self._status, 1)
        right.addLayout(run_row)

        self._result = QPlainTextEdit()
        self._result.setPlaceholderText("The caption appears here. You can edit it.")
        self._result.textChanged.connect(self._refresh_buttons)
        self._result.textChanged.connect(self._draw_boxes)
        right.addWidget(self._result, 1)

        out_row = QHBoxLayout()
        self._copy_btn = QPushButton("Copy")
        self._copy_btn.setObjectName("af_btn_ghost")
        self._copy_btn.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self._result.toPlainText()))
        self._save_btn = QPushButton("Save .txt next to image")
        self._save_btn.setObjectName("af_btn_ghost")
        self._save_btn.clicked.connect(self._save)
        out_row.addWidget(self._copy_btn)
        out_row.addWidget(self._save_btn)
        self._send_btn = QPushButton("Send to MOSS Layout")
        self._send_btn.setObjectName("af_btn_ghost")
        self._send_btn.setToolTip("Open this layout, with the picture under it, in the "
                                  "MOSS Layout tab of the running Forge")
        self._send_btn.clicked.connect(self._send)
        out_row.addWidget(self._send_btn)
        self._keep_lora = self._switch(
            "Keep LoRA", _KEY_KEEP_LORA,
            "Sending leaves the LoRA already loaded in MOSS Layout, and its trigger words, in place")
        self._keep_characters = self._switch(
            "Keep characters", _KEY_KEEP_CHARACTERS,
            "Sending leaves the characters already loaded in MOSS Layout, and their boxes, in place")
        out_row.addStretch()
        right.addLayout(out_row)
        keep_row = QHBoxLayout()
        keep_row.setSpacing(16)
        keep_row.addWidget(self._keep_lora)
        keep_row.addWidget(self._keep_characters)
        keep_row.addStretch()
        right.addLayout(keep_row)

        self._log = PlainLog()
        self._log.setFixedHeight(120)
        right.addWidget(self._log)
        layout.addLayout(right, 1)
        self._sync_style_ui()

    def _on_style_changed(self):
        """Show the chosen style's own file, so Save never writes one style's result
        into another's file (a layout into the training .txt)."""
        self._sync_style_ui()
        if not self._image:
            return
        existing = self._result_path(self._image)
        self._result.setPlainText(
            existing.read_text(encoding="utf-8", errors="replace").strip()
            if existing.is_file() else "")
        self._status.setText("")

    def _sync_style_ui(self):
        """Save's wording follows the style: a layout saves .layout.json, not .txt."""
        layout_mode = self._is_layout()
        self._omit_row.setVisible(layout_mode)
        self._name_label.setVisible(not layout_mode)
        self._name.setVisible(not layout_mode)
        ext = ".layout.json" if layout_mode else ".txt"
        self._save_btn.setText(f"Save image + {ext}…" if self._pasted
                               else f"Save {ext} next to image")
        self._refresh_buttons()

    def _draw_boxes(self):
        """The picture shows the boxes of the layout in the text field, edits included."""
        draft = check_layout_text(self._result.toPlainText())[0] if self._is_layout() else None
        self._drop.show_boxes(draft_marks(draft) if draft else [])

    def _switch(self, label: str, key: str, tip: str) -> QCheckBox:
        """A remembered on/off switch, off until first ticked."""
        box = QCheckBox(label)
        box.setToolTip(tip)
        box.setChecked(QSettings(SETTINGS_ORG, SETTINGS_APP).value(key, False, type=bool))
        box.toggled.connect(lambda on: QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(key, on))
        return box

    def _refresh_buttons(self):
        busy = self.is_busy()
        has_text = bool(self._result.toPlainText().strip())
        self._run_btn.setEnabled(bool(self._image) and not busy)
        self._stop_btn.setEnabled(busy)
        self._copy_btn.setEnabled(has_text)
        self._save_btn.setEnabled(has_text and bool(self._image) and not busy)
        self._style.setEnabled(not busy)
        self._omit_row.setEnabled(not busy)
        self._recheck_btn.setEnabled(has_text and bool(self._image) and not busy)
        self._result.setReadOnly(busy and self._recheck_was is not None)  # edits would be lost
        for w in (self._recheck_btn, self._send_btn, self._keep_lora, self._keep_characters):
            w.setVisible(self._is_layout())
        self._send_btn.setEnabled(has_text and bool(self._image) and not busy)

    # ---- actions ------------------------------------------------------------

    def _browse(self):
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an image", browse_start(settings.value(_KEY_DIR, "")),
            "Images (" + " ".join(f"*{e}" for e in IMAGE_EXTS) + ")")
        if path:
            settings.setValue(_KEY_DIR, str(Path(path).parent))
            self.load_image(path)

    def _can_start(self) -> bool:
        if not self._image or self.is_busy():
            return False
        reason = self._gpu_busy_check()
        if reason:
            self._status.setText(f"Can't start: {reason}.")
            return False
        if not self._sdscripts_path:
            self._status.setText("Set the sd-scripts path in Setup first.")
            return False
        return True

    def _recheck_text(self):
        draft, problem = check_layout_text(self._result.toPlainText().strip())
        if draft is None:
            self._status.setText(f"Can't recheck: {problem}")
        elif self._can_start():
            self._start_layout(recheck=draft)

    def _start(self):
        if not self._can_start():
            return
        if self._is_layout():
            self._start_layout()
            return
        model_index, threshold, _ = read_tagger_defaults()
        _label, tagger_id, use_onnx = TAGGER_MODELS[model_index]
        describe_id, describe_cache, _ = read_describe_defaults()
        style = self._style.currentData()
        self._work_dir = stage_image(self._image)
        job = CaptionJob(
            dataset_folder=self._work_dir,
            sdscripts_path=self._sdscripts_path,
            trigger=self._name.text().strip(),
            chain=chain_for_style(style),
            policy=cp.OVERWRITE,
            tagger_model_id=tagger_id,
            tagger_threshold=threshold,
            tagger_use_onnx=use_onnx,
            describe_model_id=describe_id,
            describe_cache_dir=describe_cache or "",
            caption_rules=parse_rules(AppSettings().get("caption_rules_json")),
            caption_style=style,
        )
        self._log.clear()
        self._status.setText("Captioning… (the first run loads the models)")
        if not self._runner.start(job):
            self._status.setText("Could not start captioning.")
            self._cleanup()
        self._refresh_buttons()

    def _start_layout(self, recheck: dict = None):
        """Make a layout, or with `recheck` check that layout's text again."""
        describe_id, describe_cache, _ = read_describe_defaults()
        problem = layout_model_problem(describe_id)
        if problem:
            self._status.setText(f"Can't start: {problem}")
            return
        self._log.clear()
        self._unplaced = 0
        warning = layout_model_warning(describe_id)
        if warning:
            self._log.append(f"[Layout] {warning}")
        self._work_dir = stage_image(self._image)
        staged = str(Path(self._work_dir) / Path(self._image).name)
        self._layout_out = str(layout_result_path(staged))
        current = ""
        self._recheck_was = None
        if recheck:
            current = str(Path(self._work_dir) / "recheck.json")
            Path(current).write_text(json.dumps(recheck, ensure_ascii=False), encoding="utf-8")
            self._recheck_was = text_boxes(recheck)
        self._status.setText("Rechecking the text…" if recheck else
                             "Making the layout… (the first run loads the model)")
        self._layout.start(self._sdscripts_path, staged, self._layout_out,
                           model_id=describe_id, cache_dir=describe_cache or "",
                           omit={k for k, b in self._omit_boxes.items() if b.isChecked()},
                           think_find=self._think_find.isChecked(), recheck=current,
                           canvas=self._canvas.currentData())
        self._refresh_buttons()

    def _stop(self):
        self._runner.stop()
        self._layout.stop()

    def _on_layout_finished(self, ok: bool):
        text = ""
        if ok:
            try:
                text = Path(self._layout_out).read_text(encoding="utf-8").strip()
            except OSError:
                text = ""
        if text:
            self._result.setPlainText(text)
            self._status.setText("Done. Edit it, then Save or Send." if self._recheck_was is None
                                 else recheck_summary(self._recheck_was, text_boxes(json.loads(text))))
            if self._unplaced:
                self._status.setText(f"{self._status.text()} {self._unplaced} piece(s) of text could "
                                     f"not be placed — see the log.")
        else:
            self._status.setText("The layout stopped or failed — see the log." if self._recheck_was is None
                                 else "The recheck stopped or failed; the layout is unchanged. See the log.")
        self._layout_out = ""
        self._recheck_was = None
        self._cleanup()
        self._refresh_buttons()

    def _on_pick_needed(self, path: str):
        """The layout waits at Who's who: show the found characters, then let it go on.
        With the switch off nobody is named, and Forge isn't asked for its character sets."""
        if not self._who.isChecked():
            self._layout.answer({})
            return
        try:
            found = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._log.append("[Layout] could not read the found characters; everyone is Unknown.")
            self._layout.answer({})
            return
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        was = self._status.text()
        self._status.setText("Waiting for Who's who…")
        dlg = CastPickerDialog(self._image, found, AppSettings().get("forge_api_url"),
                               settings.value(_KEY_CAST_FILE, ""), self)
        if dlg.exec() == QDialog.Accepted:
            if dlg.chosen_file():
                settings.setValue(_KEY_CAST_FILE, dlg.chosen_file())
            self._layout.answer(dlg.picks())
            self._status.setText(was)
        else:
            self._layout.answer(None)
            self._status.setText("Stopping…")

    def _on_log(self, line: str):
        self._unplaced += UNPLACED in line
        self._log.append(line)

    def _on_finished(self, ok: bool):
        text = read_result(self._work_dir, self._image) if ok else ""
        if text:
            self._result.setPlainText(text)
            self._status.setText("Done. Edit it, then Copy or Save.")
        else:
            self._status.setText("Captioning stopped or failed — see the log.")
        self._cleanup()
        self._refresh_buttons()

    def _save(self):
        content = self._result.toPlainText().strip()
        if self._is_layout():
            draft, problem = check_layout_text(content)
            if draft is None:
                self._status.setText(f"Can't save: {problem}")
                return
            content = json.dumps(draft, indent=2, ensure_ascii=False)
        if self._pasted and not self._keep_pasted_image():
            return
        txt = self._result_path(self._image)
        try:
            txt.write_text(content + "\n", encoding="utf-8")
        except OSError as e:
            self._status.setText(f"Save failed: {e}")
            return
        self._status.setText(f"Saved {txt.name}.")

    def _send(self):
        draft, problem = check_layout_text(self._result.toPlainText().strip())
        if draft is None:
            self._status.setText(f"Can't send: {problem}")
            return
        try:
            image = reference_data_url(self._image, draft["width"], draft["height"])
        except OSError as e:
            self._status.setText(f"Can't send: the picture could not be read ({e})")
            return
        url = AppSettings().get("forge_api_url")
        self._status.setText("Sending to Forge…")
        error = forge_api.send_layout(url, draft, Path(self._image).stem, image,
                                      keep_lora=self._keep_lora.isChecked(),
                                      keep_characters=self._keep_characters.isChecked())
        self._status.setText(error or "Sent to MOSS Layout in Forge.")

    def _keep_pasted_image(self) -> bool:
        """Ask where the pasted image goes and copy it there; False when cancelled."""
        start = browse_start(QSettings(SETTINGS_ORG, SETTINGS_APP).value(_KEY_DIR, ""))
        dest, _ = QFileDialog.getSaveFileName(
            self, "Save the pasted image", str(Path(start or ".") / "pasted.png"),
            "PNG image (*.png)")
        if not dest:
            return False
        dest = str(Path(dest).with_suffix(".png"))
        try:
            shutil.copy2(self._image, dest)
        except OSError as e:
            self._status.setText(f"Save failed: {e}")
            return False
        text = self._result.toPlainText()
        self.load_image(dest)              # from here on it's an ordinary image on disk
        self._result.setPlainText(text)    # load_image would show an old .txt; keep the new one
        return True

    def _cleanup(self):
        if self._work_dir:
            shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = ""
