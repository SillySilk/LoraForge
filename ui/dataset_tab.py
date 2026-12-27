from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QSettings, QSize, QTimer, Signal
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.plain_log import PlainLog
from core import characters as characters_mod
from core import caption_policy as cp
from core import named_captions
from core import recent_folders
from core import whos_who
from core.caption_progress import parse_progress
from core.caption_rules import parse_rules
from core.caption_runner import CaptionJob, CaptionRunner
from core.dataset_manager import (
    NL_EXT, SUPPORTED_EXTENSIONS, TAGS_EXT, apply_prefix, combine_all, read_sidecar, save_caption,
    scan_folder,
)
from core.tagger import TaggerProcess, TAGGER_MODELS, read_tagger_defaults
from core.joycaption import JoyCaptionProcess
from core.moss_layout_process import MossNamesProcess, layout_model_problem
from core.describe_models import read_describe_defaults
from core.settings import SETTINGS_ORG, SETTINGS_APP, AppSettings
from ui.image_editor import ImageEditorDialog
from utils.styles import DEEP, INK, OFF, PEACH, TEAL, icon

THUMB_SIZE = 220
GRID_COLS = 4
WORKFLOW_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

PROCESS_STEPS = ["tag", "describe", "combine"]
STEP_NAMES = {"tag": "Tag", "describe": "Describe", "combine": "Combine", "layout": "Boxes"}
# CaptionRunner.tick's phase string (see core/caption_progress.py::_PHASES) back to the
# step key phase_text() expects.
_PHASE_TO_STEP = {v: k for k, v in STEP_NAMES.items()}


def phase_text(step_key: str, chain=None) -> str:
    """Status-line text for a step during a Process run, e.g. 'Step 2/4 · Describe…'.

    Numbers against the actual chain so a run reads 'Step 3/3 · Combine…'.
    Falls back to the full PROCESS_STEPS when no chain is supplied.
    """
    chain = chain if chain else PROCESS_STEPS
    idx = chain.index(step_key)
    return f"Step {idx + 1}/{len(chain)} · {STEP_NAMES[step_key]}…"


def conflict_text(state) -> str:
    """The warning line for a folder that already holds captions. Pure — no Qt.

    `state.foreign` sharpens the wording only when it is non-zero: when every
    existing caption is LoRA Forge's own work (foreign == 0), "not written by
    LoRA Forge" would be alarmist and wrong.
    """
    n = len(state.captioned)
    todo = len(state.partial) + len(state.untouched)
    lead = f"⚠ {n} image{'s' if n != 1 else ''} already have captions"
    if state.foreign:
        lead += f" — {state.foreign} of them were not written by LoRA Forge"
    return f"{lead}.\nRunning will overwrite them. Keeping them will caption {todo} instead."


class CaptionEdit(QTextEdit):
    """QTextEdit with a debounced save signal."""

    caption_changed = Signal(str, str)  # (txt_path, new_text)

    def __init__(self, txt_path: str, parent=None):
        super().__init__(parent)
        self._txt_path = txt_path
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._do_save)
        self.textChanged.connect(self._on_text_changed)

    def _on_text_changed(self):
        self._timer.start()

    def _do_save(self):
        text = self.toPlainText()
        self.caption_changed.emit(self._txt_path, text)


class ImageCard(QWidget):
    """A single image card: thumbnail + filename + caption editor."""

    image_deleted = Signal(str)  # emits image_path when deleted
    cast_clicked = Signal(str)   # emits image_path when the Cast button is clicked
    opened = Signal(str)         # emits image_path when the thumbnail is clicked

    _STATUS_COLOR = {"done": TEAL, "partial": PEACH, "bare": OFF}
    _STATUS_TIP = {"done": "Captioned", "partial": "Partial — needs Combine", "bare": "No caption yet"}

    def __init__(self, image_path: str, txt_path: str, caption: str, cast_count: int = 0,
                 status: str = "bare", parent=None):
        super().__init__(parent)
        self.setObjectName("image_card")
        self._image_path = image_path
        self._txt_path = txt_path
        self._status = status
        self._setup_ui(caption, cast_count)

    def mousePressEvent(self, event):
        # Clicks on the thumbnail / filename / empty card area open the modal editor;
        # clicks on the caption box and buttons are consumed by those child widgets.
        if event.button() == Qt.LeftButton:
            self.opened.emit(self._image_path)
        super().mousePressEvent(event)

    def _setup_ui(self, caption: str, cast_count: int = 0):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Thumbnail with a status dot (top-left) + cast pill (bottom-left) overlaid.
        self._thumb_label = QLabel()
        self._thumb_label.setObjectName("image_thumb")
        self._thumb_label.setFixedSize(THUMB_SIZE, THUMB_SIZE)
        self._thumb_label.setAlignment(Qt.AlignCenter)
        self._thumb_label.setScaledContents(False)
        self._thumb_label.setCursor(Qt.PointingHandCursor)
        self._thumb_label.setToolTip("Click to open the caption editor")
        self._load_thumbnail()

        self._status_dot = QLabel(self._thumb_label)
        self._status_dot.setFixedSize(14, 14)
        self._status_dot.move(7, 7)
        self._apply_status_dot()

        self._cast_btn = QPushButton(self._cast_label(cast_count), self._thumb_label)
        self._cast_btn.setObjectName("btn_cast_pill")
        self._cast_btn.setToolTip("Assign which characters appear in this image")
        self._cast_btn.setCursor(Qt.PointingHandCursor)
        self._cast_btn.adjustSize()
        self._cast_btn.move(7, THUMB_SIZE - self._cast_btn.height() - 7)
        self._cast_btn.clicked.connect(lambda: self.cast_clicked.emit(self._image_path))

        # Trash can rides the thumbnail's top-right corner — always visible (the old
        # spot beside the filename was easy to miss; deleting a double must be one
        # obvious click). Drawn icon, not an emoji: none of the app's font stacks
        # (Segoe UI / Malgun Gothic / Segoe UI Symbol) carry that glyph, so Qt rendered
        # a plain tofu square instead of a can.
        self._delete_btn = QPushButton("", self._thumb_label)
        self._delete_btn.setIcon(icon("trash"))
        self._delete_btn.setObjectName("thumb_delete")
        self._delete_btn.setIconSize(QSize(18, 18))
        self._delete_btn.setFixedSize(30, 30)
        self._delete_btn.setToolTip("Delete this image and its caption files")
        self._delete_btn.setCursor(Qt.PointingHandCursor)
        self._delete_btn.move(THUMB_SIZE - 30 - 7, 7)
        self._delete_btn.clicked.connect(self._on_delete_clicked)

        # "Double" badge (bottom-right) — shown when another file shares this
        # stem; the pair silently shares one caption file. Hidden by default.
        self._dup_badge = QLabel("Double", self._thumb_label)
        self._dup_badge.setStyleSheet(
            f"background-color: {PEACH}; color: {INK}; border-radius: 6px; padding: 2px 8px;"
            " font-size: 14px; font-weight: 700;")
        self._dup_badge.adjustSize()
        self._dup_badge.move(THUMB_SIZE - self._dup_badge.width() - 7,
                             THUMB_SIZE - self._dup_badge.height() - 7)
        self._dup_badge.hide()

        layout.addWidget(self._thumb_label, alignment=Qt.AlignHCenter)

        # Filename (the trash can moved onto the thumbnail's top-right corner).
        filename = Path(self._image_path).name
        name_label = QLabel(filename)
        name_label.setObjectName("image_filename")
        name_label.setToolTip(filename)
        fm = name_label.fontMetrics()
        name_label.setText(fm.elidedText(filename, Qt.ElideMiddle, THUMB_SIZE - 6))
        layout.addWidget(name_label)

        # Read-only 2-line caption preview — editing happens in the editor modal (click).
        self._caption_preview = QLabel()
        self._caption_preview.setObjectName("image_caption_preview")
        self._caption_preview.setWordWrap(True)
        self._caption_preview.setFixedWidth(THUMB_SIZE)
        self._caption_preview.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._caption_preview.setFixedHeight(36)
        self._caption_preview.setCursor(Qt.PointingHandCursor)
        self._set_preview_text(caption)
        layout.addWidget(self._caption_preview)

        self.setFixedWidth(THUMB_SIZE + 20)

    def _apply_status_dot(self):
        color = self._STATUS_COLOR.get(self._status, OFF)
        self._status_dot.setStyleSheet(
            f"background: {color}; border: 2px solid {INK}; border-radius: 7px;")
        self._status_dot.setToolTip(self._STATUS_TIP.get(self._status, ""))

    def matches(self, query: str, mode: str) -> bool:
        """Filter predicate for the Dataset search + segmented (all/captioned/needs) control."""
        if mode == "captioned" and self._status != "done":
            return False
        if mode == "needs" and self._status == "done":
            return False
        if query:
            hay = (self.filename + " " + (self._caption_text or "")).lower()
            if query.lower() not in hay:
                return False
        return True

    def _set_preview_text(self, caption: str):
        self._caption_text = caption or ""
        text = (caption or "").strip()
        if text:
            self._caption_preview.setText(text)
            self._caption_preview.setProperty("empty", "false")
        else:
            self._caption_preview.setText("No caption yet")
            self._caption_preview.setProperty("empty", "true")
        self._caption_preview.style().unpolish(self._caption_preview)
        self._caption_preview.style().polish(self._caption_preview)

    def set_status(self, status: str):
        self._status = status
        self._apply_status_dot()

    @staticmethod
    def _cast_label(n: int) -> str:
        return f"Cast ({n})" if n else "Cast"

    def set_cast_count(self, n: int):
        self._cast_btn.setText(self._cast_label(n))

    def mark_duplicate(self, other_names: list):
        """Show/hide the Double badge. `other_names` = images sharing this stem."""
        if other_names:
            self._dup_badge.setToolTip(
                "Same name as " + ", ".join(other_names) + " — these files share ONE "
                "caption (.txt), so this picture trains at double exposure. "
                "Keep one and delete the rest.")
            self._dup_badge.show()
        else:
            self._dup_badge.hide()

    def _load_thumbnail(self):
        try:
            from PIL import Image
            import io

            img = Image.open(self._image_path)
            img.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)

            # Pad to exact THUMB_SIZE x THUMB_SIZE with dark background
            padded = Image.new("RGB", (THUMB_SIZE, THUMB_SIZE), DEEP)
            offset_x = (THUMB_SIZE - img.width) // 2
            offset_y = (THUMB_SIZE - img.height) // 2
            if img.mode == "RGBA":
                padded.paste(img, (offset_x, offset_y), img)
            else:
                padded.paste(img.convert("RGB"), (offset_x, offset_y))

            buf = io.BytesIO()
            padded.save(buf, format="PNG")
            buf.seek(0)

            qimg = QImage.fromData(buf.read())
            pixmap = QPixmap.fromImage(qimg)
            self._thumb_label.setPixmap(pixmap)
        except Exception:
            self._thumb_label.setText("No preview")

    def _on_delete_clicked(self):
        """Emit signal to request deletion of this image."""
        self.image_deleted.emit(self._image_path)

    def show_draft(self, text: str):
        """Tags or a description written mid-run, shown before Combine turns them into
        the training .txt, so a bad caption is caught while Stop can still save the rest."""
        if (text or "").strip():
            self._set_preview_text(text)
            self.set_status("partial")

    @property
    def image_path(self) -> str:
        return self._image_path

    def refresh_caption(self, caption: str):
        """Update the read-only preview after an edit in the modal (or the refresh timer)."""
        self._set_preview_text(caption)
        if (caption or "").strip():
            self.set_status("done")

    def set_processing(self, on: bool):
        """Amber border while this image is the one being captioned."""
        self.setProperty("processing", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    @property
    def filename(self) -> str:
        return Path(self._image_path).name

    @property
    def txt_path(self) -> str:
        return self._txt_path

    @property
    def caption_text(self) -> str:
        return self._caption_text or ""


class DatasetTab(QWidget):
    pictures_removed = Signal(str, int)  # (folder_path, images left): the box step binned some
    dataset_loaded = Signal(str, int)  # (folder_path, image_count)
    characters_changed = Signal()      # per-image cast/chat edited here -> Characters tab resync
    open_characters_requested = Signal()  # "name characters" prompt -> jump to Characters tab
    caption_finished = Signal()        # caption step status changed -> refresh progress rail
    caption_tick = Signal(str, int, int)  # (phase, done, total) per-image tick -> Home's stage chips
    caption_stage_started = Signal(str)   # step key launching, before its first tick -> Home's chip
    captions_built = Signal()         # a run from this tab's own button finished well
    auto_caption_finished = Signal(bool)  # headless Process chain ended (Home pipeline)
    caption_stage_done = Signal(str)   # "captioned" (passes done) / "processed" (combine done) -> project autosave
    captioning_active = Signal(bool)   # a caption run started/ended -> Home's Run/Stop pair

    def __init__(self, parent=None):
        super().__init__(parent)
        self._box_captions = False      # MOSS box captions (set_box_captions)
        self._resolution_of = lambda: 1024   # the run's, from the Train tab (MainWindow)
        self._editor = None             # the picture window, while it is open
        self._folder_path = ""
        self._sdscripts_path = ""
        self._image_data = []   # list of dicts from scan_folder
        self._cards = []        # list of ImageCard widgets
        self._cards_by_name = {}    # image basename -> ImageCard (for the processing highlight)
        self._processing_card = None
        self._tagger = TaggerProcess(self)
        self._tagger.log_line.connect(self._on_tagger_log)
        self._tagger.finished.connect(self._on_tagger_finished)
        self._joycaption = JoyCaptionProcess(self)
        self._joycaption.log_line.connect(self._on_tagger_log)
        self._joycaption.finished.connect(self._on_joycaption_finished)
        # Live caption feedback: track the running process + a refresh timer.
        self._active_caption_proc = None
        self._caption_stopped = False
        self._caption_timer = QTimer(self)
        self._caption_timer.setInterval(2000)
        self._caption_timer.timeout.connect(self._rebuild_txt_from_sidecars)
        self._characters = characters_mod.DatasetCharacters()
        # The tag -> describe -> combine chain is owned by CaptionRunner now
        # (shared headless with BatchRunner). This tab drives it and re-emits its signals;
        # the manual step buttons above still drive self._tagger/_joycaption directly.
        self._runner = CaptionRunner(self)
        self._runner.log_line.connect(self._on_runner_log)
        self._runner.tick.connect(self._on_runner_tick)
        self._runner.stage_started.connect(self._on_stage_started)
        self._runner.stage_done.connect(self._on_stage_done)
        self._runner.pictures_removed.connect(self._on_pictures_removed)
        self._runner.finished.connect(self._on_caption_finished)
        self._names = MossNamesProcess(self)      # the picture window's Rerun names
        self._names.log_line.connect(self._on_names_log)
        self._names.finished.connect(self._on_names_looked)
        self._names_path = ""     # the picture it is at work on, through to its description
        self._names_set = False   # it is going through the whole set (Check the names)
        self._auto_mode = False   # True while the Home pipeline runs the chain headless
        self._start_cancelled = False  # True when the user cancelled the conflict dialog
        self._active_chain = None  # job.chain of the in-flight runner run -> phase_text()
        # Injected by MainWindow so this tab can see the OTHER two GPU-owning surfaces
        # (Batch, Train) without importing them; defaults to a no-op so a standalone
        # DatasetTab() (every test in this file) keeps working.
        self._gpu_busy_check = lambda: None
        self._build_ui()

    def set_sdscripts_path(self, path: str):
        self._sdscripts_path = path

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def get_folder_path(self) -> str:
        return self._folder_path

    def get_image_count(self) -> int:
        return len(self._image_data)

    def get_trigger_word(self) -> str:
        return self._trigger_edit.text().strip()

    def set_subject_type(self, key: str):
        """The LoRA's subject (character / concept / style), mirrored from the Train
        tab. Only a character LoRA's descriptions call a person by name."""
        self._subject_type = (key or "character").lower()

    def _subject_now(self) -> str:
        return getattr(self, "_subject_type", "character")

    def get_prefix(self) -> str:
        return self._prefix_edit.text().strip()

    def set_prefix(self, prefix: str):
        """Quality prefix is edited on Home; keep this tab's (hidden) copy in sync."""
        self._prefix_edit.setText(prefix or "")

    def caption_stage_counts(self) -> tuple:
        """(tags, nl, txt, total) — per-stage sidecar counts for Home's pillar stage chips."""
        c = self._step_status_counts()
        return c["tags"], c["nl"], c["txt"], c["total"]

    def caption_controls(self) -> QWidget:
        """The caption control panel (Process + individual steps + stop + live progress).

        Built by this tab (so all engine wiring stays intact) but mounted onto the Home
        command center by MainWindow — Home is the single place to drive captioning.
        """
        return self._caption_side_panel

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_process_chain(self) -> list:
        """Steps the Run captioning / Home auto-pipeline runs, in order: the caption style's."""
        from core.caption_runner import chain_for_style
        chain = chain_for_style(self._caption_style_now())
        return ["layout"] + chain if self._box_captions else chain

    def set_box_captions(self, on: bool):
        """MOSS box captions, switched in Home's Who's who."""
        self._box_captions = bool(on)

    def _only_boxes_left(self, state) -> bool:
        """Every caption is written, and only boxes or renamed people are left to do:
        nothing to ask about."""
        return bool(self._box_captions and state.captioned and not state.partial
                    and not state.untouched and named_captions.work_left(self._folder_path))

    def set_caption_style(self, style: str):
        """Prose / Tags / Prose + tags, mirrored from Home (core.models.CAPTION_STYLES)."""
        from core.caption_runner import chain_for_style
        chain_for_style(style)                 # ValueError names an unknown style
        self._caption_style = style

    def _caption_style_now(self) -> str:
        return getattr(self, "_caption_style", "prose+tags")

    def _chain_arrow_text(self, chain=None) -> str:
        chain = chain if chain else self._build_process_chain()
        return " → ".join(STEP_NAMES[k] for k in chain)

    def _refresh_step_status(self):
        c = self._step_status_counts()
        total = c["total"]

        def fmt(n):
            return f"{n}/{total}" if (total and n) else "not run"
        self._step1_status.setText(fmt(c["tags"]))
        self._step2_status.setText(fmt(c["nl"]))
        self._step4_status.setText(fmt(c["txt"]))
        if hasattr(self, "_status_summary"):
            self._update_status_summary()
        self.caption_finished.emit()  # keep the global progress rail in sync

    def _maybe_prompt_name_characters(self):
        s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        enabled = s.value("prompt_name_characters", True, type=bool)
        has_roster = bool(characters_mod.load(self._folder_path).roster) if self._folder_path else False
        if not self._should_prompt_naming(has_roster, enabled):
            return
        box = QMessageBox(self)
        box.setWindowTitle("Name your characters?")
        box.setText(
            "Your filenames drive the captions. Name files as  NAME_SERIAL_CATEGORY  "
            "(e.g. Homer-Marge_004_Character; category = Character / Object / Style)."
            "\n\nOpen the validator to check and auto-format names."
        )
        open_btn = box.addButton("Validate names", QMessageBox.AcceptRole)
        box.addButton("Skip", QMessageBox.RejectRole)
        never_btn = box.addButton("Don't ask again", QMessageBox.DestructiveRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is open_btn:
            self._open_name_validator()
        elif clicked is never_btn:
            s.setValue("prompt_name_characters", False)

    def _open_name_validator(self):
        if not self._folder_path:
            QMessageBox.warning(self, "No Dataset", "Please load a dataset folder first.")
            return
        from ui.name_validate_view import NameValidateView
        dlg = NameValidateView(self._folder_path, self)
        dlg.characters_changed.connect(self._on_names_validated)
        dlg.exec()

    def _on_names_validated(self):
        self._load_characters()
        self._refresh_cast_badges()
        self.rebuild_captions_after_naming()
        self.characters_changed.emit()

    def rebuild_captions_after_naming(self):
        """Re-merge the .txt captions so freshly validated character names land in the prompt
        immediately (name leads the caption). Also used by the Characters tab's Fix-names path.
        No-op without a loaded folder."""
        if self._folder_path:
            self._rebuild_txt_from_sidecars()
            self._refresh_step_status()

    def _build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 8)
        main_layout.setSpacing(10)

        # ---- Toolbar: set name · status summary · Clear Captions ----
        # (Folder loading is a Home control; this is a preview tab.)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(12)
        self._set_name_label = QLabel("No set loaded")
        self._set_name_label.setObjectName("label_heading")
        toolbar.addWidget(self._set_name_label)
        self._status_summary = QLabel("")
        self._status_summary.setObjectName("label_field")
        toolbar.addWidget(self._status_summary)
        # kept for load_folder_path/_load_images plumbing (not shown in this layout)
        self._path_label = QLabel("No folder loaded")
        self._count_label = QLabel("Image count: 0")
        toolbar.addStretch()
        clear_all_btn = QPushButton("Clear captions")
        clear_all_btn.setObjectName("btn_danger")
        clear_all_btn.setToolTip("Delete all .txt, .tags, and .nl caption files in this folder (images untouched)")
        clear_all_btn.clicked.connect(self._clear_all_captions)
        toolbar.addWidget(clear_all_btn)
        main_layout.addLayout(toolbar)

        # ---- Filter row: search · All/Captioned/Needs Work · Validate Names ----
        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)
        self._search_edit = QLineEdit()
        self._search_edit.setObjectName("af_search")
        self._search_edit.setPlaceholderText("Search captions & filenames…")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._apply_filter)
        filter_row.addWidget(self._search_edit, 1)

        self._filter_mode = "all"
        self._seg_buttons = {}
        seg = QHBoxLayout()
        seg.setSpacing(0)
        for mode, text in [("all", "All"), ("captioned", "Captioned"), ("needs", "Needs work")]:
            b = QPushButton(text)
            b.setObjectName("af_segment")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setChecked(mode == "all")
            b.clicked.connect(lambda _c=False, m=mode: self._set_filter_mode(m))
            self._seg_buttons[mode] = b
            seg.addWidget(b)
        filter_row.addLayout(seg)

        self._follow_btn = QPushButton("Follow the run")
        self._follow_btn.setToolTip("Watch each picture as its boxes and description are finished")
        self._follow_btn.clicked.connect(self._follow_run)
        self._follow_btn.setVisible(False)
        filter_row.addWidget(self._follow_btn)

        self._validate_names_btn = QPushButton("Validate Names")
        self._validate_names_btn.setObjectName("btn_primary")
        self._validate_names_btn.setToolTip(
            "Check filenames against NAME_SERIAL_CATEGORY and auto-format them to convention")
        self._validate_names_btn.clicked.connect(self._open_name_validator)
        filter_row.addWidget(self._validate_names_btn)
        main_layout.addLayout(filter_row)

        # ---- Identity: trigger word + quality prefix (baked in at Combine) ----
        # Trigger word + quality prefix are edited on the Home command center (single source
        # of truth). These widgets stay here — the combine/rebuild engine reads them — but are
        # hidden on this preview tab and kept in sync from Home via set_trigger_word/set_prefix.
        prefix_row = QHBoxLayout()
        prefix_row.setSpacing(10)
        trig_label = QLabel("Trigger Word:")
        trig_label.setObjectName("label_field")
        prefix_row.addWidget(trig_label)
        self._trigger_edit = QLineEdit()
        self._trigger_edit.setPlaceholderText("e.g. mycharacter (optional)")
        self._trigger_edit.setFixedWidth(200)
        prefix_row.addWidget(self._trigger_edit)
        prefix_label = QLabel("Quality Prefix:")
        prefix_label.setObjectName("label_field")
        prefix_row.addWidget(prefix_label)
        self._prefix_edit = QLineEdit()
        self._prefix_edit.setPlaceholderText("optional, e.g. masterpiece, best quality")
        self._prefix_edit.setFixedWidth(220)
        prefix_row.addWidget(self._prefix_edit)
        prefix_row.addStretch()
        self._identity_row_widget = QWidget()
        self._identity_row_widget.setLayout(prefix_row)
        self._identity_row_widget.setVisible(False)
        main_layout.addWidget(self._identity_row_widget)

        # ---- Gallery (left) | control panel (right), draggable ----
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._gallery_widget = QWidget()
        self._gallery_widget.setObjectName("gallery_widget")
        self._gallery_layout = QGridLayout(self._gallery_widget)
        self._gallery_layout.setContentsMargins(8, 8, 8, 8)
        self._gallery_layout.setSpacing(12)
        self._gallery_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._scroll.setWidget(self._gallery_widget)

        # The caption control panel is built here but relocated onto the Home command
        # center (single source of truth). The Dataset tab keeps only the gallery (preview)
        # and Validate names. MainWindow calls caption_controls() to mount it on Home.
        self._caption_side_panel = self._build_side_panel()

        self._hsplit = QSplitter(Qt.Horizontal)
        self._hsplit.addWidget(self._scroll)
        self._hsplit.setStretchFactor(0, 1)
        self._hsplit.setCollapsible(0, False)

        # ---- Content (above) | captioning log (below), draggable ----
        self._tagger_log = PlainLog()
        self._tagger_log.setPlaceholderText("Captioning output will appear here…")
        self._tagger_log.setVisible(False)

        self._vsplit = QSplitter(Qt.Vertical)
        self._vsplit.addWidget(self._hsplit)
        self._vsplit.addWidget(self._tagger_log)
        self._vsplit.setStretchFactor(0, 1)
        self._vsplit.setStretchFactor(1, 0)
        self._vsplit.setCollapsible(0, False)
        self._vsplit.setCollapsible(1, True)
        main_layout.addWidget(self._vsplit, 1)

        # ---- Find & replace across every caption in the set (one-shot cleanup) ----
        replace_row = QHBoxLayout()
        replace_row.setSpacing(8)
        find_label = QLabel("Find")
        find_label.setObjectName("label_field")
        replace_row.addWidget(find_label)
        self._find_edit = QLineEdit()
        self._find_edit.setPlaceholderText("word or phrase")
        self._find_edit.returnPressed.connect(self._replace_all_captions)
        replace_row.addWidget(self._find_edit, 1)
        repl_label = QLabel("Replace with")
        repl_label.setObjectName("label_field")
        replace_row.addWidget(repl_label)
        self._replace_edit = QLineEdit()
        self._replace_edit.setPlaceholderText("leave blank to delete")
        self._replace_edit.returnPressed.connect(self._replace_all_captions)
        replace_row.addWidget(self._replace_edit, 1)
        self._match_case_cb = QCheckBox("Match case")
        replace_row.addWidget(self._match_case_cb)
        self._whole_word_cb = QCheckBox("Whole word")
        self._whole_word_cb.setChecked(True)
        replace_row.addWidget(self._whole_word_cb)
        replace_btn = QPushButton("Replace in all")
        replace_btn.setObjectName("btn_primary")
        replace_btn.setToolTip(
            "Replace in every caption of this set (.txt, .tags and .nl, so a rebuild keeps it)")
        replace_btn.clicked.connect(self._replace_all_captions)
        replace_row.addWidget(replace_btn)
        main_layout.addLayout(replace_row)

        self._panel_collapsed = False
        self._restore_splits()
        self._hsplit.splitterMoved.connect(lambda *a: self._save_splits())
        self._vsplit.splitterMoved.connect(lambda *a: self._save_splits())

    def _build_side_panel(self):
        panel = QWidget()
        panel.setObjectName("caption_panel")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # Everything that hides when the panel is collapsed lives in _panel_body.
        self._panel_body = QWidget()
        self._panel_body.setMinimumWidth(190)
        v = QVBoxLayout(self._panel_body)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("Captioning")
        title.setObjectName("step_title")
        header.addWidget(title)
        header.addStretch()
        v.addLayout(header)

        self._process_btn = QPushButton("Run captioning")
        self._process_btn.setObjectName("btn_primary")
        self._process_btn.setToolTip("Caption all images: run the enabled steps in order using your saved settings")
        self._process_btn.clicked.connect(self._process_clicked)
        v.addWidget(self._process_btn)

        self._phase_label = QLabel("Idle")
        self._phase_label.setObjectName("step_status")
        v.addWidget(self._phase_label)

        self._steps_toggle = QPushButton("Individual steps")
        self._steps_toggle.setIcon(icon("chevron"))
        self._steps_toggle.setCheckable(True)
        self._steps_toggle.toggled.connect(self._on_steps_toggled)
        v.addWidget(self._steps_toggle)

        # The individual steps are rarely used (Run captioning does all of them), so they're
        # compact: one row of four small buttons with a parallel row of tiny status labels.
        self._steps_box = QWidget()
        sb = QVBoxLayout(self._steps_box)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(2)

        self._autotag_btn = QPushButton("Tag")
        self._autotag_btn.setToolTip("Auto-generate booru tags (.tags)")
        self._autotag_btn.clicked.connect(self._open_tagger_dialog)

        self._describe_btn = QPushButton("Describe")
        self._describe_btn.setToolTip("Natural-language captions with JoyCaption (.nl)")
        self._describe_btn.clicked.connect(self._describe_joycaption)

        self._combine_btn = QPushButton("Combine")
        self._combine_btn.setToolTip("Merge .nl + .tags (with trigger/prefix) into training .txt")
        self._combine_btn.clicked.connect(self._open_combine_dialog)

        self._step1_status = QLabel("not run")
        self._step2_status = QLabel("not run")
        self._step4_status = QLabel("not run")

        steps_btn_row = QHBoxLayout()
        steps_btn_row.setSpacing(4)
        steps_status_row = QHBoxLayout()
        steps_status_row.setSpacing(4)
        for btn, status in (
            (self._autotag_btn, self._step1_status),
            (self._describe_btn, self._step2_status),
            (self._combine_btn, self._step4_status),
        ):
            btn.setMinimumHeight(28)
            steps_btn_row.addWidget(btn, 1)
            status.setObjectName("step_status")
            status.setAlignment(Qt.AlignCenter)
            steps_status_row.addWidget(status, 1)
        sb.addLayout(steps_btn_row)
        sb.addLayout(steps_status_row)

        self._steps_box.setVisible(False)
        v.addWidget(self._steps_box)

        self._stop_caption_btn = QPushButton("Stop")
        self._stop_caption_btn.setObjectName("btn_stop")
        self._stop_caption_btn.setToolTip("Stop the running process (completed captions are kept)")
        self._stop_caption_btn.setEnabled(False)
        self._stop_caption_btn.clicked.connect(self._stop_captioning)
        v.addWidget(self._stop_caption_btn)

        self._live_progress = QWidget()
        lp = QVBoxLayout(self._live_progress)
        lp.setContentsMargins(0, 6, 0, 0)
        lp.setSpacing(4)
        self._caption_bar = QProgressBar()
        self._caption_bar.setTextVisible(False)
        self._caption_bar.setFixedHeight(10)
        self._caption_bar.setRange(0, 1)
        self._caption_bar.setValue(0)
        self._caption_file = QLabel("")
        self._caption_file.setObjectName("step_status")
        self._caption_file.setWordWrap(True)
        lp.addWidget(self._caption_bar)
        lp.addWidget(self._caption_file)
        self._live_progress.setVisible(False)
        v.addWidget(self._live_progress)

        v.addStretch()
        outer.addWidget(self._panel_body)

        return panel

    def _on_steps_toggled(self, checked: bool):
        self._steps_box.setVisible(checked)
        self._steps_toggle.setIcon(icon("chevron-up" if checked else "chevron"))

    def _show_caption_help(self):
        QMessageBox.information(
            self, "How captioning works",
            "Run the steps in order. Tag adds booru tags, Describe writes a plain-English "
            "draft, and Combine merges your trigger word + draft + tags into the .txt files "
            "the trainer reads.\n\n"
            "Run captioning runs all three steps in order with your saved settings. Open "
            "'Individual steps' to run just one. Name recurring characters on the Characters "
            "tab so the captions use real names instead of guessing."
        )

    def _save_splits(self):
        s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        s.setValue("dataset_hsplit", self._hsplit.saveState())
        s.setValue("dataset_vsplit", self._vsplit.saveState())

    def _restore_splits(self):
        s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        h = s.value("dataset_hsplit")
        v = s.value("dataset_vsplit")
        if h is not None:
            self._hsplit.restoreState(h)
        else:
            self._hsplit.setSizes([820, 240])
        if v is not None:
            self._vsplit.restoreState(v)
        else:
            self._vsplit.setSizes([900, 0])

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _load_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Dataset Folder", recent_folders.last(recent_folders.DATASET)
        )
        if not folder:
            return
        self.load_folder_path(folder)

    def load_folder_path(self, folder: str):
        """Load a dataset folder programmatically (no dialog)."""
        if not folder:
            return
        self._folder_path = folder
        recent_folders.remember(recent_folders.DATASET, folder)
        fm = self.fontMetrics()
        elided = fm.elidedText(folder, Qt.ElideLeft, 500)
        self._path_label.setText(elided)
        self._path_label.setToolTip(folder)

        self._load_images()
        self._maybe_prompt_name_characters()

    def set_trigger_word(self, trigger: str):
        self._trigger_edit.setText(trigger or "")

    def _load_images(self):
        # Clear existing cards
        self._clear_gallery()

        if self._editor is not None:
            self._editor.close()         # it holds the old list of pictures
        self._image_data = scan_folder(self._folder_path)
        self._load_characters()
        count = len(self._image_data)
        self._count_label.setText(f"Image count: {count}")

        for idx, item in enumerate(self._image_data):
            name = Path(item["image_path"]).name
            cast_count = len(characters_mod.explicit_tokens_for_image(self._characters, name))
            card = ImageCard(
                item["image_path"],
                item["txt_path"],
                item["caption"],
                cast_count,
                status=self._image_status(item),
                parent=self._gallery_widget,
            )
            card.image_deleted.connect(self._on_image_delete_requested)
            card.cast_clicked.connect(self._open_cast_dialog)
            card.opened.connect(self._open_image_editor)
            row = idx // GRID_COLS
            col = idx % GRID_COLS
            self._gallery_layout.addWidget(card, row, col)
            self._cards.append(card)
            self._cards_by_name[name] = card

        # Flag "doubles": images sharing a stem (hero.png + hero.jpg) share one .txt
        # and double that picture's exposure — badge them so one can be trashed.
        from core.dataset_manager import duplicate_stem_names
        dupes = duplicate_stem_names(d["image_path"] for d in self._image_data)
        for card in self._cards:
            card.mark_duplicate(dupes.get(card.filename, []))

        set_name = Path(self._folder_path).name if self._folder_path else ""
        self._set_name_label.setText(
            f"Set · {set_name} · {count} images" if set_name else "No set loaded")
        self._update_status_summary()
        self._apply_filter()
        self.dataset_loaded.emit(self._folder_path, count)
        self._refresh_step_status()

    def _set_filter_mode(self, mode: str):
        self._filter_mode = mode
        for m, b in self._seg_buttons.items():
            b.setChecked(m == mode)
        self._apply_filter()

    def _apply_filter(self):
        """Re-flow the gallery to only the cards matching the search + segmented filter."""
        query = self._search_edit.text().strip()
        for c in self._cards:
            self._gallery_layout.removeWidget(c)
        idx = 0
        for c in self._cards:
            if c.matches(query, self._filter_mode):
                self._gallery_layout.addWidget(c, idx // GRID_COLS, idx % GRID_COLS)
                c.setVisible(True)
                idx += 1
            else:
                c.setVisible(False)

    def _update_status_summary(self):
        counts = {"done": 0, "partial": 0, "bare": 0}
        for c in self._cards:
            counts[c._status] = counts.get(c._status, 0) + 1
        self._status_summary.setText(
            f"{counts['done']} Captioned · {counts['partial']} Partial · {counts['bare']} Bare")

    @staticmethod
    def _image_status(item: dict) -> str:
        """done = has training .txt · partial = has .tags/.nl only · bare = nothing."""
        if (item.get("caption") or "").strip():
            return "done"
        stem = Path(item["image_path"])
        if stem.with_suffix(".tags").exists() or stem.with_suffix(".nl").exists():
            return "partial"
        return "bare"

    def _clear_gallery(self):
        for card in self._cards:
            card.setParent(None)
            card.deleteLater()
        self._cards.clear()
        self._cards_by_name.clear()
        self._processing_card = None
        self._image_data.clear()

    def _dataset_ready(self) -> bool:
        if not self._folder_path:
            QMessageBox.warning(self, "No Dataset", "Please load a dataset folder first.")
            return False
        if len(self._image_data) == 0:
            QMessageBox.warning(self, "No Images", "No images found in the loaded folder.")
            return False
        return True

    def _clear_all_captions(self):
        if not self._dataset_ready():
            return
        msg = QMessageBox(self)
        msg.setWindowTitle("Clear All Captions")
        msg.setIcon(QMessageBox.Warning)
        msg.setText(
            f"Delete ALL caption files (.txt, .tags, .nl) for {len(self._image_data)} "
            f"images in:\n\n{self._folder_path}\n\n"
            "Your images are not touched. This cannot be undone. Continue?"
        )
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.No)
        if msg.exec() != QMessageBox.Yes:
            return

        deleted = 0
        for item in self._image_data:
            for ext in (".txt", ".tags", ".nl"):
                p = Path(item["image_path"]).with_suffix(ext)
                if p.is_file():
                    try:
                        p.unlink()
                        deleted += 1
                    except OSError:
                        pass
        self._load_images()  # recreates empty .txt files and refreshes the gallery
        QMessageBox.information(self, "Cleared", f"Deleted {deleted} caption file(s).")

    def _replace_all_captions(self):
        from core.caption_replace import replace_in_set, scan_matches
        find = self._find_edit.text()
        if not find.strip() or not self._dataset_ready():
            return
        repl = self._replace_edit.text()
        match_case = self._match_case_cb.isChecked()
        whole_word = self._whole_word_cb.isChecked()
        paths = [item["image_path"] for item in self._image_data]

        total, images = scan_matches(paths, find, match_case, whole_word)
        if not total:
            QMessageBox.information(self, "Find & Replace", f"No matches for “{find}”.")
            return
        action = f"replace with “{repl}”" if repl else "delete"
        answer = QMessageBox.question(
            self, "Find & Replace",
            f"Found {total} match(es) of “{find}” in {images} caption(s).\n\n"
            f"{action.capitalize()} all of them? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        replaced, files = replace_in_set(paths, find, repl, match_case, whole_word)
        self._refresh_all_captions()
        self._update_status_summary()
        self._apply_filter()
        QMessageBox.information(
            self, "Find & Replace", f"Replaced {replaced} match(es) in {files} file(s).")

    def _apply_prefix(self):
        if not self._dataset_ready():
            return

        trigger = self._trigger_edit.text().strip()
        prefix = self._prefix_edit.text().strip()
        if not trigger and not prefix:
            QMessageBox.information(
                self, "Nothing to Apply",
                "Enter a trigger word and/or quality prefix first."
            )
            return

        bits = ", ".join(b for b in [trigger, prefix] if b)
        msg = QMessageBox(self)
        msg.setWindowTitle("Confirm Apply Prefix")
        msg.setIcon(QMessageBox.Question)
        msg.setText(
            f'This will prepend "{bits}" to all {len(self._image_data)} '
            f"caption files in:\n\n{self._folder_path}\n\n"
            "Files that already start with it will be skipped.\n\nContinue?"
        )
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.No)
        if msg.exec() != QMessageBox.Yes:
            return

        modified, skipped, errors = apply_prefix(self._folder_path, prefix, trigger)
        self._refresh_all_captions()

        result_parts = []
        if modified:
            result_parts.append(f"{modified} file(s) updated")
        if skipped:
            result_parts.append(f"{skipped} already had prefix (skipped)")
        if errors:
            result_parts.append(f"{errors} error(s)")
        summary = ", ".join(result_parts) if result_parts else "No changes made."
        QMessageBox.information(self, "Apply Prefix Complete", summary)

    def _rebuild_txt_from_sidecars(self) -> tuple:
        """Merge .nl + .tags (+ prefix) into the training .txt files and refresh the gallery.

        This is what makes the caption boxes reflect what training will actually read.
        Returns (written, errors).
        """
        full_prefix, order, rules = self._combine_params()
        written, errors = combine_all(self._folder_path, prefix=full_prefix, order=order,
                                      rules=rules)
        self._refresh_all_captions()
        return written, errors

    def _combine_params(self) -> tuple:
        """(full_prefix, order, rules) — the one recipe every Combine path shares."""
        order = "tags_first" if QSettings(SETTINGS_ORG, SETTINGS_APP).value("combine_order", 0, type=int) == 1 else "nl_first"
        trigger = self._trigger_edit.text().strip()
        prefix = self._prefix_edit.text().strip()
        full_prefix = ", ".join(b for b in [trigger, prefix] if b)
        rules = parse_rules(AppSettings().get("caption_rules_json"))
        return full_prefix, order, rules

    def _recombine_one(self, image_path: str) -> str:
        """The editor's per-image Rebuild: merge this image's .nl + .tags into its .txt
        with the same trigger/prefix/order/rules a folder-wide Combine would use.
        Returns the rebuilt caption text (read back from disk)."""
        full_prefix, order, rules = self._combine_params()
        combine_all(self._folder_path, prefix=full_prefix, order=order,
                    rules=rules, only=[image_path])
        txt = Path(image_path).with_suffix(".txt")
        try:
            text = txt.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        card = self._cards_by_name.get(Path(image_path).name)
        if card:
            card.refresh_caption(text)
        return text

    def _begin_caption(self, proc):
        """Enter captioning mode: track the process, enable Stop, start the live-refresh timer."""
        self._active_caption_proc = proc
        self._caption_stopped = False
        self._stop_caption_btn.setEnabled(True)
        self.captioning_active.emit(True)
        self._caption_timer.start()
        self._caption_bar.setRange(0, 1)
        self._caption_bar.setValue(0)
        self._caption_file.setText("")
        self._live_progress.setVisible(True)
        if not self._tagger_log.isVisible():
            self._tagger_log.setVisible(True)

    def _end_caption(self) -> int:
        """Leave captioning mode: stop timer/Stop button, do a final rebuild. Returns written count."""
        self._caption_timer.stop()
        self._active_caption_proc = None
        self._stop_caption_btn.setEnabled(False)
        self.captioning_active.emit(False)
        self._live_progress.setVisible(False)
        self._clear_processing_frame()
        written, _ = self._rebuild_txt_from_sidecars()
        return written

    def _set_processing_frame(self, name: str):
        """Amber-highlight the card currently being captioned (passive — no scroll)."""
        if self._processing_card is not None:
            self._processing_card.set_processing(False)
        card = self._cards_by_name.get(name)
        if card is not None:
            card.set_processing(True)
        self._processing_card = card

    def _clear_processing_frame(self):
        if self._processing_card is not None:
            self._processing_card.set_processing(False)
            self._processing_card = None

    def _stop_captioning(self):
        # The chain runs in the CaptionRunner now; a manual step still runs one of this
        # tab's own procs. Stop whichever is live. runner.stop() emits finished(False),
        # which routes to _on_caption_finished (the user-Stop branch).
        if self._runner.is_running():
            self._caption_stopped = True
            self._on_runner_log("[Stop] Stopping captioning — finishing the current image…")
            self._runner.stop()
            return
        if self._names.is_running():
            self._caption_stopped = True
            self._names.stop()
            return
        if self._active_caption_proc and self._active_caption_proc.is_running():
            self._caption_stopped = True
            self._on_tagger_log("[Stop] Stopping captioning — finishing the current image…")
            self._active_caption_proc.stop()

    def _combine_captions(self):
        if not self._dataset_ready():
            return
        written, errors = self._rebuild_txt_from_sidecars()
        self._refresh_step_status()
        summary = f"{written} caption file(s) rebuilt from .nl + .tags sidecars."
        if errors:
            summary += f" {errors} error(s)."
        QMessageBox.information(self, "Combine Complete", summary)

    def _process_clicked(self):
        self._start_cancelled = False
        if not self._dataset_ready():
            return
        if not self._sdscripts_path:
            QMessageBox.warning(self, "No sd-scripts", "Set the sd-scripts path in the Setup tab first.")
            return
        if self._captioning_blocked():
            QMessageBox.information(self, "Busy", self._busy_message())
            return
        chain = self._build_process_chain()
        header = (
            f"Run all {len(chain)} steps on {len(self._image_data)} images?\n\n"
            f"{self._chain_arrow_text(chain)}\n(using your saved settings)"
        )
        state = cp.scan(self._folder_path)
        if cp.has_conflict(state) and AppSettings().get("caption_existing_policy") == cp.ASK:
            # Fold the existing-captions warning into this same confirm instead of
            # stacking a second dialog on top of it — _resolve_policy's dialog IS the
            # "run all N steps?" confirm when there is something at risk to decide.
            policy = self._resolve_policy(header, state=state)
            if policy is None:
                return
        else:
            box = QMessageBox(self)
            box.setWindowTitle("Run all steps")
            box.setIcon(QMessageBox.Question)
            box.setText(header)
            box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            box.setDefaultButton(QMessageBox.Yes)
            if box.exec() != QMessageBox.Yes:
                return
            policy = self._resolve_policy(state=state)   # no conflict, or already decided — silent
        self._auto_mode = False
        self._start_runner_or_warn(self._build_caption_job(policy))

    def start_auto_caption(self) -> bool:
        """Headless Process run for the Home pipeline — no confirm dialog, no completion
        popup. Emits auto_caption_finished(success) when the chain ends. Returns False
        if it could not start (caller should surface its own error) or if the user
        cancelled the existing-captions dialog — start_cancelled_by_user() tells the two
        apart so the caller doesn't misreport a cancel as a real failure."""
        self._start_cancelled = False
        if not self._folder_path or len(self._image_data) == 0 or not self._sdscripts_path:
            return False
        if self._captioning_blocked():
            return False
        policy = self._resolve_policy()
        if policy is None:
            return False   # user cancelled; start_cancelled_by_user() now True
        self._auto_mode = True
        return self._start_runner_or_warn(self._build_caption_job(policy))

    def set_gpu_busy_check(self, fn):
        """Injected by MainWindow: returns a human-readable reason the GPU is busy
        elsewhere, or None. Keeps the tabs from importing one another."""
        self._gpu_busy_check = fn

    def _captioning_busy(self) -> bool:
        """True if any of THIS tab's caption engines is live — the runner chain OR a
        manual step button. Two TaggerProcess objects exist (this tab's for the manual
        buttons, the runner's own for the chain); both must be idle before a new run
        starts.

        Deliberately pure (own engines only, no self._gpu_busy_check() fold): MainWindow's
        cross-tab arbiter calls this exact method to ask "is DatasetTab busy?" on behalf of
        Train/Batch. Folding the injected check in here would make that query circular —
        e.g. Batch asking Dataset would transitively re-derive "is Batch itself running?"
        and Batch would falsely see itself as the reason it's busy. Call sites that need
        the combined "busy for any reason" answer OR this with self._gpu_busy_check()
        themselves (see _captioning_blocked())."""
        return (self._runner.is_running() or self._names.is_running()
                or self._joycaption.is_running() or self._tagger.is_running())

    def _captioning_blocked(self) -> bool:
        """True if a caption start should be refused: this tab's own engines are busy,
        OR the single GPU is busy elsewhere (a batch run or training; see
        set_gpu_busy_check). Every start path uses this, not _captioning_busy() alone,
        so the manual Auto-Tag / Describe buttons inherit the cross-tab guard
        the same way _process_clicked and start_auto_caption do."""
        return self._captioning_busy() or self._gpu_busy_check() is not None

    def _busy_message(self) -> str:
        """The dialog text for a refused start: names the reason when it's the GPU
        being busy elsewhere, otherwise the original own-engine wording."""
        reason = self._gpu_busy_check()
        if reason:
            return f"Cannot start — {reason}. Wait for it to finish, or stop it first."
        return "A captioning process is already running."

    def _resolve_policy(self, header: str = "", state=None):
        """The policy this run should use — OVERWRITE or KEEP — or None if the user
        cancelled. Shows the existing-captions dialog only when the saved setting is
        ASK *and* the scan finds captions already on disk to protect; otherwise resolves
        silently (no dialog).

        `header`, when given, is folded into the SAME dialog as a preamble (the manual
        Process button's "Run all N steps?" question) rather than stacking a second
        confirm — pass nothing for the headless Home pipeline, which never asked that
        question in the first place.

        `state`, when given, is a `cp.scan()` result the caller already computed (e.g.
        _process_clicked scanning once to pick its dialog branch) so this call doesn't
        walk the folder and re-read every caption sidecar a second time per click.
        """
        if state is None:
            state = cp.scan(self._folder_path)
        if not cp.has_conflict(state):
            return cp.OVERWRITE          # nothing to destroy; do the full chain
        if self._only_boxes_left(state):
            return cp.KEEP
        app = AppSettings()
        policy = app.get("caption_existing_policy")
        if policy != cp.ASK:
            return policy
        box = QMessageBox(self)
        box.setWindowTitle("Existing captions found")
        box.setIcon(QMessageBox.Warning)
        text = conflict_text(state)
        box.setText(f"{header}\n\n{text}" if header else text)
        keep_btn = box.addButton(
            f"Keep existing (caption {len(state.partial) + len(state.untouched)})",
            QMessageBox.AcceptRole)
        over_btn = box.addButton(f"Overwrite all {state.total}", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        remember = QCheckBox("Remember my choice")
        box.setCheckBox(remember)
        box.exec()
        clicked = box.clickedButton()
        if clicked is keep_btn:
            chosen = cp.KEEP
        elif clicked is over_btn:
            chosen = cp.OVERWRITE
        else:
            self._start_cancelled = True
            return None
        if remember.isChecked():
            app.set("caption_existing_policy", chosen)
        return chosen

    def start_cancelled_by_user(self) -> bool:
        """True when the most recent start attempt (_process_clicked or
        start_auto_caption) ended because the user clicked Cancel in the
        existing-captions dialog, as opposed to a genuine refusal (busy, no
        sd-scripts path, empty dataset). Read by main_window._qr_advance so it can
        tell an honest cancel apart from a real error on start_auto_caption() -> False.
        """
        return self._start_cancelled

    def stop_captioning(self):
        """Public Stop for Home's Caption pillar — same path as this tab's Stop."""
        self._stop_captioning()

    def caption_stopped_by_user(self) -> bool:
        """True when the last caption run ended on a user Stop rather than an error."""
        return self._caption_stopped

    def _build_caption_job(self, policy: str) -> CaptionJob:
        """Snapshot the live per-run settings into a headless CaptionJob for the runner.

        combine now runs inside the runner, so `order` is read from the same combine_order
        QSettings int that _rebuild_txt_from_sidecars uses. trigger + prefix are passed
        separately (CaptionJob.combine_prefix() joins them, as _rebuild_txt_from_sidecars
        does)."""
        s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        model_index, threshold, _overwrite = read_tagger_defaults()
        _label, model_id, use_onnx = TAGGER_MODELS[model_index]
        order = "tags_first" if s.value("combine_order", 0, type=int) == 1 else "nl_first"
        describe_id, describe_cache, _describe_label = read_describe_defaults()
        return CaptionJob(
            dataset_folder=self._folder_path,
            sdscripts_path=self._sdscripts_path,
            trigger=self.get_trigger_word(),
            prefix=self.get_prefix(),
            order=order,
            chain=self._build_process_chain(),
            policy=policy,
            characters_file=characters_mod.path_for(self._folder_path),
            tagger_model_id=model_id,
            tagger_threshold=threshold,
            tagger_use_onnx=use_onnx,
            describe_model_id=describe_id,
            describe_cache_dir=describe_cache or "",
            caption_rules=parse_rules(AppSettings().get("caption_rules_json")),
            subject_type=self._subject_now(),
            caption_style=self._caption_style_now(),
        )

    def _begin_runner_ui(self):
        """Enter runner-chain mode: enable Stop, show live progress + log. Unlike
        _begin_caption there is NO whole-folder rebuild timer — combine is a runner stage
        scoped to its own only= list, so a whole-folder combine here would double it.

        Also disables the Individual-Steps buttons (belt and suspenders): the guards in
        _describe_joycaption / _open_tagger_dialog already block a manual
        launch via _captioning_busy(), but disabling the buttons keeps them from even being
        clickable while the runner chain owns the folder."""
        self._caption_stopped = False
        self._stop_caption_btn.setEnabled(True)
        self.captioning_active.emit(True)
        for b in (self._autotag_btn, self._describe_btn, self._combine_btn):
            b.setEnabled(False)
        self._follow_btn.setVisible(True)
        if self._editor is not None:
            self._editor.set_running(True)
        self._caption_bar.setRange(0, 1)
        self._caption_bar.setValue(0)
        self._caption_file.setText("")
        self._live_progress.setVisible(True)
        self._tagger_log.setVisible(True)
        self._tagger_log.clear()
        self._tagger_log.append("⚠ Do not close the app while captioning is in progress.\n")

    def _end_runner_ui(self):
        """Leave runner-chain mode. No _rebuild_txt_from_sidecars() here — the runner has
        already combined into .txt; a whole-folder rebuild is the double-combine hazard.

        Called on every path out of a runner chain — success, mid-chain failure, and user
        Stop all collapse into CaptionRunner.finished(bool) -> _on_caption_finished, which
        calls this unconditionally — so the Individual-Steps buttons re-enable here too."""
        self._stop_caption_btn.setEnabled(False)
        self.captioning_active.emit(False)
        for b in (self._autotag_btn, self._describe_btn, self._combine_btn):
            b.setEnabled(True)
        self._follow_btn.setVisible(False)
        if self._editor is not None:
            self._editor.set_running(False)
        self._live_progress.setVisible(False)
        self._clear_processing_frame()

    def _start_runner_or_warn(self, job: CaptionJob) -> bool:
        """Hand the job to the runner. Returns whether it actually started. On a refused
        start (False) or an invalid chain (ValueError — unreachable via _build_process_chain,
        guarded defensively) the UI is restored and False returned, so start_auto_caption
        never raises into main_window._qr_advance (which shows its own error on False)."""
        self._active_chain = job.chain
        self._boxes_removed = 0
        self._process_btn.setEnabled(False)
        self._begin_runner_ui()
        try:
            started = self._runner.start(job)
        except ValueError:
            started = False
        if not started:
            self._auto_mode = False
            self._end_runner_ui()
            self._process_btn.setEnabled(True)
            self._phase_label.setText("Idle")
        return started

    def _on_runner_log(self, line: str):
        """Append a CaptionRunner log line. Progress ticks arrive separately via
        runner.tick, so this does NOT parse progress (doing so would double-fire caption_tick)."""
        self._tagger_log.append(line)
        self._tagger_log.verticalScrollBar().setValue(
            self._tagger_log.verticalScrollBar().maximum())

    def _on_runner_tick(self, phase: str, done: int, total: int, filename: str):
        """Adapt the runner's 4-arg tick to the tab's 3-arg caption_tick and drive the local
        live UI (bar, current-file label, processing highlight)."""
        step_key = _PHASE_TO_STEP.get(phase)
        self._phase_label.setText(phase_text(step_key, self._active_chain) if step_key else phase)
        self._caption_bar.setRange(0, total)
        self._caption_bar.setValue(done)
        self._caption_file.setText(filename)
        self._set_processing_frame(filename)
        self._show_landed_draft(step_key, filename)
        if self._editor is not None:
            self._editor.follow(filename)
        self.caption_tick.emit(phase, done, total)

    def _show_landed_draft(self, step_key, filename: str):
        """A tag or describe tick means that image's sidecar just landed: show it on its
        card now rather than after Combine."""
        card = self._cards_by_name.get(filename)
        ext = {"tag": TAGS_EXT, "describe": NL_EXT}.get(step_key)
        if card is not None and ext:
            card.show_draft(read_sidecar(card.image_path, ext))

    def _on_stage_started(self, stage: str):
        """A step is launching. Its model can take a minute to load before the first
        image ticks, so say it has started and run the bar busy until then."""
        if stage not in STEP_NAMES:
            return
        self._phase_label.setText(
            phase_text(stage, self._active_chain).replace("…", " — starting…"))
        self._caption_bar.setRange(0, 0)
        self._caption_file.setText("")
        self.caption_stage_started.emit(stage)

    def _pre_combine_stage(self):
        """The stage immediately before 'combine' in the active job's chain — the last raw
        caption pass. None when 'combine' is absent or leads the chain."""
        job = self._runner._job
        chain = list(job.chain) if job else []
        if "combine" not in chain:
            return None
        idx = chain.index("combine")
        return chain[idx - 1] if idx > 0 else None

    def _on_stage_done(self, stage: str):
        """A runner stage landed. Refresh the on-disk step counts, and fire the 'captioned'
        autosave milestone once the last raw pass completes — mirroring the old chain, which
        emitted it at the top of the combine branch, immediately before combine ran."""
        self._refresh_step_status()
        if stage == self._pre_combine_stage():
            self.caption_stage_done.emit("captioned")

    def _on_caption_finished(self, ok: bool):
        """The runner chain ended — success, a mid-chain failure, or a user Stop (the runner
        collapses all three into finished(bool)). Replaces _chain_finish_ok / _chain_fail /
        _chain_cancelled: re-enable the button, reset the phase, emit the 'processed'
        milestone on success, and (in the Home pipeline) auto_caption_finished."""
        self._end_runner_ui()
        self._refresh_all_captions()   # gallery reflects the runner's freshly-combined .txt
        self._refresh_step_status()
        auto = self._auto_mode
        self._auto_mode = False
        self._process_btn.setEnabled(True)
        self._phase_label.setText("Idle")
        if self._names_path:
            self._names_done("" if ok else "Stopped." if self._caption_stopped else
                             "That didn't work, so the old description is still there. The log "
                             "on the Dataset tab says why.")
            return
        if ok:
            # Final .txt files are built — the 'processed' autosave restore point.
            self.caption_stage_done.emit("processed")
        if auto:
            # Home pipeline: stay silent here; the orchestrator surfaces any error popup.
            self.auto_caption_finished.emit(ok)
            return
        if ok:
            c = self._step_status_counts()
            QMessageBox.information(
                self, "Process complete",
                f"All steps complete — {c['txt']} caption file(s) built."
                + (f"\n\n{self._boxes_removed} picture(s) couldn't be boxed and went to the "
                   "Recycle Bin. The log names them." if self._boxes_removed else ""))
            self.captions_built.emit()
        elif self._caption_stopped:
            QMessageBox.information(
                self, "Stopped",
                "Captioning stopped. Captions completed so far are kept.")
        else:
            QMessageBox.warning(
                self, "Process stopped",
                "A step failed — stopping. Completed steps are kept. See the log for details.")

    def _describe_joycaption(self):
        if not self._dataset_ready():
            return
        if not self._sdscripts_path:
            QMessageBox.warning(self, "No sd-scripts", "Set the sd-scripts path in the Setup tab first.")
            return
        if self._captioning_blocked():
            QMessageBox.information(self, "Busy", self._busy_message())
            return
        c = self._step_status_counts()
        missing = max(0, c["total"] - c["nl"])
        msg = QMessageBox(self)
        msg.setWindowTitle("Describe with JoyCaption")
        msg.setIcon(QMessageBox.Question)
        msg.setText(
            f"Generate natural-language captions for {c['total']} images?\n\n"
            f"{c['nl']} of {c['total']} already have a description (.nl). Redo all rewrites "
            "every description; missing-only leaves existing ones alone. Captions go to .nl "
            "sidecar files (your tags and .txt are untouched).\n"
            "The JoyCaption model (~17GB) downloads on first use."
        )
        only_btn = msg.addButton(f"Caption missing only ({missing})", QMessageBox.AcceptRole)
        redo_btn = msg.addButton(f"Redo all ({c['total']})", QMessageBox.DestructiveRole)
        msg.addButton(QMessageBox.Cancel)
        msg.setDefaultButton(only_btn)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked is redo_btn:
            self._start_describe(overwrite=True)
        elif clicked is only_btn:
            self._start_describe(overwrite=False)

    def _start_describe(self, overwrite: bool = False):
        """Start JoyCaption (no confirm). overwrite=True re-describes every image —
        the live per-image caption stream in the log only happens for images that
        actually run, so 'Redo all' is what makes an already-captioned set stream."""
        self._tagger_log.setVisible(True)
        self._tagger_log.clear()
        self._tagger_log.append("⚠ Do not close the app while captioning/downloading is in progress.\n")
        from core.caption_runner import vram_warning
        line = vram_warning()
        if line:
            self._tagger_log.append(line)
        self._describe_btn.setEnabled(False)
        self._describe_btn.setText("Captioning…")
        self._joycaption.start(
            sdscripts_path=self._sdscripts_path,
            image_folder=self._folder_path,
            overwrite=overwrite,
            name=self.get_trigger_word(),
            subject=self._subject_now(),
        )
        self._begin_caption(self._joycaption)

    def _open_combine_dialog(self):
        if not self._dataset_ready():
            return
        s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        dlg = QDialog(self)
        dlg.setWindowTitle("Build captions")
        dlg.setMinimumWidth(440)
        lay = QVBoxLayout(dlg)
        row = QHBoxLayout()
        row.addWidget(QLabel("Combine order:"))
        order_combo = QComboBox()
        order_combo.addItems(["NL then tags", "Tags then NL"])
        order_combo.setCurrentIndex(s.value("combine_order", 0, type=int))
        row.addWidget(order_combo, 1)
        lay.addLayout(row)
        buttons = QDialogButtonBox()
        buttons.addButton("Combine → .txt", QDialogButtonBox.AcceptRole)
        prefix_b = buttons.addButton("Apply Prefix", QDialogButtonBox.ActionRole)
        buttons.addButton(QDialogButtonBox.Cancel)
        prefix_b.clicked.connect(lambda: (s.setValue("combine_order", order_combo.currentIndex()), self._apply_prefix()))
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        s.setValue("combine_order", order_combo.currentIndex())
        self._combine_captions()

    def _on_joycaption_finished(self, success: bool):
        self._describe_btn.setEnabled(True)
        self._describe_btn.setText("Describe")
        written = self._end_caption()
        self._refresh_step_status()
        if self._caption_stopped:
            QMessageBox.information(self, "Stopped", "Captioning stopped. Captions completed so far are kept.")
            return
        if success:
            QMessageBox.information(
                self, "Captioning Complete",
                f"Natural-language captions generated and merged into {written} caption file(s).\n"
                "They now appear in the caption boxes and will be used for training."
            )
        else:
            QMessageBox.warning(self, "Captioning Failed", "The describe model exited with an error. Check the log above.")

    def _refresh_all_captions(self):
        """Re-read caption files and update all card widgets."""
        from core.dataset_manager import load_caption
        for card in self._cards:
            caption = load_caption(card.txt_path)
            card.refresh_caption(caption)

    # ------------------------------------------------------------------
    # Characters & style anchor
    # ------------------------------------------------------------------

    def _load_characters(self):
        self._characters = (characters_mod.load(self._folder_path)
                            if self._folder_path else characters_mod.DatasetCharacters())

    def reload_characters(self):
        """Reload from disk after the Characters tab edited things, and refresh cast badges."""
        self._load_characters()
        self._refresh_cast_badges()
        if self._editor is not None:
            self._editor.set_characters(self._characters)

    def _refresh_cast_badges(self):
        for card in self._cards:
            nm = Path(card._image_path).name
            card.set_cast_count(
                len(characters_mod.explicit_tokens_for_image(self._characters, nm))
            )


    def set_resolution_source(self, fn):
        """`fn()` = the training resolution, which decides how boxes are cropped for a run."""
        self._resolution_of = fn

    def _has_boxes(self) -> bool:
        return bool(self._folder_path) and (
            self._box_captions or (Path(self._folder_path) / whos_who.LAYOUTS).is_dir())

    def _follow_run(self):
        self._open_image_editor("", follow=True)

    def check_boxes(self, parent=None):
        """Who's who's "Check the boxes…": the picture window on the unchecked ones."""
        self._open_image_editor("", parent=parent, only_unchecked=True)

    def _open_image_editor(self, image_path: str, parent=None, follow: bool = False,
                           only_unchecked: bool = False):
        if not self._cards:
            return
        if self._editor is not None and not only_unchecked:   # open beside a run: use it
            self._editor.show_image(image_path, follow)
            return
        if self._editor is not None:
            self._editor.close()
        # NB: cards carry a read-only preview since the gallery redesign; the full
        # text lives in caption_text. (Reading the removed _caption_edit here made
        # every gallery click raise inside the slot, so the editor never opened.)
        items = [
            {"image_path": c._image_path, "txt_path": c._txt_path,
             "caption": c.caption_text}
            for c in self._cards
        ]
        index = next((i for i, it in enumerate(items) if it["image_path"] == image_path), 0)
        boxes = {"folder": self._folder_path, "resolution": self._resolution_of(),
                 "only_unchecked": only_unchecked} if self._has_boxes() else {}
        dlg = ImageEditorDialog(items, index, self._characters, parent or self, **boxes)
        dlg.caption_saved.connect(self._on_modal_caption_saved)
        dlg.cast_changed.connect(self._on_modal_cast_changed)
        dlg.recombine_requested.connect(
            lambda path, d=dlg: d.set_caption_text(self._recombine_one(path)))
        self._editor = dlg
        if boxes:
            dlg.names_requested.connect(self._names_again)
        running = self._runner.is_running()
        if running:
            dlg.set_running(True)
        if running and not only_unchecked:
            # Beside the app, not in front of it: the run has to stay in reach.
            dlg.finished.connect(self._on_editor_closed)
            dlg.show()
            if follow:
                dlg.show_image("", True)
        else:
            dlg.exec()      # Who's who waits for this, and reads the names again after
            self._editor = None

    # ---- Rerun names, for the picture open in the window ----
    def _names_again(self, path: str):
        if self._names_path:                 # the button says Stop while it works
            self._stop_captioning()
            return
        pane = self._editor.boxes()
        style = "describe" in self._build_process_chain()
        problem = (self._busy_message() if self._captioning_blocked() else
                   "Set the sd-scripts path in Setup first." if not self._sdscripts_path else
                   "The caption style is tags only, so there is no description to put names in."
                   if not style else layout_model_problem(read_describe_defaults()[0]))
        if problem:
            pane.set_looking(False, problem)
            return
        job = whos_who.names_job(self._folder_path, path)
        if job["boxes"] and not any(job["solos"].values()):
            pane.set_looking(False, "There is no solo picture of these people to compare with. "
                                    "Pick their names from the lists, then press Rerun names.")
            return
        if not job["boxes"]:                 # everyone is known: only the words are wrong
            if self._may_rewrite(path):
                self._describe_named(path)
            return
        self._names_path = path
        self._process_btn.setEnabled(False)
        self._begin_runner_ui()
        self._phase_label.setText("Names…")
        pane.set_looking(True, "Looking at who is who…")
        model, cache, _label = read_describe_defaults()
        self._names.start_names(self._sdscripts_path, [job], model, cache or "")

    # ---- Check the names, for the whole set (Who's who) ----
    def check_names(self):
        jobs = whos_who.names_jobs(self._folder_path)
        problem = (self._busy_message() if self._captioning_blocked() else
                   "Set the sd-scripts path in Setup first." if not self._sdscripts_path else
                   layout_model_problem(read_describe_defaults()[0]) or (
                       "" if jobs else "Everyone boxed was named by their face or by you, or "
                       "has no solo picture to compare with. There is nothing to check."))
        if problem:
            QMessageBox.information(self, "Check the names", problem)
            return
        self._names_set = True
        self._process_btn.setEnabled(False)
        self._begin_runner_ui()
        self._phase_label.setText("Names…")
        model, cache, _label = read_describe_defaults()
        self.caption_tick.emit("Names", 0, len(jobs))    # Home counts from the start
        self._names.start_names(self._sdscripts_path, jobs, model, cache or "")

    def _on_names_log(self, line: str):
        self._on_runner_log(line)
        t = parse_progress(line)
        if t is not None:
            self._on_runner_tick(t.phase, t.done, t.total, t.filename)

    def _on_names_checked(self, ok: bool):
        """Show what the check found, and keep it only when the user agrees."""
        looked = self._names.found
        if not looked:
            QMessageBox.warning(self, "Check the names",
                                "Stopped before any picture was checked." if self._caption_stopped
                                else "The check failed. The log on the Dataset tab says why.")
            return
        new = whos_who.names_found(self._folder_path, looked)
        unsure = sum(len(j["solos"]) > len(looked[j["image"]])
                     for j in whos_who.names_jobs(self._folder_path) if j["image"] in looked)
        text = f"{len(looked)} picture(s) checked." + (
            f"\n{unsure} still have somebody it can't tell. They are in Who's who." if unsure else "")
        stopped = "" if ok else "\nIt stopped before the end."
        if not new:
            QMessageBox.information(self, "Check the names", text + stopped
                                    + "\n\nIt found no names to add or change.")
            return
        lines = [f"{Path(i).name}: {', '.join(new[i][n] for n in sorted(new[i]))}" for i in new]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Check the names")
        box.setTextFormat(Qt.PlainText)
        box.setText(f"{text}{stopped}\n\nNew or changed names in {len(new)} picture(s):\n\n"
                    + "\n".join(lines[:12])
                    + (f"\nand {len(lines) - 12} more" if len(lines) > 12 else "")
                    + "\n\nThose pictures need their boxes and descriptions made again, about a "
                    "minute each. Captions you typed by hand are left alone.")
        now = box.addButton("Keep and remake them now", QMessageBox.AcceptRole)
        later = box.addButton("Keep, remake on the next run", QMessageBox.ActionRole)
        box.addButton("Don't keep", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() not in (now, later):
            return
        whos_who.keep_names(self._folder_path, new)
        if box.clickedButton() is now:
            self._remake(list(new))

    def _remake(self, images: list):
        """Boxes again for these pictures, and descriptions for the ones not typed by hand."""
        job = self._build_caption_job(cp.KEEP)
        chain = ["layout"] + [s for s in job.chain if s in ("describe", "combine")]
        self._auto_mode = False
        self._start_runner_or_warn(replace(job, chain=chain, only=images, keep_typed=True))

    def _may_rewrite(self, path: str, first: str = "") -> bool:
        """Ask before names are kept, or a caption typed by hand is replaced."""
        by_hand = named_captions.edited_by_hand(path)
        if not first and not by_hand:
            return True
        ask = QMessageBox(QMessageBox.Question, "Rerun names", first + (
            "You changed this picture's caption by hand. It will be replaced.\n\n"
            if by_hand else "") + "Go on and write the description again?",
            QMessageBox.Yes | QMessageBox.No, self._editor)
        ask.setTextFormat(Qt.PlainText)
        return ask.exec() == QMessageBox.Yes

    def _on_names_looked(self, ok: bool):
        self._end_runner_ui()
        self._process_btn.setEnabled(True)
        self._phase_label.setText("Idle")
        if self._names_set:
            self._names_set = False
            self._on_names_checked(ok)
            return
        path = self._names_path
        found = self._names.found.get(path)
        if not ok or found is None or self._editor is None:
            self._names_done("Stopped." if self._caption_stopped else
                             "The look at the names failed. The log on the Dataset tab says why.")
            return
        self._editor.show_image(path)
        pane = self._editor.boxes()
        left = [n for n in whos_who.names_job(self._folder_path, path)["solos"]
                if n not in found.values()]
        sure = "\n".join(f"{i + 1}  {found[i]}" for i in sorted(found))
        if left:
            if found:
                pane.apply_names(found)
            self._names_done((f"Found {', '.join(found[i] for i in sorted(found))}. " if found
                              else "") + f"Still can't tell which one is {' or '.join(left)}. "
                             "Pick them from the lists, then press Rerun names.")
        elif self._may_rewrite(path, f"The numbers are the boxes on the picture:\n\n{sure}\n\n"):
            pane.apply_names(found)
            self._describe_named(path)
        else:
            self._names_done("Nothing was changed.")

    def _describe_named(self, path: str):
        """Make this one picture's boxes again if its names changed, then its description."""
        self._names_path = path
        job = self._build_caption_job(cp.KEEP)
        chain = ["layout"] + [s for s in job.chain if s in ("describe", "combine")]
        self._auto_mode = False
        self._editor.boxes().set_looking(True, "Writing the description again with the names…")
        if not self._start_runner_or_warn(replace(job, chain=chain, only=[path])):
            self._names_done("It couldn't start. The log on the Dataset tab says why.")

    def _names_done(self, note: str):
        path, self._names_path = self._names_path, ""
        if self._editor is None:
            return
        if not note:
            wrong = dict(named_captions.to_check(self._folder_path)).get(Path(path).name)
            note = (f"The new description still needs a look: {wrong}." if wrong else
                    "Done. The description was written again with the names. See Caption.")
        shown = self._editor.image_name() == Path(path).name
        self._editor.boxes().set_looking(False, note if shown else f"{Path(path).name}: {note}")

    def _on_editor_closed(self, _result):
        self._editor.deleteLater()
        self._editor = None

    def _on_modal_caption_saved(self, txt_path: str, text: str):
        for card in self._cards:
            if card.txt_path == txt_path:
                card.refresh_caption(text)
                break

    def _on_modal_cast_changed(self, name: str):
        if self._folder_path:
            characters_mod.save(self._folder_path, self._characters)
        count = len(characters_mod.explicit_tokens_for_image(self._characters, name))
        for card in self._cards:
            if Path(card._image_path).name == name:
                card.set_cast_count(count)
                break
        self.characters_changed.emit()

    def _open_cast_dialog(self, image_path: str):
        name = Path(image_path).name
        entry = self._characters.assignments.get(name, {"present": [], "oneoffs": []})
        present = set(entry.get("present", []))
        oneoffs = list(entry.get("oneoffs", []))

        dlg = QDialog(self)
        dlg.setWindowTitle(f"Characters in {name}")
        dlg.setMinimumWidth(420)
        v = QVBoxLayout(dlg)

        v.addWidget(QLabel("Tick the roster characters present in this image:"))
        checks = []
        if self._characters.roster:
            for c in self._characters.roster:
                cb = QCheckBox(f"{c.token}  —  {c.description}" if c.description else c.token)
                cb.setChecked(c.token in present)
                v.addWidget(cb)
                checks.append((c.token, cb))
        else:
            v.addWidget(QLabel("(No roster yet — add characters in the Characters group above.)"))

        v.addWidget(QLabel("One-off character for this image only (optional):"))
        oneoff_row = QHBoxLayout()
        oneoff_tok = QLineEdit(oneoffs[0]["token"] if oneoffs else "")
        oneoff_tok.setPlaceholderText("token")
        oneoff_tok.setFixedWidth(140)
        oneoff_desc = QLineEdit(oneoffs[0]["description"] if oneoffs else "")
        oneoff_desc.setPlaceholderText("recognition description")
        oneoff_row.addWidget(oneoff_tok)
        oneoff_row.addWidget(oneoff_desc, 1)
        v.addLayout(oneoff_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        v.addWidget(buttons)

        if dlg.exec() != QDialog.Accepted:
            return

        new_present = [tok for tok, cb in checks if cb.isChecked()]
        new_oneoffs = []
        if oneoff_tok.text().strip():
            new_oneoffs.append({"token": oneoff_tok.text().strip(),
                                "description": oneoff_desc.text().strip()})
        self._characters.assignments[name] = {"present": new_present, "oneoffs": new_oneoffs}
        if self._folder_path:
            characters_mod.save(self._folder_path, self._characters)
        count = len(characters_mod.explicit_tokens_for_image(self._characters, name))
        for card in self._cards:
            if Path(card._image_path).name == name:
                card.set_cast_count(count)
                break
        self.characters_changed.emit()

    def _step_status_counts(self, folder: str = None) -> dict:
        """Count images (one per stem) that have a non-empty .tags/.nl/.txt sidecar."""
        folder = folder or self._folder_path
        counts = {"tags": 0, "nl": 0, "txt": 0, "total": 0}
        p = Path(folder) if folder else None
        if not p or not p.is_dir():
            return counts
        seen = set()
        for f in sorted(p.iterdir()):
            if f.suffix.lower() not in WORKFLOW_IMAGE_EXTS or f.stem in seen:
                continue
            seen.add(f.stem)
            counts["total"] += 1
            for ext, key in ((".tags", "tags"), (".nl", "nl"), (".txt", "txt")):
                side = f.with_suffix(ext)
                try:
                    if side.is_file() and side.stat().st_size > 0:
                        counts[key] += 1
                except OSError:
                    pass
        return counts

    @staticmethod
    def _should_prompt_naming(has_roster: bool, enabled: bool) -> bool:
        """Prompt to name characters only when prompting is enabled and no roster exists yet."""
        return bool(enabled) and not has_roster

    def _open_tagger_dialog(self):
        if not self._folder_path:
            QMessageBox.warning(self, "No Dataset", "Please load a dataset folder first.")
            return
        if not self._sdscripts_path:
            QMessageBox.warning(self, "No sd-scripts", "Set the sd-scripts path in the Setup tab first.")
            return
        if self._captioning_blocked():
            QMessageBox.information(self, "Tagger Running", self._busy_message())
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Auto-Tag with WD14 Tagger")
        dlg.setMinimumWidth(480)
        layout = QVBoxLayout(dlg)
        layout.setSpacing(12)

        # Model selection
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        model_combo = QComboBox()
        for label, _, _onnx in TAGGER_MODELS:
            model_combo.addItem(label)
        _saved_idx, _saved_thr, _saved_ow = read_tagger_defaults()
        model_combo.setCurrentIndex(_saved_idx)
        model_row.addWidget(model_combo, 1)
        layout.addLayout(model_row)

        # Threshold
        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("Confidence threshold:"))
        thresh_spin = QDoubleSpinBox()
        thresh_spin.setRange(0.10, 0.90)
        thresh_spin.setSingleStep(0.05)
        thresh_spin.setValue(_saved_thr)
        thresh_spin.setDecimals(2)
        thresh_row.addWidget(thresh_spin)
        thresh_row.addWidget(QLabel("(lower = more tags, higher = fewer tags)"))
        thresh_row.addStretch()
        layout.addLayout(thresh_row)

        # Overwrite
        overwrite_chk = QCheckBox("Overwrite existing captions")
        overwrite_chk.setChecked(_saved_ow)
        layout.addWidget(overwrite_chk)

        info = QLabel(
            f"Will tag <b>{len(self._image_data)}</b> images in:<br>"
            f"<code>{self._folder_path}</code><br><br>"
            "The model will be downloaded from HuggingFace on first use (~400MB)."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Start Tagging")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.Accepted:
            return

        _s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        _s.setValue("tagger_model_index", model_combo.currentIndex())
        _s.setValue("tagger_threshold", thresh_spin.value())
        _s.setValue("tagger_overwrite", overwrite_chk.isChecked())

        _, model_id, use_onnx = TAGGER_MODELS[model_combo.currentIndex()]
        threshold = thresh_spin.value()
        overwrite = overwrite_chk.isChecked()

        self._tagger_log.setVisible(True)
        self._tagger_log.clear()
        self._tagger_log.append("⚠ Do not close the app while tagging/downloading is in progress.\n")
        self._autotag_btn.setEnabled(False)
        self._autotag_btn.setText("Tagging…")

        self._tagger.start(
            sdscripts_path=self._sdscripts_path,
            image_folder=self._folder_path,
            model_id=model_id,
            threshold=threshold,
            skip_existing=not overwrite,
            use_onnx=use_onnx,
        )
        self._begin_caption(self._tagger)

    def _start_tag_with_defaults(self):
        """Start auto-tagging with saved settings (no dialog). Reused by Process."""
        model_index, threshold, overwrite = read_tagger_defaults()
        _, model_id, use_onnx = TAGGER_MODELS[model_index]
        self._tagger_log.setVisible(True)
        self._tagger_log.clear()
        self._tagger_log.append("⚠ Do not close the app while tagging/downloading is in progress.\n")
        self._autotag_btn.setEnabled(False)
        self._autotag_btn.setText("Tagging…")
        self._tagger.start(
            sdscripts_path=self._sdscripts_path,
            image_folder=self._folder_path,
            model_id=model_id,
            threshold=threshold,
            skip_existing=not overwrite,
            use_onnx=use_onnx,
        )
        self._begin_caption(self._tagger)

    def _on_tagger_log(self, line: str):
        self._tagger_log.append(line)
        self._tagger_log.verticalScrollBar().setValue(
            self._tagger_log.verticalScrollBar().maximum()
        )
        tick = parse_progress(line)
        if tick is not None:
            self._phase_label.setText(tick.phase)
            self._caption_bar.setRange(0, tick.total)
            self._caption_bar.setValue(tick.done)
            self._caption_file.setText(tick.filename)
            self._set_processing_frame(tick.filename)
            self._show_landed_draft(_PHASE_TO_STEP.get(tick.phase), tick.filename)
            self.caption_tick.emit(tick.phase, tick.done, tick.total)

    def _on_tagger_finished(self, success: bool):
        self._autotag_btn.setEnabled(True)
        self._autotag_btn.setText("Tag")
        written = self._end_caption()
        self._refresh_step_status()
        if self._caption_stopped:
            QMessageBox.information(self, "Stopped", "Captioning stopped. Captions completed so far are kept.")
            return
        if success:
            QMessageBox.information(
                self, "Tagging Complete",
                f"Tagged successfully and merged into {written} caption file(s).\n"
                "Tags now appear in the caption boxes and will be used for training."
            )
            self._maybe_prompt_name_characters()
        else:
            QMessageBox.warning(self, "Tagging Failed", "The tagger exited with an error. Check the log above.")

    def _on_image_delete_requested(self, image_path: str):
        """Trash-can click: send the image and its caption files to the Recycle Bin and
        drop just its card. No confirm — culling is routine, and the Recycle Bin is the
        undo. Rebuilding the whole gallery took ~10 s on a 300-image set, so only a
        stem twin (hero.png + hero.jpg, whose DOUBLE badges change) reloads it."""
        from core import recycle
        p = Path(image_path)
        stem_twins = recycle.stem_twins(p)
        try:
            recycle.recycle_picture(p)
        except OSError as e:
            QMessageBox.warning(self, "Delete Failed", f"Could not delete file:\n{e}")
            return
        if stem_twins:
            self._load_images()
        else:
            self._drop_card(p.name)
            self.dataset_loaded.emit(self._folder_path, len(self._image_data))

    def _on_pictures_removed(self, removed: list):
        """The box step sent pictures to the Recycle Bin. Not announced as a dataset load:
        that puts the saved settings back, and this can be moments before training."""
        for path in removed:
            self._drop_card(Path(path).name)
        self._boxes_removed = len(removed)
        self.pictures_removed.emit(self._folder_path, len(self._image_data))

    def _drop_card(self, name: str):
        """Remove one image's card and refresh the counts, without rebuilding the gallery."""
        if self._editor is not None:
            self._editor.drop_picture(name)
        card = self._cards_by_name.pop(name, None)
        if card is None:
            return
        if card is self._processing_card:
            self._processing_card = None
        self._cards.remove(card)
        self._gallery_layout.removeWidget(card)
        card.setParent(None)
        card.deleteLater()
        self._image_data = [d for d in self._image_data
                            if Path(d["image_path"]).name != name]
        count = len(self._image_data)
        self._count_label.setText(f"Image count: {count}")
        set_name = Path(self._folder_path).name if self._folder_path else ""
        self._set_name_label.setText(
            f"Set · {set_name} · {count} images" if set_name else "No set loaded")
        self._apply_filter()
        self._refresh_step_status()
