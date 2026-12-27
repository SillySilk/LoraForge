from PySide6.QtCore import Qt, QSize, QSettings, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ui.home_tab import HomeTab
from ui.setup_tab import SetupTab
from ui.dataset_tab import DatasetTab
from ui.characters_tab import CharactersTab
from ui.train_tab import TrainTab
from ui.batch_tab import BatchTab
from ui.caption_tab import CaptionTab
from ui.progress_rail import ProgressRail
from ui.painting import Painting
from utils.styles import asset_url, icon


class NavButton(QPushButton):
    """Sidebar item: icon and label, collapsible.

    Collapsing hides the label and centres the icon so the sidebar becomes a
    68px icon-only rail.
    """

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setObjectName("af_nav")
        self.setCheckable(False)
        self._selected = False
        self._label = text
        self.setFixedHeight(44)
        self.setFlat(True)
        self.setCursor(Qt.PointingHandCursor)

    def set_selected(self, selected: bool):
        self._selected = selected
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def set_collapsed(self, collapsed: bool):
        self.setText("" if collapsed else self._label)
        self.setToolTip(self._label.strip() if collapsed else "")


def _compose_lines(payload) -> list:
    """Body text for the update popup, top to bottom. Version line only when the
    remote __version__ actually moved; commits-behind only when ahead_by is known."""
    lines = []
    if payload.get("remote_version"):
        lines.append(f"LoRA Forge v{payload['remote_version']} is available.")
    have = f"You have v{payload['local_version']}"
    if payload.get("ahead_by"):
        have += f" — {payload['ahead_by']} commits behind."
    else:
        have += "."
    lines.append(have)
    if payload.get("latest_subject"):
        lines.append("")
        lines.append(f"Latest: {payload['latest_subject']}")
    lines.append("")
    lines.append("Your sets, settings, datasets and models are untouched.")
    return lines


class UpdateAvailableDialog(QDialog):
    """Startup 'update available' popup with a per-commit 'don't show again' checkbox.
    After exec(): .do_update and .dont_show_again carry the user's choice."""

    def __init__(self, payload, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Update available")
        self.do_update = False
        self.dont_show_again = False
        lay = QVBoxLayout(self)
        for line in _compose_lines(payload):
            lay.addWidget(QLabel(line))
        self._skip_check = QCheckBox("Don't show me this update again")
        lay.addWidget(self._skip_check)
        buttons = QDialogButtonBox()
        dismiss = buttons.addButton("Dismiss", QDialogButtonBox.RejectRole)
        update = buttons.addButton("Update", QDialogButtonBox.AcceptRole)
        update.setObjectName("btn_start")
        dismiss.clicked.connect(self._on_dismiss)
        update.clicked.connect(self._on_update)
        lay.addWidget(buttons)

    def _on_update(self):
        self.do_update = True
        self.dont_show_again = self._skip_check.isChecked()
        self.accept()

    def _on_dismiss(self):
        self.do_update = False
        self.dont_show_again = self._skip_check.isChecked()
        self.reject()


class MainWindow(QMainWindow):
    # Updater worker threads → UI (queued back onto the main thread)
    _update_check_done = Signal(str)            # remote version ("" = unreachable)
    _update_apply_done = Signal(str, bool, str)  # (version, requirements_changed, error)
    _startup_update_ready = Signal(object)       # payload dict from build_update_decision, or None
    _startup_update_applied = Signal(bool, str)  # (requirements_changed, error) — version-agnostic

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LoRA Forge")
        self.setMinimumSize(1100, 720)
        self.resize(1280, 800)
        self._update_busy = False

        from core import train_presets
        self._preset_name = train_presets.DEFAULT_NAME  # "Person"

        self._build_ui()
        self._connect_signals()

        # Initialise train tab environment + defaults from saved settings
        self._sync_environment_to_train()
        self._train_tab.apply_defaults(self._setup_tab.get_app_settings())
        self._restore_model()

        # Offer to recover a run that was interrupted (crash/kill) last session.
        # The per-run output/<lora>/run.json manifest is tried first (it survives a
        # copied/moved output folder or a second run started on top of an old one);
        # sets.interrupted_run()'s single global marker is the fallback for installs
        # that predate the manifest.
        from core import run_manifest, sets
        rd = run_manifest.find_resumable(self._setup_tab.get_output_dir())
        if rd is None:
            rd = sets.interrupted_run()
        if rd is not None:
            self._train_tab.show_recovery_banner(rd)

        self._startup_update_ready.connect(self._on_startup_update_ready)
        self._maybe_check_updates_at_startup()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Central widget with horizontal layout
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---- Sidebar: name, nav, pinned Setup + version; collapses to a 68px rail ----
        sidebar = QWidget()
        sidebar.setObjectName("af_sidebar")
        self._sidebar = sidebar
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(12, 16, 12, 12)
        sidebar_layout.setSpacing(4)

        brand = QHBoxLayout()
        self._wordmark = QLabel("LoRA Forge")
        self._wordmark.setObjectName("af_wordmark")
        brand.addWidget(self._wordmark)
        self._collapse_btn = QPushButton()
        self._collapse_btn.setObjectName("af_collapse_btn")
        self._collapse_btn.setFixedSize(32, 32)
        self._collapse_btn.setCursor(Qt.PointingHandCursor)
        self._collapse_btn.clicked.connect(self._toggle_sidebar)
        brand.addWidget(self._collapse_btn)
        sidebar_layout.addLayout(brand)
        sidebar_layout.addSpacing(14)

        # Primary nav. Setup is pinned at the bottom (set-once concern), stack index 1.
        self._nav_buttons = []  # list of (NavButton, stack_index)
        nav_items = [
            ("Home", 0, "home"),
            ("Dataset", 2, "dataset"),
            ("Characters", 3, "characters"),
            ("Train", 4, "train"),
            ("Batch", 5, "batch"),
            ("Caption", 6, "caption"),
        ]
        for label, index, icon_name in nav_items:
            btn = NavButton(label)
            btn.setIcon(icon(icon_name))
            btn.setIconSize(QSize(20, 20))
            btn.clicked.connect(lambda checked=False, i=index: self._switch_tab(i))
            sidebar_layout.addWidget(btn)
            self._nav_buttons.append((btn, index))

        sidebar_layout.addStretch()

        gear = NavButton("Setup")
        gear.setIcon(icon("setup"))
        gear.setIconSize(QSize(20, 20))
        gear.clicked.connect(lambda checked=False: self._switch_tab(1))
        sidebar_layout.addWidget(gear)
        self._nav_buttons.append((gear, 1))

        from core.version import __version__
        self._ver_label = QLabel(f"Version {__version__}")
        self._ver_label.setObjectName("af_ver")
        self._ver_label.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(self._ver_label)

        root_layout.addWidget(sidebar)

        # Restore the persisted collapse state.
        self._sidebar_collapsed = False
        try:
            self._sidebar_collapsed = QSettings().value(
                "ui/sidebar_collapsed", False, type=bool)
        except Exception:
            self._sidebar_collapsed = False

        # ---- Content area (painted header + stack) ----
        content = QWidget()
        content.setObjectName("app_bg")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        # Titles sit on the painting's open sky, so they are ink, not cream.
        self._header = Painting(QPixmap(asset_url("anvil.webp")))
        hb = QVBoxLayout(self._header)
        hb.setContentsMargins(28, 0, 28, 0)
        hb.setSpacing(2)
        hb.addStretch()
        self._header_title = QLabel("Home")
        self._header_title.setObjectName("af_screen_title")
        hb.addWidget(self._header_title)
        self._header_lead = QLabel("")
        self._header_lead.setObjectName("af_screen_lead")
        hb.addWidget(self._header_lead)
        hb.addStretch()
        content_layout.addWidget(self._header)

        # Global Load → Name → Caption → Train rail (advisory orientation + navigation).
        # The sidebar and the per-screen header carry this now, so the rail is kept
        # (wiring intact) but hidden.
        self._rail = ProgressRail()
        self._rail.setVisible(False)
        content_layout.addWidget(self._rail)

        self._stack = QStackedWidget()
        content_layout.addWidget(self._stack)
        root_layout.addWidget(content)

        # Create tabs
        self._home_tab = HomeTab()
        self._setup_tab = SetupTab()
        self._dataset_tab = DatasetTab()
        self._characters_tab = CharactersTab()
        self._train_tab = TrainTab()
        self._batch_tab = BatchTab()
        self._caption_tab = CaptionTab()

        self._stack.addWidget(self._home_tab)        # index 0
        self._stack.addWidget(self._setup_tab)       # index 1
        self._stack.addWidget(self._dataset_tab)     # index 2
        self._stack.addWidget(self._characters_tab)  # index 3
        self._stack.addWidget(self._train_tab)       # index 4
        self._stack.addWidget(self._batch_tab)       # index 5
        self._stack.addWidget(self._caption_tab)     # index 6

        # There is exactly one GPU. DatasetTab captioning, TrainTab training, and
        # BatchTab's own CaptionRunner + TrainingProcess can each seize it, and none
        # of them knows about the others. MainWindow is the arbiter: inject a
        # reason-returning busy check into each tab, naming the OTHER two surfaces
        # (never itself -- self-collision is already handled by each tab's own
        # guards) so every start path can refuse instead of colliding on the GPU.
        def _busy_except(tab):
            def check():
                if tab is not self._batch_tab and self._batch_tab.is_running():
                    return "a batch run is in progress"
                if tab is not self._dataset_tab and self._dataset_tab._captioning_busy():
                    return "captioning is in progress"
                if tab is not self._train_tab and self._train_tab.is_training():
                    return "training is in progress"
                if tab is not self._caption_tab and self._caption_tab.is_busy():
                    return "single-image captioning is in progress"
                return None
            return check

        for tab in (self._dataset_tab, self._train_tab, self._batch_tab, self._caption_tab):
            tab.set_gpu_busy_check(_busy_except(tab))
        # Consolidate renames the set's files: refused while anything is reading them.
        self._characters_tab.set_busy_check(_busy_except(self._characters_tab))

        # ---- Status bar ----
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready")

        # Select first tab
        self._switch_tab(0)

        # Apply any persisted sidebar collapse state.
        self._apply_sidebar_collapsed()

    # ------------------------------------------------------------------
    # Signal connections
    # ------------------------------------------------------------------

    def _connect_signals(self):
        # When dataset is loaded, sync to train tab
        self._dataset_tab.dataset_loaded.connect(self._on_dataset_loaded)
        self._dataset_tab.pictures_removed.connect(self._on_pictures_removed)
        self._dataset_tab.set_resolution_source(self._train_tab.resolution)

        # Progress rail: navigation + readiness refresh on every step-changing event.
        self._rail.navigate.connect(self._on_rail_navigate)
        self._dataset_tab.dataset_loaded.connect(lambda *_: self._refresh_rail())
        self._dataset_tab.characters_changed.connect(self._refresh_rail)
        self._dataset_tab.caption_finished.connect(self._refresh_rail)
        # Fresh captions → fill the (empty) sample-prompt box so previews launch with
        # real dataset prompts; load-time autofill fires before captions exist.
        self._dataset_tab.caption_finished.connect(
            self._train_tab.refresh_sample_prompts_from_captions)
        self._dataset_tab.auto_caption_finished.connect(
            self._train_tab.refresh_sample_prompts_from_captions)
        # Home's stage chips: per-caption ticks while an engine runs, authoritative
        # sidecar counts the moment each step lands.
        self._dataset_tab.caption_tick.connect(self._home_tab.apply_caption_tick)
        self._dataset_tab.caption_stage_started.connect(self._home_tab.apply_stage_started)
        self._dataset_tab.caption_finished.connect(
            lambda: self._home_tab.set_stage_counts(
                *self._dataset_tab.caption_stage_counts()))
        self._characters_tab.characters_changed.connect(self._refresh_rail)
        self._train_tab.subject_type_changed.connect(self._refresh_rail)
        # Describe passes name the subject by trigger only for a character LoRA.
        self._train_tab.subject_type_changed.connect(
            lambda: self._dataset_tab.set_subject_type(self._train_tab.get_subject_type()))
        self._dataset_tab.set_subject_type(self._train_tab.get_subject_type())
        # Live OPTIMIZER tile: the Train Presets modal floats over Home, so reflect
        # preset flips immediately rather than waiting for the next full refresh.
        self._train_tab.optimizer_changed.connect(
            lambda label: self._home_tab.set_train_summary(optimizer=label))
        # Closing a Presets/Step Calculator modal re-pulls the whole Home summary
        # (steps, dim/alpha, optimizer) — it used to go stale until the next tab switch.
        self._home_tab.presets_closed.connect(
            lambda: self._home_tab.refresh(self._collect_home_context()))

        # When setup settings change, sync to train tab
        self._setup_tab.settings_changed.connect(self._sync_environment_to_train)

        # The PyTorch probe finishes a couple of seconds after launch — redraw Home's
        # health row when it lands rather than waiting for a tab switch.
        self._setup_tab.pytorch_status_changed.connect(
            lambda: self._home_tab.refresh(self._collect_home_context()))

        # Train tab status messages
        self._train_tab.status_message.connect(self._status_bar.showMessage)

        # Add-to-batch from the Train tab populates the Batch queue
        self._train_tab.add_to_batch_requested.connect(self._batch_tab.add_run)

        # Home's "Add to batch" (Lever band) queues the current cockpit-mirrored run
        self._home_tab.add_to_batch_requested.connect(self._train_tab.add_current_to_batch)

        # Loading a set restores its dataset + trigger into the Dataset tab
        self._train_tab.load_set_requested.connect(self._on_load_set_requested)

        # Characters tab <-> Dataset tab two-way resync (shared per-folder JSON)
        self._characters_tab.characters_changed.connect(self._dataset_tab.reload_characters)
        self._dataset_tab.characters_changed.connect(self._characters_tab.reload_characters)
        self._characters_tab.status_message.connect(self._status_bar.showMessage)
        # Fix-names on the Characters tab re-combines the .txt so names land in the prompt
        self._characters_tab.names_validated.connect(self._dataset_tab.rebuild_captions_after_naming)
        self._characters_tab.dataset_renamed.connect(self._on_dataset_renamed)
        # "Name your characters?" prompt after tagging jumps to the Characters tab
        self._dataset_tab.open_characters_requested.connect(lambda: self._switch_tab(3))

        # PRESET button on the Set card → the picker (MainWindow owns preset data)
        self._home_tab.preset_pick_requested.connect(self._open_preset_picker)
        self._advanced_panel = None
        self._home_tab.advanced_settings_requested.connect(self._open_advanced_settings)
        self._home_tab.free_memory_requested.connect(self._free_memory)
        self._home_tab.compare_requested.connect(self._open_compare)
        self._batch_tab.run_done.connect(self._on_batch_run_done)
        # Queued runs (Batch, Style + Characters) preview on the Train tab too.
        self._batch_tab.training_watch.connect(
            lambda on: self._train_tab.follow_batch_samples(self._batch_tab.samples_dir)
            if on else self._train_tab.unfollow_batch_samples())
        self._compare_root = None        # sets/ root for comparison records (tests: tmp)
        self._comparisons_shown = set()
        self._train_tab.config_overrides_changed.connect(self._home_tab.set_advanced_count)
        self._train_tab.config_overrides_changed.connect(
            lambda _n: self._refresh_home_summary())
        # More → Preview config files → the same config preview the Options modal offers
        self._home_tab.preview_config_requested.connect(self._train_tab._preview_config)

        # Setup owns the describe-model choice; Home only mirrors it.
        self._setup_tab.describe_model_changed.connect(
            self._home_tab.refresh_describe_model)

        # Dashboard quick actions
        self._home_tab.navigate.connect(self._switch_tab)
        self._home_tab.autodetect_requested.connect(self._on_home_autodetect)
        self._home_tab.recover_requested.connect(self._on_home_recover)
        self._home_tab.update_check_requested.connect(self._on_update_check)
        self._update_check_done.connect(self._show_update_result)
        self._update_apply_done.connect(self._on_update_applied)
        self._startup_update_applied.connect(self._on_startup_update_applied)

        # Home "Quick Run" cockpit → drive the real tabs (Train owns the relocated widgets)
        self._home_tab.folder_chosen.connect(self._on_home_folder_chosen)
        self._home_tab.name_changed.connect(self._train_tab.set_lora_name)
        self._home_tab.trigger_changed.connect(self._on_home_trigger_changed)
        self._home_tab.prefix_changed.connect(self._dataset_tab.set_prefix)
        self._home_tab.model_changed.connect(self._train_tab.set_model)
        self._home_tab.caption_style_changed.connect(self._on_home_caption_style)
        self._home_tab.whos_who_requested.connect(self._open_whos_who)
        self._train_tab.box_captions_changed.connect(self._on_box_captions_changed)
        self._dataset_tab.caption_finished.connect(self._show_box_captions)
        self._dataset_tab.dataset_loaded.connect(lambda *_: self._show_box_captions())
        self._train_tab.model_changed.connect(self._on_model_changed)
        self._train_tab.caption_style_changed.connect(self._on_train_caption_style)
        self._home_tab.prefix_changed.connect(self._train_tab.set_quality_prefix)
        self._home_tab.type_changed.connect(self._on_home_type_changed)
        self._home_tab.anchor_changed.connect(self._characters_tab.set_style_anchor)
        self._home_tab.run_requested.connect(self._on_home_run)
        self._home_tab.cast_run_requested.connect(self._on_home_cast_run)
        # Pillar primary buttons drive the real engines (options live in the modals).
        self._home_tab.run_caption_requested.connect(self._dataset_tab._process_clicked)
        self._home_tab.start_train_requested.connect(
            lambda: self._train_tab._start_training(confirm=True))
        # Stop rides next to Start on the front; Train's engine owns the confirm dialog.
        self._home_tab.stop_train_requested.connect(self._train_tab._stop_training)
        self._home_tab.pause_train_requested.connect(self._train_tab._toggle_pause)
        self._train_tab.training_active.connect(self._home_tab.set_training_active)
        self._train_tab.training_paused.connect(self._home_tab.set_training_paused)
        # Captioning gets the same Run/Stop pair on the Caption pillar.
        self._home_tab.stop_caption_requested.connect(self._dataset_tab.stop_captioning)
        self._dataset_tab.captioning_active.connect(self._home_tab.set_captioning_active)
        # The Step Calculator lives on Home now; its subject combo drives the Style @anchor
        # field's visibility (only meaningful for Style runs).
        self._train_tab.subject_type_changed.connect(self._sync_home_anchor_visibility)
        # Caption + training controls are relocated from the Dataset/Train tabs onto Home
        # (single source of truth). Their buttons stay wired to their owning tab's engine, so
        # mounting is a display-only move — no rewiring. The back tabs keep only their
        # previews (Dataset: gallery; Train: progress + log + sample images).
        self._home_tab.mount_caption_controls(self._dataset_tab.caption_controls())
        self._home_tab.mount_step_calculator(self._train_tab.step_calculator())
        self._home_tab.mount_train_controls(self._train_tab.control_panel())
        # Mirror Train's progress onto Home's identical RunProgress widget
        self._train_tab.run_progress.connect(self._home_tab.apply_run_progress)
        # Headless caption chain (Home pipeline) completion → advance the pipeline
        self._dataset_tab.auto_caption_finished.connect(self._qr_caption_done)
        self._dataset_tab.captions_built.connect(self._home_tab.offer_to_save_project)
        # Caption milestones → autosave the project under the LoRA name
        self._dataset_tab.caption_stage_done.connect(self._on_caption_stage_done)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Sidebar collapse
    # ------------------------------------------------------------------

    def _toggle_sidebar(self):
        self._sidebar_collapsed = not self._sidebar_collapsed
        self._apply_sidebar_collapsed()
        try:
            QSettings().setValue("ui/sidebar_collapsed", self._sidebar_collapsed)
        except Exception:
            pass

    def _apply_sidebar_collapsed(self):
        """Switch the sidebar between the 208px full panel and the 68px icon rail."""
        collapsed = self._sidebar_collapsed
        self._sidebar.setFixedWidth(68 if collapsed else 208)
        self._collapse_btn.setIcon(icon("right" if collapsed else "left"))
        self._collapse_btn.setToolTip("Expand sidebar" if collapsed else "Collapse sidebar")
        for widget in (self._wordmark, self._ver_label):
            widget.setVisible(not collapsed)
        for btn, _ in self._nav_buttons:
            btn.set_collapsed(collapsed)

    def _switch_tab(self, index: int):
        self._stack.setCurrentIndex(index)
        for btn, idx in self._nav_buttons:
            btn.set_selected(idx == index)

        tab_names = ["Home", "Setup", "Dataset", "Characters", "Train", "Batch", "Caption"]
        leads = ["Choose a folder, caption it, then train it.",
                 "Where your models, tools and output live.",
                 "Every image in the set and its caption.",
                 "Who is in the set.",
                 "Watch a run as it happens, or pick up an old one.",
                 "Queue several sets and run them one after another.",
                 "Caption one picture on its own."]
        self._header_title.setText(tab_names[index])
        self._header_lead.setText(leads[index])
        # Home greets with more of the painting; the working screens keep it slim.
        self._header.setFixedHeight(156 if index == 0 else 100)
        self._header_title.setStyleSheet(f"font-size: {44 if index == 0 else 32}px;")
        if index == 0:
            self._home_tab.refresh(self._collect_home_context())
        self._refresh_rail()

    # ------------------------------------------------------------------
    # Training presets (intent profiles)
    # ------------------------------------------------------------------

    def _presets_store(self) -> str:
        return self._setup_tab.get_app_settings().get("train_presets_json")

    def _open_preset_picker(self):
        """List + explicit Select — nothing applies from hovering or scrolling
        (an earlier combo flipped values on stray mouse-wheel; radios that replaced
        it couldn't grow). Double-click also selects (still a deliberate act)."""
        from core import train_presets as tp
        from ui.forge_modal import ForgeModal
        from PySide6.QtWidgets import QListWidget, QListWidgetItem
        presets = tp.presets_for(self._presets_store(), self._train_tab.model())
        modal = ForgeModal(
            self, title="Training Presets",
            subtitle="Pick the training intent — nothing changes until you hit Select.",
            max_width=560)
        lst = QListWidget()
        lst.setCursor(Qt.PointingHandCursor)
        for p in presets:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, p.name)
            # Three-deck row: name / settings / the step math in small print. The
            # built-ins read identically without that last line — the exposure
            # formula IS the difference between Person, Object and Style.
            row = QWidget()
            rv = QVBoxLayout(row)
            rv.setContentsMargins(10, 7, 10, 7)
            rv.setSpacing(1)
            name_lbl = QLabel(p.name)
            name_lbl.setObjectName("label_heading")
            summ_lbl = QLabel(tp.summary_line(p))
            summ_lbl.setObjectName("label_field")
            math_lbl = QLabel(tp.formula_line(p, self._train_tab.model()))
            math_lbl.setObjectName("label_field")
            for lbl in (name_lbl, summ_lbl, math_lbl):
                rv.addWidget(lbl)
            item.setSizeHint(row.sizeHint())
            lst.addItem(item)
            lst.setItemWidget(item, row)
            if p.name == self._preset_name:
                lst.setCurrentItem(item)
        lst.setMinimumHeight(min(420, 76 * lst.count() + 12))
        modal.body.addWidget(lst)
        hint = QLabel("Add your own in Setup → Training Presets.")
        hint.setObjectName("af_eyebrow_mute")
        modal.body.addWidget(hint)
        # Bridge to the deeper knobs (optimizer/network/sample/run options) — a tester
        # looked for them here first. Same Home-owned modal, one click away.
        options_btn = modal.add_footer_button("Train Options…")
        options_btn.clicked.connect(
            lambda: (modal.close_modal(), self._home_tab.open_train_presets()))
        modal.add_footer_button("Cancel").clicked.connect(modal.close_modal)
        select_btn = modal.add_footer_button("Select", primary=True)

        def _select():
            item = lst.currentItem()
            if item is not None:
                self._apply_preset_by_name(item.data(Qt.UserRole))
            modal.close_modal()

        select_btn.clicked.connect(_select)
        lst.itemDoubleClicked.connect(lambda _i: _select())
        modal.open()

    # ------------------------------------------------------------------
    # Caption-style comparison
    # ------------------------------------------------------------------

    def _open_compare(self):
        """Queue a caption-style comparison of this set, or view a finished one."""
        from core import compare, models
        from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton
        from ui.forge_modal import ForgeModal
        current = self._train_tab.caption_style()
        modal = ForgeModal(
            self, title="Compare caption styles",
            subtitle=f"Two batch runs of this set, identical except caption style "
                     f"({compare.STYLE_LABEL[current]} vs the one you pick). The folder is "
                     "captioned with both prose and tags first when needed. When both "
                     "finish, their previews open side by side.",
            max_width=640)
        combo = QComboBox()
        for style in models.CAPTION_STYLES:
            if style != current:
                combo.addItem(compare.STYLE_LABEL[style], style)
        modal.body.addWidget(combo)
        name = self._train_tab._lora_name_edit.text().strip()
        past = [e for e in compare.load_all(root=self._compare_root) if e.get("set") == name]
        for entry in past[:8]:
            row = QHBoxLayout()
            styles = " vs ".join(compare.STYLE_LABEL.get(r["style"], r["style"])
                                 for r in entry["runs"])
            lbl = QLabel(f"{entry.get('created', '')} — {styles}")
            lbl.setObjectName("label_field")
            view = QPushButton("View")
            view.setObjectName("af_btn_ghost")
            view.clicked.connect(lambda _c=False, g=entry["id"]: (
                modal.close_modal(), self._show_comparison(g)))
            row.addWidget(lbl, 1)
            row.addWidget(view)
            modal.body.addLayout(row)
        modal.add_footer_button("Cancel").clicked.connect(modal.close_modal)
        queue = modal.add_footer_button("Queue comparison", primary=True)
        queue.clicked.connect(
            lambda: self._queue_comparison(combo.currentData()) and modal.close_modal())
        modal.open()

    def _queue_comparison(self, other_style: str) -> bool:
        from core import compare
        from core.batch import resolve_sample_prompts
        rd, msg = self._train_tab.build_run_definition()
        if rd is None:
            QMessageBox.warning(self, "Compare caption styles", msg)
            return False
        prompts = resolve_sample_prompts(rd)
        if not prompts:
            QMessageBox.warning(
                self, "Compare caption styles",
                "Write at least one sample prompt (Train options → Sample previews) or "
                "caption the set first: both runs preview the same prompts.")
            return False
        from core import caption_policy as cp
        foreign = cp.scan(rd.dataset_folder).foreign
        if foreign and QMessageBox.question(
                self, "Compare caption styles",
                f"{foreign} caption(s) in this folder were not written by LoRA Forge "
                "(hand-written or from another tool). Each comparison run rebuilds every "
                "caption in its own style, so those will be replaced. Existing prose "
                "descriptions and tags are kept. Continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return False
        try:
            run_a, run_b, entry = compare.plan(rd, other_style, prompts)
        except ValueError as e:
            QMessageBox.warning(self, "Compare caption styles", str(e))
            return False
        compare.record(entry, root=self._compare_root)
        self._batch_tab.add_run(run_a)
        self._batch_tab.add_run(run_b)
        self._status_bar.showMessage(
            "Queued 2 comparison runs — start the batch to run them.", 10000)
        return True

    def _comparison_statuses(self, entry: dict) -> dict:
        from core.batch import DONE, FAILED
        names = {r["name"] for r in entry["runs"]}
        out = {}
        for run in self._batch_tab.runs():
            if run.lora_name in names and run.compare_group == entry["id"]:
                out[run.lora_name] = ("done" if run.status == DONE else
                                      "failed" if run.status == FAILED else "pending")
        return out

    def _on_batch_run_done(self, run, ok: bool):
        """Open the comparison when its second run finishes (once per comparison)."""
        from core import compare
        group = getattr(run, "compare_group", "")
        if not group or group in self._comparisons_shown:
            return
        entry = compare.find(group, root=self._compare_root)
        if entry is None:
            return
        statuses = self._comparison_statuses(entry)
        if len(statuses) == 2 and "pending" not in statuses.values():
            self._comparisons_shown.add(group)
            self._show_comparison(group)

    def _show_comparison(self, group_id: str):
        from core import compare
        from ui.compare_view import CompareView
        from ui.forge_modal import ForgeModal
        entry = compare.find(group_id, root=self._compare_root)
        if entry is None:
            return
        names = {r["name"] for r in entry["runs"]}
        shipped = {r.lora_name: r.shipped_epoch for r in self._batch_tab.runs()
                   if r.lora_name in names and getattr(r, "shipped_epoch", 0)}
        rows = compare.final_previews(entry, self._train_tab._output_dir,
                                      self._comparison_statuses(entry), shipped)
        modal = ForgeModal(self, title="Caption style comparison",
                           subtitle="Same prompts, same seeds — only the caption style differs.",
                           max_width=880)
        modal.body.addWidget(CompareView(entry, rows))
        modal.add_footer_button("Close").clicked.connect(modal.close_modal)
        modal.open()

    def _free_memory(self):
        """Close the biggest other programs so the run has system memory -- after
        naming every one and asking, because anything unsaved in them is lost."""
        from core import models, run_prep, sysmem
        model = models.get(self._train_tab.model())
        target = run_prep.room_target_gb(model.engine)
        have, plan = sysmem.plan_room(target)
        if have is None:
            QMessageBox.information(self, "Free memory",
                                    "Windows would not report free memory, so nothing was closed.")
            return
        if have >= target:
            QMessageBox.information(
                self, "Free memory",
                f"There is already enough free memory for a {model.name} run "
                f"({have:.0f} GB free).")
            return
        if not plan:
            QMessageBox.information(
                self, "Free memory",
                f"A {model.name} run wants about {target:.0f} GB of system memory and "
                f"{have:.0f} GB is free (short by {target - have:.0f} GB), but no other "
                "program is holding enough to be worth closing. Raising the Windows "
                "pagefile size would give the run more room.")
            return
        lines = "\n".join(f"  • {label} — {gb:.0f} GB" for _pid, label, gb in plan)
        answer = QMessageBox.warning(
            self, "Free memory",
            f"A {model.name} run wants about {target:.0f} GB of system memory; "
            f"{have:.0f} GB is free.\n\nThese programs will be closed to free memory "
            f"for the run. Anything unsaved in them will be lost:\n\n{lines}\n\n"
            + (f"Even then it would be about {target - have - sum(g for *_x, g in plan):.0f} GB "
               "short.\n\n" if have + sum(g for *_x, g in plan) < target else "")
            + "Close them now?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        closed = [label.split(" (PID")[0] for pid, label, _gb in plan if sysmem.close_tree(pid)]
        now = sysmem.available_commit_gb()
        free_text = f" — {now:.0f} GB free now" if now is not None else ""
        self._status_bar.showMessage(
            ("Closed " + ", ".join(closed) if closed else "Nothing could be closed")
            + free_text + ".", 10000)

    def _open_advanced_settings(self):
        """Every setting the chosen model's engine will receive, editable (full control)."""
        from core import models
        from ui.advanced_settings import AdvancedSettingsPanel
        from ui.forge_modal import ForgeModal
        self._advanced_panel = None
        flat, msg = self._train_tab.base_config()
        if flat is None:
            QMessageBox.warning(self, "Advanced settings", msg)
            return
        name = models.get(self._train_tab.model()).name
        modal = ForgeModal(
            self, title=f"Advanced settings — {name}",
            subtitle="Everything the trainer will receive for this run. Changed settings "
                     "are highlighted; they apply to this run until you change model.",
            max_width=880)
        panel = AdvancedSettingsPanel(flat, self._train_tab.config_overrides(),
                                      locked=self._train_tab.locked_paths())
        modal.body.addWidget(panel)
        self._advanced_panel = panel
        self._advanced_modal = modal
        self._add_advanced_footer(modal)
        modal.closed.connect(lambda: setattr(self, "_advanced_panel", None))
        modal.open()

    def _add_advanced_footer(self, modal):
        modal.add_footer_button("Close").clicked.connect(modal.close_modal)
        modal.add_footer_button("Save as preset…").clicked.connect(
            lambda: self._save_advanced_as_preset() and modal.close_modal())
        apply_btn = modal.add_footer_button("Apply", primary=True)
        apply_btn.clicked.connect(lambda: self._apply_advanced() and modal.close_modal())

    def _apply_advanced(self) -> bool:
        """Hand the editor's changes to the run. A value that does not fit its setting
        is refused (naming it) and the editor stays open."""
        panel = self._advanced_panel
        if panel is None:
            return False
        try:
            overrides = panel.overrides()
        except ValueError as e:
            QMessageBox.warning(self, "Advanced settings",
                                f"These values don't fit their settings:\n\n{e}")
            return False
        self._train_tab.set_config_overrides(overrides)
        self._status_bar.showMessage(
            f"Advanced settings: {len(overrides)} changed for this run.", 6000)
        return True

    def _save_advanced_as_preset(self) -> bool:
        """Apply the editor's changes, then save them with the current knobs as a
        custom preset for this model."""
        from PySide6.QtWidgets import QInputDialog
        from core import train_presets as tp
        if not self._apply_advanced():
            return False
        name, ok = QInputDialog.getText(self, "Save as preset", "Preset name:")
        if not ok or not name.strip():
            return False
        train = self._train_tab
        preset = tp.TrainPreset(
            name=name, subject_type=train._lora_type_for_subject() or "character",
            optimizer=train._current_optimizer(), learning_rate=train._lr_spin.value(),
            network_dim=train._dim_spin.value(), network_alpha=train._alpha_spin.value(),
            target_steps=train.get_target_steps(), uncap_steps=train._uncap_check.isChecked(),
            model=train.model(), overrides=train.config_overrides())
        app = self._setup_tab.get_app_settings()
        try:
            app.set(tp.SETTINGS_KEY, tp.add_custom(app.get(tp.SETTINGS_KEY), preset))
        except ValueError as e:
            QMessageBox.warning(self, "Cannot save preset", str(e))
            return False
        self._preset_name = preset.name
        self._home_tab.set_preset_label(preset.name)
        self._status_bar.showMessage(f"Saved preset: {preset.name}", 6000)
        return True

    def _apply_preset_by_name(self, name: str):
        from core import train_presets as tp
        p = tp.find(self._presets_store(), name)
        if p is None:
            return
        p = tp.for_model(p, self._train_tab.model())
        self._preset_name = p.name
        self._train_tab.apply_preset(p)
        self._home_tab.set_preset_label(p.name)
        self._home_tab.refresh(self._collect_home_context())
        self._status_bar.showMessage(f"Preset: {p.name} — {tp.summary_line(p)}", 6000)

    def _refresh_rail(self):
        """Recompute the progress rail from the active dataset folder + current tab."""
        from core import workflow
        folder = self._dataset_tab.get_folder_path()
        load = workflow.dataset_state(folder)
        name = workflow.naming_state(folder)
        name["applicable"] = not self._train_tab.is_style_subject()
        caption = workflow.caption_state(folder)
        idx = self._stack.currentIndex()
        if idx == 4:
            current = "train"
        elif idx == 3:
            current = "name"
        elif idx == 2:
            current = "load" if not load["done"] else "caption"
        else:
            current = None
        self._rail.set_state({"load": load, "name": name,
                              "caption": caption, "current": current})

    def _on_rail_navigate(self, key: str):
        """Rail segment clicked: Load/Caption → Dataset, Name → Name Cast, Train → Train."""
        if key in ("load", "caption"):
            self._switch_tab(2)
        elif key == "name":
            if self._dataset_tab.get_folder_path():
                self._dataset_tab._open_name_validator()
            else:
                self._switch_tab(2)
        elif key == "train":
            self._switch_tab(4)

    def _collect_home_context(self):
        s = self._setup_tab
        try:
            torch_ok = bool(s.is_pytorch_ok())
        except Exception:
            torch_ok = False
        return {
            "sdscripts": s.get_sdscripts_path(),
            "dit": s.get_dit_path(),
            "qwen3": s.get_qwen3_path(),
            "vae": s.get_vae_path(),
            "output": s.get_output_dir(),
            "torch_ok": torch_ok,
            "dataset_folder": self._dataset_tab.get_folder_path(),
            "image_count": self._dataset_tab.get_image_count(),
            # Quick Run cockpit mirror (Train tab is the source of truth)
            "lora_name": self._train_tab.get_lora_name(),
            "trigger_word": self._dataset_tab.get_trigger_word(),
            "quality_prefix": self._dataset_tab.get_prefix(),
            "subject_type": self._train_tab.get_subject_type(),
            "preset_name": self._preset_name,
            "target_steps": self._train_tab.summary_steps(),
            "style_anchor": self._train_tab._dataset_style_anchor(),
            # live pillar readouts (Home condenses these into the two step cards)
            "caption_stage_counts": self._dataset_tab.caption_stage_counts(),
            "optimizer_label": self._train_tab.optimizer_label(),
            "net_dim": self._train_tab.network_summary()[1],
            "net_alpha": self._train_tab.network_summary()[2],
            "net_res": self._train_tab.network_summary()[3],
        }

    def _on_home_folder_chosen(self, folder: str):
        """Home picked a dataset folder — load it (cascades into Train, whose Step Calculator
        is shown on Home and auto-recalculates the suggested steps)."""
        if folder:
            self._dataset_tab.load_folder_path(folder)

    def _restore_model(self):
        """Open on the model last chosen. Stored settings can name a model this
        build no longer has; say so rather than switching silently."""
        from core import models
        from core.settings import AppSettings
        stored = AppSettings().get("model")
        if stored not in models.MODELS:
            self._status_bar.showMessage(
                f"Saved model {stored!r} is not available — using "
                f"{models.get(models.DEFAULT_MODEL).name}.")
            stored = models.DEFAULT_MODEL
        self._train_tab.set_model(stored)
        self._on_model_changed(stored)

    def _on_model_changed(self, model_id: str):
        self._home_tab.set_model(model_id)
        style = self._train_tab.caption_style()
        self._home_tab.set_caption_style(style)
        self._dataset_tab.set_caption_style(style)
        from core.settings import AppSettings
        AppSettings().set("model", model_id)
        self._show_box_captions()
        self._refresh_rail()
        self._refresh_home_summary()

    def _refresh_home_summary(self):
        """The Train pillar's optimizer tile and dim/alpha/px line follow the model:
        Krea 2 runs on its own preset, not on the Anima controls."""
        tt = self._train_tab
        opt, dim, alpha, res = tt.network_summary()
        self._home_tab.set_train_summary(optimizer=opt, dim=dim, alpha=alpha, res=res)

    def _on_train_caption_style(self, style: str):
        """A loaded set (or anything else) changed the Train tab's style."""
        self._home_tab.set_caption_style(style)
        self._dataset_tab.set_caption_style(style)

    def _fill_krea_trigger(self):
        """Krea 2 must train a word its captions contain. With no trigger set, name
        it after the LoRA *before* captioning, so the captions carry it."""
        from core import models
        from core.naming import trigger_from_lora_name
        if self._train_tab.engine() != models.ONETRAINER or self._dataset_tab.get_trigger_word():
            return
        trigger = trigger_from_lora_name(self._train_tab.get_lora_name())
        if trigger:
            self._on_home_trigger_changed(trigger)
            self._status_bar.showMessage(
                f"No trigger word set — Krea 2 needs one, so the LoRA is called {trigger!r}.")

    def closeEvent(self, event):
        """Closing mid-run would leave the trainer running and holding the GPU."""
        if self._train_tab.is_training():
            reply = QMessageBox.question(
                self, "Training is running",
                "A training run is still going. Quit and stop it?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self._train_tab.stop_for_exit()
        super().closeEvent(event)

    # ---- MOSS box captions (Home → Who's who) ----

    def _on_box_captions_changed(self, on: bool):
        from core.settings import AppSettings
        AppSettings().set("box_captions", on)
        self._show_box_captions()

    def _show_box_captions(self):
        """Mirror the switch to the Dataset tab, and the switch and progress to Home."""
        from core import whos_who
        on = self._train_tab.box_captions()
        self._dataset_tab.set_box_captions(on)
        folder = self._dataset_tab.get_folder_path()
        total = len(whos_who.pictures(folder)) if on else 0
        waiting = len(whos_who.layout_jobs(folder)) if total else 0
        self._home_tab.set_box_captions(
            self._train_tab.model() == "moss", on, total - waiting, total)

    def _open_whos_who(self):
        from core import face_match
        from core.settings import AppSettings
        from PySide6.QtWidgets import QFileDialog
        from ui.whos_who_dialog import WhosWhoDialog
        folder = self._dataset_tab.get_folder_path()
        if not folder:
            QMessageBox.warning(self, "No dataset", "Choose a dataset folder on Home first.")
            return
        app = AppSettings()
        pack = face_match.find_pack(app.get("face_pack_dir"), (
            self._setup_tab.get_moss_dit_path(), self._setup_tab.get_moss_te_path(),
            self._setup_tab.get_moss_vae_path()))
        if not pack:
            QMessageBox.information(
                self, "Face files needed",
                f"Matching faces needs InsightFace's {face_match.PACK} files "
                f"({face_match.DETECTOR} and {face_match.RECOGNISER}). Forge's face tools "
                "download them; choose the folder that holds them.")
            pack = QFileDialog.getExistingDirectory(self, "Folder with the face files")
            if not pack:
                return
            if not face_match.has_pack(pack):
                QMessageBox.warning(self, "Face files needed",
                                    f"{face_match.DETECTOR} and {face_match.RECOGNISER} are "
                                    f"not both in {pack}.")
                return
            app.set("face_pack_dir", pack)
        dialog = WhosWhoDialog(folder, pack, self._train_tab.box_captions(),
                               self._dataset_tab.get_trigger_word(), self)
        dialog.boxes_toggled.connect(self._train_tab.set_box_captions)
        dialog.check_requested.connect(lambda: self._dataset_tab.check_boxes(dialog))
        asked = []
        dialog.names_requested.connect(lambda: asked.append(True))
        dialog.exec()
        self._show_box_captions()
        if asked:
            self._dataset_tab.check_names()

    def _boxes_ready(self) -> bool:
        """Before anything unattended starts: is Who's who settled for box captions?"""
        from core import whos_who
        from core.describe_models import read_describe_defaults
        from core.moss_layout_process import layout_model_problem
        if not self._train_tab.box_captions():
            return True
        folder = self._dataset_tab.get_folder_path()
        problem = (whos_who.problem(folder, self._train_tab.get_subject_type())
                   or layout_model_problem(read_describe_defaults()[0]))
        if problem:
            QMessageBox.warning(self, "Box captions", problem)
            return False
        left = whos_who.summary(whos_who.load(folder))["unsure"]
        return not left or QMessageBox.question(
            self, "Box captions",
            f"{left} picture(s) in Who's who still have someone unnamed. They will be "
            "described from the picture without a name.\n\nGo on?") == QMessageBox.Yes

    def _on_home_caption_style(self, style: str):
        self._train_tab.set_caption_style(style)
        self._dataset_tab.set_caption_style(style)

    def _on_home_trigger_changed(self, trigger: str):
        """Front-page trigger edit → the Dataset tab (source of truth) + Train mirror."""
        self._dataset_tab.set_trigger_word(trigger)
        self._train_tab.set_trigger_word(trigger)

    def _on_home_type_changed(self, key: str):
        """Filename auto-detect on Home picked a subject type → drive the relocated Step
        Calculator (Train owns it); its subject_type_changed signal updates anchor visibility."""
        self._train_tab.set_subject_type(key)

    def _sync_home_anchor_visibility(self):
        """Show the Style @anchor (Home + Characters) only when the subject type is Style.

        Also keeps the PRESET button honest: when the subject drifts away from the
        active preset (filename auto-detect, a loaded Saved Set), the label falls back
        to the built-in intent for that subject rather than lying about what's applied.
        """
        from core import train_presets as tp
        is_style = self._train_tab.is_style_subject()
        self._home_tab.set_style_anchor_visible(is_style)
        subject = self._train_tab.get_subject_type()
        current = tp.find(self._presets_store(), self._preset_name)
        if current is None or current.subject_type != subject:
            self._preset_name = tp.builtin_for_subject(subject).name
        self._home_tab.set_preset_label(self._preset_name)
        self._characters_tab.set_anchor_gate(is_style)
        self._refresh_home_summary()    # the network defaults can follow the subject

    def _on_home_run(self):
        """Home Run → unattended pipeline: (detect names) → (caption) → train.

        Phases are decided up front (pure planner) then executed one at a time. The chain
        runs hands-off and only interrupts with a dialog on error.
        """
        from core import workflow, quick_run, characters as ch
        folder = self._dataset_tab.get_folder_path()
        if not folder:
            QMessageBox.warning(self, "No dataset", "Choose a dataset folder on Home first.")
            return
        if not self._train_tab.get_lora_name():
            QMessageBox.warning(self, "Name required",
                                "Name the LoRA first (Home → LoRA name).")
            return
        self._fill_krea_trigger()
        subject = self._train_tab.get_subject_type()
        has_roster = any(c.token.strip() for c in ch.load(folder).roster)
        if not self._boxes_ready():
            return
        from core import named_captions
        captioned = bool(workflow.caption_state(folder).get("done")) and not (
            self._train_tab.box_captions() and named_captions.work_left(folder))
        self._qr_phases = quick_run.plan_phases(subject, has_roster, captioned)
        self._home_tab.apply_run_progress({"kind": "reset"})  # zero the bar before each run
        self._switch_tab(4)  # surface the live training log + sample previews
        self._qr_advance()

    def _on_home_cast_run(self, caption: bool):
        """Home "Style + Characters": queue the main run, then one short run per named
        character (core/character_runs.py), and start the Batch line. With `caption`
        the main run captions the set first; without, the set must be captioned."""
        from core import workflow, characters as ch, character_runs, caption_policy as cp
        folder = self._dataset_tab.get_folder_path()
        if not folder:
            QMessageBox.warning(self, "No dataset", "Choose a dataset folder on Home first.")
            return
        if not self._train_tab.get_lora_name():
            QMessageBox.warning(self, "Name required", "Name the LoRA first (Home → LoRA name).")
            return
        if not self._boxes_ready():
            return
        busy = "a batch run is in progress" if self._batch_tab.is_running() \
            else self._batch_tab._gpu_busy_check()
        if busy:
            QMessageBox.warning(self, "Cannot start", f"Cannot start — {busy}.")
            return
        if not caption and not workflow.caption_state(folder).get("done"):
            QMessageBox.warning(
                self, "Not captioned",
                "Some images have no caption yet. Use Caption + Train Style + Characters, "
                "or Run Captioning first.")
            return
        self._fill_krea_trigger()
        if not any(c.token.strip() for c in ch.load(folder).roster):
            self._characters_tab.auto_detect_from_filenames()
        data = ch.load(folder)
        main, msg = self._train_tab.build_run_definition()
        if main is None:
            QMessageBox.warning(self, "Cannot start", msg)
            return
        if not caption:
            main.caption_policy = cp.KEEP
        from core import models
        auto_steps = models.get(main.model).auto_character_steps
        if models.get(main.model).auto_memory:
            # A GPU under the model's floor can never run it; say so now, not mid-queue.
            from core import moss_memory, moss_run
            try:
                moss_run.launch_plan()
            except moss_memory.MossVramError as e:
                QMessageBox.warning(self, "Cannot start", str(e))
                return
        steps = None if auto_steps else self._home_tab.character_steps()
        runs, skipped = character_runs.plan(
            main, data, character_runs.image_names(folder), steps)
        uncaptioned = [r.character_token for r in runs if not caption and not r.character_source
                       and not workflow.caption_state(r.dataset_folder).get("done")]
        if uncaptioned:
            QMessageBox.warning(
                self, "Not captioned",
                "These characters' own sets have no captions yet: " + ", ".join(uncaptioned)
                + ". Use Caption + Train Style + Characters.")
            return
        if not runs:
            QMessageBox.warning(
                self, "No characters",
                f"No named character has {character_runs.MIN_IMAGES} or more solo images "
                "in this set, so there is nothing to train per character.")
            return
        lines = [f"Main LoRA '{main.lora_name}' ({main.target_steps} steps)", ""]
        for r in runs:
            line = f"  {r.character_token}: {r.image_count} solo images, {r.target_steps} steps"
            if auto_steps and r.image_count < character_runs.THIN_SET_IMAGES:
                line += "  (thin set, likeness may be weak)"
            lines.append(line)
        if skipped:
            lines += ["", "Skipped (under "
                      f"{character_runs.MIN_IMAGES} solo images): "
                      + ", ".join(f"{t} ({n})" for t, n in skipped)]
        from core.batch import DONE
        others = sum(1 for r in self._batch_tab.runs() if r.status != DONE)
        if others:
            lines += ["", f"{others} run(s) already waiting in the Batch line run too."]
        if QMessageBox.question(
                self, "Train Style + Characters",
                "\n".join(lines) + "\n\nStart now?") != QMessageBox.Yes:
            return
        for rd in [main, *runs]:
            self._batch_tab.add_run(rd)
        self._train_tab.reset_previews_to_on()
        self._switch_tab(5)
        self._batch_tab.start_queue(ask_about_captions=caption)

    def _on_home_caption(self):
        folder = self._dataset_tab.get_folder_path()
        if not folder:
            QMessageBox.warning(self, "No dataset", "Choose a dataset folder on Home first.")
            return
        if not self._boxes_ready():
            return
        self._fill_krea_trigger()
        self._home_tab.apply_run_progress({"kind": "reset"})
        self._switch_tab(2)  # Dataset tab — its caption log + progress
        self._dataset_tab.start_auto_caption()

    def _on_home_train(self):
        folder = self._dataset_tab.get_folder_path()
        if not folder:
            QMessageBox.warning(self, "No dataset", "Choose a dataset folder on Home first.")
            return
        if not self._train_tab.get_lora_name():
            QMessageBox.warning(self, "Name required", "Name the LoRA first (Home → LoRA name).")
            return
        self._home_tab.apply_run_progress({"kind": "reset"})
        self._switch_tab(4)  # Train tab — its progress mirrors to Home
        self._train_tab.start_from_cockpit()

    def _qr_advance(self):
        """Execute the next Quick Run phase. Synchronous phases recurse; the caption
        phase returns and resumes from auto_caption_finished → _qr_caption_done."""
        from core import quick_run
        phases = getattr(self, "_qr_phases", [])
        if not phases:
            return
        phase = phases[0]
        if phase == quick_run.DETECT:
            self._home_tab.apply_run_progress({"kind": "indeterminate", "label": "Detecting names…"})
            self._characters_tab.auto_detect_from_filenames()
            self._qr_phases.pop(0)
            self._qr_advance()
        elif phase == quick_run.CAPTION:
            self._home_tab.apply_run_progress({"kind": "indeterminate", "label": "Captioning…"})
            self._status_bar.showMessage("Quick Run: captioning dataset…")
            if not self._dataset_tab.start_auto_caption():
                self._qr_phases = []
                if self._dataset_tab.start_cancelled_by_user():
                    # The user clicked Cancel in the existing-captions dialog — not an
                    # error, so no popup and no "Caption error" label.
                    self._home_tab.apply_run_progress({"kind": "reset"})
                    self._status_bar.showMessage("Quick Run: captioning cancelled.")
                else:
                    self._home_tab.apply_run_progress({"kind": "error", "label": "Caption error"})
                    QMessageBox.warning(
                        self, "Cannot caption",
                        "Could not start captioning. Check the sd-scripts path (Settings) and "
                        "that the dataset folder has images.")
            # else: wait for auto_caption_finished → _qr_caption_done
        elif phase == quick_run.TRAIN:
            self._qr_phases.pop(0)
            self._train_tab.start_from_cockpit()

    def _qr_caption_done(self, success: bool):
        from core import quick_run
        phases = getattr(self, "_qr_phases", [])
        if not phases or phases[0] != quick_run.CAPTION:
            # Not a pipeline run: nothing follows, so a question can't hold anything up.
            if success:
                self._home_tab.offer_to_save_project()
            return
        if not success:
            self._qr_phases = []
            if self._dataset_tab.caption_stopped_by_user():
                # A Stop click, not a failure: end the pipeline quietly.
                self._home_tab.apply_run_progress({"kind": "reset"})
                self._status_bar.showMessage(
                    "Quick Run: captioning stopped. Captions finished so far are kept.")
                return
            self._home_tab.apply_run_progress({"kind": "error", "label": "Caption failed"})
            QMessageBox.warning(
                self, "Captioning failed",
                "Captioning stopped with an error. Open the Dataset tab to review the log.")
            return
        self._qr_phases.pop(0)
        self._qr_advance()

    def _on_caption_stage_done(self, stage: str):
        """Autosave the project (Set + caption snapshot) named after the LoRA.

        Fires at two milestones of every caption chain — 'captioned' (raw passes
        done) and 'processed' (final .txt built) — so a failure or a later image
        readjustment can be rolled back. Silent besides a status-bar note; must
        never interrupt the running chain."""
        from core import sets
        name = self._train_tab.get_lora_name()
        folder = self._dataset_tab.get_folder_path()
        if not name or not folder:
            self._status_bar.showMessage(
                "Autosave skipped — name the LoRA to enable project autosave.", 6000)
            return
        rd, msg = self._train_tab.build_run_definition()
        if rd is None:
            # Settings aren't complete enough for a Set (e.g. model paths missing)
            # — still keep the captions safe.
            n = sets.snapshot_captions(folder, name, stage)
            self._status_bar.showMessage(
                f"Captions autosaved ('{name}', {stage} — {n} file(s)); "
                f"settings not saved: {msg}", 8000)
            return
        ok, note = sets.autosave_project(name, rd, folder, stage)
        self._status_bar.showMessage(note, 8000)
        if ok:
            self._train_tab.refresh_sets()

    def _on_home_autodetect(self):
        """Run the model scan, then show Settings (where the results land) + a status summary.

        Previously this fired the scan silently while the user stood on Home, so the filled-in
        fields and found/missing summary were invisible. Jumping to Settings makes it land.
        """
        self._setup_tab._auto_detect_models()
        self._switch_tab(1)
        msg = self._setup_tab._autodetect_label.text().strip() or "Model auto-detect complete."
        self._status_bar.showMessage(msg, 8000)

    def _on_home_recover(self):
        from core import run_manifest, sets
        rd = run_manifest.find_resumable(self._setup_tab.get_output_dir())
        if rd is None:
            rd = sets.interrupted_run()
        if rd is not None:
            self._switch_tab(4)
            self._train_tab.show_recovery_banner(rd)

    # ---- self-update (Home, More → Check for updates) ----

    def _on_update_check(self):
        """Check GitHub main for a newer version — network runs off the UI thread."""
        if self._update_busy:
            return
        self._update_busy = True
        self._status_bar.showMessage("Checking GitHub for updates…")
        import threading
        from core import updater

        def work():
            self._update_check_done.emit(updater.fetch_remote_version() or "")

        threading.Thread(target=work, daemon=True).start()

    def _show_update_result(self, remote: str):
        from core import updater
        from core.version import __version__
        self._update_busy = False
        self._status_bar.clearMessage()
        if not remote:
            QMessageBox.warning(
                self, "Check for Updates",
                "Could not reach GitHub — check your connection and try again.")
            return
        if not updater.is_newer(remote, __version__):
            QMessageBox.information(
                self, "Check for Updates", f"You're up to date (v{__version__}).")
            return
        # Subtle sidebar hint even if they decline the update now.
        self._ver_label.setText(f"v{__version__} · UPDATE AVAILABLE")
        if QMessageBox.question(
            self, "Update Available",
            f"LoRA Forge v{remote} is available (you have v{__version__}).\n\n"
            "Download and update now? Your sets, settings, datasets, and models "
            "are untouched.",
        ) != QMessageBox.Yes:
            return
        self._update_busy = True
        self._status_bar.showMessage(f"Downloading v{remote} from GitHub…")
        import tempfile
        import threading
        import datetime
        from pathlib import Path
        from core import updater as up
        app_root = Path(__file__).resolve().parents[1]

        def work():
            try:
                with tempfile.TemporaryDirectory() as td:
                    new_root = up.download_and_extract(td)
                    req_changed = up.requirements_changed(new_root, app_root)
                    sha = up.fetch_remote_head()
                    up.apply_update(new_root, app_root, commit=sha,
                                    built=datetime.date.today().isoformat())
                self._update_apply_done.emit(remote, req_changed, "")
            except Exception as e:  # noqa: BLE001 — any failure = install untouched
                self._update_apply_done.emit(remote, False, str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_update_applied(self, version: str, req_changed: bool, error: str):
        self._update_busy = False
        if error:
            self._status_bar.clearMessage()
            QMessageBox.warning(
                self, "Update Failed",
                f"The update was not applied: {error}\n\nYour install is unchanged.")
            return
        self._status_bar.showMessage(f"Updated to v{version} — restart to finish.")
        self._ver_label.setText(f"v{version} · RESTART TO APPLY")
        extra = ("\n\nrequirements.txt changed — run install.bat before the next "
                 "launch." if req_changed else "")
        QMessageBox.information(
            self, "Update Applied",
            f"LoRA Forge v{version} is in place.\nRestart LoRA Forge to finish.{extra}")

    def _on_startup_update_applied(self, req_changed: bool, error: str):
        self._update_busy = False
        if error:
            self._status_bar.clearMessage()
            QMessageBox.warning(
                self, "Update Failed",
                f"The update was not applied: {error}\n\nYour install is unchanged.")
            return
        self._status_bar.showMessage("Updated to the latest main — restart to finish.")
        self._ver_label.setText("UPDATE READY · RESTART")
        extra = ("\n\nrequirements.txt changed — run install.bat before the next "
                 "launch." if req_changed else "")
        QMessageBox.information(
            self, "Update Applied",
            f"LoRA Forge updated to the latest main.\nRestart LoRA Forge to finish.{extra}")

    # ---- self-update (silent startup check) ----

    def start_background_checks(self):
        """Kick off the startup probes that need a live app (see main.build_app).

        Deliberately not in __init__: it spawns a real `import torch` subprocess, which
        every widget test that builds a MainWindow would otherwise pay for.
        """
        self._setup_tab.start_background_torch_check()

    def _app_root(self):
        from pathlib import Path
        return Path(__file__).resolve().parents[1]

    def _maybe_check_updates_at_startup(self):
        """Off-thread: resolve local commit, compare to main, decide. Silent on any
        failure. Gated by the Setup toggle and the dev-branch guard. The git branch
        check and all network/compute run inside the worker; the UI thread only reads
        settings and spawns the thread so startup never blocks on git or GitHub."""
        from core import updater
        settings = self._setup_tab.get_app_settings()
        if not settings.get("startup_update_check"):
            return
        app_root = self._app_root()
        skipped = settings.get("skipped_update_commit")   # read on the UI thread
        import threading

        def work():
            from core.version import __version__
            if not updater.on_main_branch(app_root):       # git calls off the UI thread
                return                                     # silent: emit nothing
            local = updater.local_commit(app_root)
            compare = updater.compare_to_main(local) if local else {"status": "not_found"}
            remote_version = updater.fetch_remote_version()
            decision = updater.build_update_decision(
                compare, remote_version=remote_version, local_version=__version__,
                skipped_commit=skipped)
            self._startup_update_ready.emit(decision)

        threading.Thread(target=work, daemon=True).start()

    def _on_startup_update_ready(self, payload):
        if not payload:
            return
        from core.version import __version__
        self._ver_label.setText(f"v{__version__} · UPDATE AVAILABLE")
        dlg = UpdateAvailableDialog(payload, self)
        dlg.exec()
        if dlg.dont_show_again and payload.get("head_sha"):
            self._setup_tab.get_app_settings().set(
                "skipped_update_commit", payload["head_sha"])
        if dlg.do_update:
            self._start_update_download(payload.get("head_sha"))

    def _start_update_download(self, head_sha):
        """Reuse the manual-button download/apply path, stamping the install with the
        commit we are installing so the next launch reads the right local SHA."""
        if self._update_busy:
            return
        self._update_busy = True
        self._status_bar.showMessage("Downloading update from GitHub…")
        import tempfile, threading, datetime
        from core import updater as up
        app_root = self._app_root()

        def work():
            try:
                with tempfile.TemporaryDirectory() as td:
                    new_root = up.download_and_extract(td)
                    req_changed = up.requirements_changed(new_root, app_root)
                    up.apply_update(new_root, app_root, commit=head_sha,
                                    built=datetime.date.today().isoformat())
                self._startup_update_applied.emit(req_changed, "")
            except Exception as e:  # noqa: BLE001
                self._startup_update_applied.emit(False, str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_dataset_renamed(self, folder: str):
        """Consolidate renamed files: reload the folder so every tab shows the new
        names, without re-applying a saved set over the current settings."""
        if getattr(self, "_restoring_set", False):
            return
        self._restoring_set = True
        try:
            self._dataset_tab.load_folder_path(folder)
        finally:
            self._restoring_set = False

    def _on_load_set_requested(self, dataset_folder: str, trigger: str, quality_prefix: str):
        # An auto-restore runs while that same folder is already loading: don't load it
        # twice. And a set picked by hand must not be swapped for the folder's newest one.
        if dataset_folder and not getattr(self, "_restoring_set", False):
            self._restoring_set = True
            try:
                self._dataset_tab.load_folder_path(dataset_folder)
            finally:
                self._restoring_set = False
        if trigger:
            self._dataset_tab.set_trigger_word(trigger)
        # Unconditional (not `if quality_prefix:`): a loaded set with an empty prefix must
        # clear whatever the previous dataset left in the field — that's the exact
        # stale-live-UI bug this restore path exists to prevent. Restore both the visible
        # Home/Dataset field and TrainTab's own copy so the UI never disagrees with what
        # a queued run would actually use.
        self._dataset_tab.set_prefix(quality_prefix)
        self._train_tab.set_quality_prefix(quality_prefix)

    def _on_dataset_loaded(self, folder_path: str, image_count: int):
        self._train_tab.set_dataset(folder_path, image_count)
        self._train_tab.set_trigger_word(self._dataset_tab.get_trigger_word())
        self._train_tab.set_quality_prefix(self._dataset_tab.get_prefix())
        self._characters_tab.set_dataset(folder_path)
        self._status_bar.showMessage(
            f"Dataset loaded: {image_count} images from {folder_path}"
        )
        self._restore_saved_set(folder_path, image_count)

    def _on_pictures_removed(self, folder_path: str, image_count: int):
        self._train_tab.set_image_count(image_count)
        self._characters_tab.set_dataset(folder_path)
        self._refresh_rail()

    def _restore_saved_set(self, folder_path: str, image_count: int):
        """A dataset with a saved set (autosave writes one per LoRA name) reopens with
        that set's settings, newest first. Skipped mid-run and during a set load."""
        if getattr(self, "_restoring_set", False) or self._train_tab.is_training():
            return
        from core import sets
        found = sets.find_set_for_folder(folder_path)
        if found is None:
            return
        name, rd = found
        rd.image_count = image_count   # the folder as it is now, not when saved
        self._restoring_set = True
        try:
            self._train_tab.apply_run_definition(rd)
        finally:
            self._restoring_set = False
        self._train_tab.set_trigger_word(rd.trigger_word or "")
        self._home_tab.note_saved_set_loaded(name)
        self._home_tab.refresh(self._collect_home_context())
        self._status_bar.showMessage(f"Loaded saved settings '{name}' for this dataset.", 8000)

    def _sync_environment_to_train(self):
        sd_path = self._setup_tab.get_sdscripts_path()
        self._train_tab.set_environment(
            sdscripts_path=sd_path,
            dit_path=self._setup_tab.get_dit_path(),
            qwen3_path=self._setup_tab.get_qwen3_path(),
            vae_path=self._setup_tab.get_vae_path(),
            output_dir=self._setup_tab.get_output_dir(),
            model_paths={"anima": self._setup_tab.model_paths("anima"),
                         "moss": self._setup_tab.model_paths("moss")},
        )
        self._dataset_tab.set_sdscripts_path(sd_path)
        self._caption_tab.set_sdscripts_path(sd_path)
        self._train_tab.set_onetrainer_root(self._setup_tab.get_onetrainer_root())
