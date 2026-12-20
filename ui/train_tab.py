from pathlib import Path

from PySide6.QtCore import Qt, QSettings, QSize, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core import models

LOWVRAM_TOOLTIP = "For small GPUs only — fit training on less VRAM (same quality, slower)"
MOSS_LOWVRAM_TOOLTIP = "MOSS picks its memory settings automatically."
from core.caption_rules import parse_rules
from core.config_generator import generate_configs, get_config_summary
from core.describe_models import read_describe_defaults
from core.settings import AppSettings, SAMPLE_COUNT, SAMPLE_EVERY_N_EPOCHS, SETTINGS_APP, SETTINGS_ORG
from core.tagger import TAGGER_MODELS, read_tagger_defaults
from core.step_calculator import (
    calculate_training_params,
    format_calculation_string,
    suggest_target_steps,
    is_capped,
    SOFT_CAP_STEPS,
)
from core.trainer import TrainingProcess
from core.train_metrics import parse_tqdm
from ui.collapsible import CollapsibleBox
from ui.gauge import DialRow
from ui.run_progress import RunProgress

import re as _re

# Live-preview grid width: fewer, larger (and, with the "Show prompt" label under each,
# portrait-shaped) tiles rather than a dense wall of small squares.
PREVIEW_COLS = 3


def countdown_continue_warning(parent, title: str, text: str, seconds: int = 10) -> bool:
    """Yes/No warning that auto-chooses Continue after `seconds`.

    For unattended (Walk Away) runs: the user has likely left the keyboard, so a
    blocking default-No prompt would strand the whole pipeline. A present user can
    still click Abort before the countdown ends. Returns True to continue."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle(title)
    box.setText(text)
    yes_btn = box.addButton(f"Continue ({seconds})", QMessageBox.YesRole)
    abort_btn = box.addButton("Abort run", QMessageBox.NoRole)
    box.setDefaultButton(yes_btn)
    remaining = [seconds]

    def _tick():
        remaining[0] -= 1
        if remaining[0] <= 0:
            timer.stop()
            yes_btn.click()
        else:
            yes_btn.setText(f"Continue ({remaining[0]})")

    timer = QTimer(box)
    timer.setInterval(1000)
    timer.timeout.connect(_tick)
    timer.start()
    box.exec()
    timer.stop()
    return box.clickedButton() is not abort_btn


def phase_for_line(line: str):
    """Map a known sd-scripts warmup marker to a human phase label, else None."""
    low = line.lower()
    if "caching latents" in low:
        return "Caching latents…"
    if "running training" in low or "学習開始" in line:
        return "Warming up…"
    return None


class LogDenoiser:
    """Collapse the DataLoader-worker startup flood in the training log (display-only)."""

    _BARE_CONT = _re.compile(r"^\s*current_epoch:\s*\d+,\s*epoch:\s*\d+\s*$")
    _EPOCH_INC = _re.compile(r"epoch is incremented\. current_epoch:\s*(\d+)")

    def __init__(self):
        self._last_epoch = None

    def filter(self, line: str):
        if self._BARE_CONT.match(line):
            return None
        m = self._EPOCH_INC.search(line)
        if m:
            epoch = m.group(1)
            if epoch == self._last_epoch:
                return None
            self._last_epoch = epoch
            return line
        return line


class _ClickableThumb(QLabel):
    """A thumbnail QLabel that emits its image path when clicked."""
    clicked = Signal(str)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self._path = path
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        self.clicked.emit(self._path)


class TickBar(QWidget):
    """A thin strip under the progress bar marking the steps where a preview will render.

    Ticks already passed (a preview should exist) are drawn brighter than upcoming ones.

    Tick positions are stored as fractions of the run (0..1), each tied to an epoch
    number, rather than absolute step numbers. sd-scripts is the sole authority on the
    real step count (its dataloader drops a partial batch each epoch); the estimate
    computed before Start is only a planning guess. Keeping fractions and rescaling them
    against whatever total is currently known (the pre-run estimate, then the live total
    parsed from the trainer's own tqdm output once training starts) keeps the ticks and
    their epoch labels accurate instead of frozen against a stale estimate.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fractions = []   # (fraction 0..1, epoch) pairs where samples are generated
        self._total = 0
        self._current = 0
        self.setFixedHeight(30)
        self.setToolTip("Preview images render at these points during training. "
                        "The red mark is the next upcoming set.")

    def set_schedule(self, fractions):
        """fractions: iterable of (fraction 0..1, epoch:int) tuples, one per preview."""
        self._fractions = sorted((max(0.0, min(1.0, f)), e) for f, e in fractions)
        self.update()

    def set_total(self, total: int):
        """The current best-known total step count — the pre-run estimate, or (once
        training starts logging) the real total sd-scripts reports."""
        self._total = max(int(total or 0), 1)
        self.update()

    def set_progress(self, step: int):
        self._current = step
        self.update()

    def paintEvent(self, event):
        if not self._fractions or self._total <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w = self.width()
        positions = [(round(f * self._total), ep) for f, ep in self._fractions]
        upcoming = [p for p in positions if p[0] > self._current]
        nxt = min(upcoming, key=lambda p: p[0]) if upcoming else None
        # passed / future ticks (thin)
        for pos, _ep in positions:
            if nxt is not None and pos == nxt[0]:
                continue
            x = max(1, min(w - 1, int(w * (pos / self._total))))
            painter.setPen(QColor("#d4af37") if pos <= self._current else QColor("#3a3a1f"))
            painter.drawLine(x, 2, x, 13)
        # the next upcoming set — a taller red/flame mark with a tiny label underneath
        if nxt is not None:
            pos, ep = nxt
            x = max(1, min(w - 1, int(w * (pos / self._total))))
            painter.setPen(QColor("#ff7a18"))
            painter.drawLine(x, 0, x, 15)
            painter.setPen(QColor("#ff9a5c"))
            f = painter.font()
            f.setPixelSize(9)
            painter.setFont(f)
            label = f"next preview · epoch {ep}" if ep else "next preview"
            tw = painter.fontMetrics().horizontalAdvance(label)
            lx = min(max(0, x - tw // 2), max(0, w - tw))
            painter.drawText(lx, 27, label)
        painter.end()


class TrainTab(QWidget):
    status_message = Signal(str)  # for main window status bar
    add_to_batch_requested = Signal(object)  # emits a RunDefinition
    load_set_requested = Signal(str, str, str)  # (dataset_folder, trigger_word, quality_prefix)
    subject_type_changed = Signal()          # Person/Object/Style changed -> refresh rail
    run_progress = Signal(object)            # RunProgress payload mirrored onto Home
    optimizer_changed = Signal(str)          # preset label for the Home OPTIMIZER tile
    training_active = Signal(bool)           # run started/ended -> Home Start/Stop state
    training_paused = Signal(bool)           # run paused/resumed -> Home Pause button
    model_changed = Signal(str)              # model preset id (Home mirrors it)
    caption_style_changed = Signal(str)      # caption style (Home + Dataset mirror it)
    config_overrides_changed = Signal(int)   # number of advanced-setting changes

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dataset_path = ""
        self._image_count = 0
        self._training_params = {}
        self._config_path = ""
        self._dataset_config_path = ""
        self._trainer = TrainingProcess(self)
        self._setup_path = ""
        self._dit_path = ""
        self._qwen3_path = ""
        self._vae_path = ""
        self._model_paths = {}          # {model id: (dit, text encoder, vae)} from Setup
        self._memory_flags = None       # MOSS VRAM-tier flags picked by the last validation
        self._moss_warnings = []        # non-blocking MOSS preflight lines for the run log
        self._output_dir = ""
        self._trigger_word = ""
        self._resume_state_path = None
        self._app_settings = None
        self._quality_prefix = ""
        # Tracks which dataset folder the sample box was auto-filled for, so a repeated
        # set_dataset for the same folder won't clobber edits.
        self._sample_autofill_folder = None
        # Text-encoder training: backend stays wired; UI toggle removed (rarely useful, only
        # worthwhile on large coherent datasets). Re-add a checkbox bound to this to restore it.
        self._train_text_encoder = False
        self._last_preview = []
        self._denoiser = LogDenoiser()
        self._stepping = False
        # Throttle for run_manifest.update()'s global_step write — see _on_progress_updated.
        self._manifest_step = 0
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(3000)
        self._preview_timer.timeout.connect(self._poll_sample_dir)
        # Set while a queued (Batch) run trains: returns that run's preview folder, so
        # its samples show here just like a run started from this tab.
        self._batch_samples = None
        # Injected by MainWindow so this tab can see the OTHER two GPU-owning surfaces
        # (Dataset, Batch) without importing them; defaults to a no-op so a standalone
        # TrainTab() (as in tests) keeps working.
        self._gpu_busy_check = lambda: None
        # Model preset (core/models.py): which base model this run trains and how.
        self._model = models.DEFAULT_MODEL
        self._caption_style = models.get(self._model).caption_style
        self._onetrainer_root = ""
        self._continue_epoch = 0          # Train further: the OneTrainer backup's epoch
        self._added_folders = []          # the set's added sub-folders (core/added_sets.py)
        self._boosted = []                # characters trained with extra weight
        self._add_runner = None           # captions added pictures before training further
        # Advanced settings: {dotted.path: value} over the engine's generated config.
        # Per model — a Kohya path means nothing to OneTrainer — so a model change clears it.
        self._config_overrides = {}
        self._session = None            # live OneTrainer session for a Krea 2 run
        self._paused = False            # the live run is suspended in place
        self._ot_output = ""            # the file that session reported finishing
        self._onetrainer_factory = None  # tests inject a fake session here
        # The engine the current/last run started on; its end follows this, not
        # whatever model is selected by then.
        self._run_engine = None
        self._ot_samples_dir = ""
        self._build_ui()
        self._connect_trainer()
        self._apply_model_controls()

    def set_gpu_busy_check(self, fn):
        """Injected by MainWindow: returns a human-readable reason the GPU is busy
        elsewhere, or None. Keeps the tabs from importing one another."""
        self._gpu_busy_check = fn

    def is_training(self) -> bool:
        # Captioning added pictures is the first half of a Train further.
        return self._trainer.is_running() or self._add_runner is not None or (
            self._session is not None and self._session.is_running())

    # ------------------------------------------------------------------
    # Public API — called by main window to sync shared state
    # ------------------------------------------------------------------

    def set_dataset(self, folder_path: str, image_count: int):
        if folder_path != self._dataset_path:
            self._added_folders = []      # another set's additions are not this one's
            self._boosted = []
        self._dataset_path = folder_path
        self._image_count = image_count
        self._dataset_path_edit.setText(folder_path)
        self._maybe_autofill_sample_prompts(folder_path)
        self._apply_suggestion()
        self._recalculate()
        self._refresh_readiness_summary()

    def set_environment(self, sdscripts_path: str, dit_path: str, qwen3_path: str,
                        vae_path: str, output_dir: str, model_paths: dict = None):
        """`model_paths` maps a model id to its (dit, text encoder, vae) files; the
        selected model's triple wins over the legacy Anima arguments."""
        self._setup_path = sdscripts_path
        self._legacy_paths = (dit_path, qwen3_path, vae_path)
        self._model_paths = dict(model_paths or {})
        self._apply_model_paths()
        self._output_dir = output_dir
        self.refresh_past_runs()

    def _apply_model_paths(self):
        legacy = getattr(self, "_legacy_paths", ("", "", ""))
        self._dit_path, self._qwen3_path, self._vae_path = self._model_paths.get(
            self._model, legacy)

    def _apply_model_controls(self):
        """Per-model control state: MOSS picks its own memory settings and has no
        Forge test-render, so the Low-VRAM and Test in Forge controls step aside."""
        preset = models.get(self._model)
        self._lowvram_btn.setEnabled(not preset.auto_memory)
        self._lowvram_btn.setToolTip(
            MOSS_LOWVRAM_TOOLTIP if preset.auto_memory else LOWVRAM_TOOLTIP)
        self._forge_test_btn.setVisible(preset.forge_test)
        # The step cap is the selected model's own (MOSS 5000, Anima 3000); a model with
        # no step profile keeps the Anima default text.
        cap = preset.steps.soft_cap_steps if preset.steps else SOFT_CAP_STEPS
        self._uncap_check.setToolTip(self._uncap_tooltip(cap))
        self._uncap_warn.setText(self._uncap_warning(cap))
        self._refresh_lowvram_indicator()

    @staticmethod
    def _uncap_tooltip(cap: int) -> str:
        return (f"By default the auto-suggested steps are capped at {cap:,} so a "
                "large dataset won't run for many hours. Check this to let the suggestion "
                "scale with dataset size past the cap.")

    @staticmethod
    def _uncap_warning(cap: int) -> str:
        return ("⚠ Uncapped runs scale with dataset size and can take many hours — and "
                "over-training can degrade the LoRA. Only push past "
                f"{cap:,} if you know you need it.")

    def set_trigger_word(self, trigger: str):
        self._trigger_word = trigger

    def set_quality_prefix(self, prefix: str):
        """Quality prefix is edited on Home; TrainTab needs its own copy so a queued
        run's RunDefinition snapshot reflects the prefix actually in force, not
        whatever the Dataset tab happens to hold hours later when the batch runs."""
        self._quality_prefix = prefix or ""

    # ---- accessors the Home cockpit drives / reads (single source of truth) ----
    def set_lora_name(self, name: str):
        if name and name != self._lora_name_edit.text():
            self._lora_name_edit.setText(name)

    def get_lora_name(self) -> str:
        return self._lora_name_edit.text().strip()

    def set_subject_type(self, key: str):
        """Set the subject type from a RunDefinition key (character/concept|object/style)."""
        idx = {"character": 0, "person": 0, "face": 0,
               "concept": 1, "object": 1, "style": 2}.get((key or "").lower())
        if idx is not None and idx != self._subject_combo.currentIndex():
            self._subject_combo.setCurrentIndex(idx)  # fires _on_subject_changed (recalc)

    def get_subject_type(self) -> str:
        return self._lora_type_for_subject()

    def set_target_steps(self, n: int):
        n = int(n or 0)
        if n and n != self._target_steps_spin.value():
            self._target_steps_spin.setValue(n)  # fires _recalculate

    def get_target_steps(self) -> int:
        return self._target_steps_spin.value()

    def model(self) -> str:
        return self._model

    def engine(self) -> str:
        return models.get(self._model).engine

    def set_model(self, model_id: str):
        preset = models.get(model_id)          # KeyError names an unknown id
        if model_id != self._model and self.is_training():
            self.status_message.emit(
                "Finish or stop the current run before changing the model.")
            return
        if model_id == self._model:
            return                             # re-selecting keeps the user's step target
        self._model = model_id
        self._apply_model_paths()
        self._apply_model_controls()
        if self._config_overrides:
            self.set_config_overrides({})
        spin = self._target_steps_spin
        spin.blockSignals(True)
        if preset.engine == models.ONETRAINER:
            spin.setRange(0, 40000)
            spin.setSpecialValueText("Auto")   # shown at the minimum, 0
            spin.setValue(preset.default_target_steps)
        else:
            spin.setSpecialValueText("")
            spin.setRange(500, 40000)
            # The app setting is Anima's; any other Kohya model starts at its own default.
            default = (self._app_settings.get("default_target_steps")
                       if self._app_settings and model_id == "anima"
                       else preset.default_target_steps)
            spin.setValue(max(500, int(default or preset.default_target_steps)))
        spin.blockSignals(False)
        self._caption_style = preset.caption_style
        every = self._sample_every()
        self._sample_count_lbl.setText(
            f"{SAMPLE_COUNT}+ preview images per epoch (one per character)." if every == 1
            else f"{SAMPLE_COUNT}+ preview images every {every} epochs (one per character).")
        self._recalculate()
        self.model_changed.emit(model_id)

    def config_overrides(self) -> dict:
        return dict(self._config_overrides)

    def locked_paths(self) -> tuple:
        """Settings the run itself sets for the current model's engine."""
        if self.engine() == models.ONETRAINER:
            from core.engines.onetrainer.preset import LOCKED_PATHS
            return LOCKED_PATHS
        from core.config_generator import LOCKED_PATHS
        return LOCKED_PATHS

    def set_config_overrides(self, overrides: dict):
        from core.config_overrides import is_locked
        locked = self.locked_paths()
        # Run-set paths never become overrides, whatever a preset or old set carries.
        self._config_overrides = {k: v for k, v in (overrides or {}).items()
                                  if not is_locked(k, locked)}
        self.config_overrides_changed.emit(len(self._config_overrides))

    def base_config(self) -> tuple:
        """Every setting the current model's engine would receive for this run, before
        advanced overrides, as a flat {dotted.path: value}. Returns (flat|None, message)."""
        from core import config_overrides
        if self.engine() == models.ONETRAINER:
            valid, msg = self._validate_common()
            if not valid:
                return None, msg
            from core import paths
            from core.engines.onetrainer import preset, steps
            name = self._lora_name_edit.text().strip()
            plan = steps.plan(self._image_count, self._lora_type_for_subject() or "character",
                              self.get_target_steps())
            run_dir = paths.run_output_dir(paths.from_portable(self._output_dir), name)
            try:
                cfg = preset.build_run_config(preset.load_template(), run_dir,
                                              paths.sanitize_name(name), plan["epochs"],
                                              plan["warmup_steps"], plan["prodigy_steps"])
            except preset.TemplateError as e:
                return None, str(e)
            return config_overrides.flatten(cfg), ""
        valid, msg = self._validate_for_config()
        if not valid:
            return None, msg
        import shutil
        import tempfile
        import toml
        from core.config_generator import DATASET_PREFIX
        self._ensure_sample_prompts()
        scratch = tempfile.mkdtemp(prefix="loraforge-config-")
        try:
            main_cfg, dataset_cfg = generate_configs(**self._kohya_config_kwargs(scratch))
            flat = config_overrides.flatten(toml.load(main_cfg))
            flat.update({DATASET_PREFIX + k: v for k, v in
                         config_overrides.flatten(toml.load(dataset_cfg)).items()})
        except Exception as e:
            return None, f"Could not build the settings: {e}"
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        # Built in a scratch folder so nothing lands in the real one; show the real paths.
        real = self._run_dir()
        swaps = [(Path(scratch).as_posix(), Path(real).as_posix()), (scratch, real)]
        for path, value in flat.items():
            if isinstance(value, str):
                for old, new in swaps:
                    value = value.replace(old, new)
                flat[path] = value
        return flat, ""

    def caption_style(self) -> str:
        return self._caption_style

    def set_caption_style(self, style: str):
        if style not in models.CAPTION_STYLES:
            raise ValueError(f"unknown caption style {style!r}")
        changed = style != self._caption_style
        self._caption_style = style
        if changed:
            self.caption_style_changed.emit(style)

    def set_onetrainer_root(self, path: str):
        self._onetrainer_root = (path or "").strip()

    def summary_steps(self) -> int:
        """The step count Home shows: Anima's target, or Krea 2's planned total."""
        if self.engine() == models.ONETRAINER:
            from core.engines.onetrainer import steps
            if not self._image_count:
                return 0
            return steps.plan(self._weighted_image_count(),
                              self._lora_type_for_subject() or "character",
                              self.get_target_steps())["total_steps"]
        return self.get_target_steps()

    def start_from_cockpit(self):
        """Entry point for Home's Run button — same path as Start Training, but unattended
        (no pre-flight confirm dialog; the VRAM safety guard still applies)."""
        self._start_training(confirm=False)

    def add_current_to_batch(self):
        """Public entry for Home's 'Add to Batch' — queues the current (cockpit-mirrored) run."""
        self._add_to_batch()

    def control_panel(self) -> QWidget:
        """Sample Previews + Actions + Advanced (set-once) controls, owned and wired by this
        tab but mounted onto the Home command center (single source of truth). Reparenting is
        a display-only move; all engine wiring stays intact."""
        return self._relocated_controls

    def step_calculator(self) -> QWidget:
        """The Step Calculator group (subject type, target steps, uncap, readout), owned and
        wired by this tab but displayed on Home — the single place to tune steps."""
        return self._step_calc_group

    def apply_preset(self, preset):
        """Apply a core.train_presets.TrainPreset (front-page picker). Sets values
        only — never starts a run. target_steps 0 = re-suggest from the dataset."""
        self.set_subject_type(preset.subject_type)
        self._set_optimizer(preset.optimizer)
        self._on_optimizer_changed()
        if preset.optimizer == "adamw8bit" and preset.learning_rate:
            self._lr_spin.setValue(preset.learning_rate)
        self._dim_spin.setValue(preset.network_dim)
        self._alpha_spin.setValue(preset.network_alpha)
        self._uncap_check.setChecked(preset.uncap_steps)
        if preset.target_steps:
            self.set_target_steps(preset.target_steps)
        else:
            self._apply_suggestion()
        # A preset saved for this model carries its advanced settings; one saved for
        # another model never lands here, and a model-less preset leaves them alone.
        if getattr(preset, "model", "") == self._model:
            self.set_config_overrides(preset.overrides)
        self._recalculate()

    def apply_defaults(self, app_settings):
        """Initialize the Train tab controls from the App Defaults in Settings."""
        self._app_settings = app_settings
        self._set_optimizer(app_settings.get("default_optimizer") or "prodigy")
        self._on_optimizer_changed()  # sync LR row visibility + note + summary
        self._dim_spin.setValue(app_settings.get("default_network_dim"))
        self._alpha_spin.setValue(app_settings.get("default_network_alpha"))
        self._uncap_check.setChecked(app_settings.get("default_uncap_steps"))
        self._target_steps_spin.setValue(app_settings.get("default_target_steps"))
        self._train_text_encoder = app_settings.get("default_train_text_encoder")
        # Resumability + sample preview controls (shared AppSettings keys)
        self._ckpt_steps_spin.setValue(app_settings.get("save_every_n_steps"))
        self._sample_enable_check.setChecked(app_settings.get("sample_enable"))
        self._sample_prompts_edit.setPlainText(app_settings.get("sample_prompts"))
        # Persist edits back to settings (connected after load so loading doesn't write)
        a = app_settings
        self._ckpt_steps_spin.valueChanged.connect(lambda v: a.set("save_every_n_steps", v))
        self._sample_enable_check.toggled.connect(lambda b: a.set("sample_enable", b))
        self._sample_enable_check.toggled.connect(self._update_sample_schedule)
        self._sample_prompts_edit.textChanged.connect(
            lambda: a.set("sample_prompts", self._sample_prompts_edit.toPlainText()))
        self._update_sample_schedule()

    def showEvent(self, event):
        """Re-sync sample prompts from settings so Setup-tab edits are reflected."""
        super().showEvent(event)
        if self._app_settings is not None:
            current = self._app_settings.get("sample_prompts")
            if current != self._sample_prompts_edit.toPlainText():
                self._sample_prompts_edit.blockSignals(True)
                self._sample_prompts_edit.setPlainText(current)
                self._sample_prompts_edit.blockSignals(False)
        self._refresh_readiness_summary()
        if not self.is_training():
            self.refresh_past_runs()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter)

        # ---- Left panel: config & controls ----
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(20, 20, 12, 20)
        left_layout.setSpacing(14)
        left_widget.setMinimumWidth(340)

        # Crash-recovery banner (hidden unless an interrupted run is detected on launch)
        self._recovery_banner = QFrame()
        self._recovery_banner.setStyleSheet(
            "QFrame{background:#3a2f1a;border:1px solid #8a6d3b;border-radius:6px;}")
        rb = QHBoxLayout(self._recovery_banner)
        self._recovery_label = QLabel("")
        self._recovery_label.setWordWrap(True)
        rb.addWidget(self._recovery_label, 1)
        self._recovery_btn = QPushButton("Restore & Resume")
        self._recovery_dismiss = QPushButton("✕")
        self._recovery_dismiss.setObjectName("af_icon_btn")
        self._recovery_dismiss.setFixedSize(28, 28)
        self._recovery_dismiss.setToolTip("Dismiss — don't resume this run")
        rb.addWidget(self._recovery_btn)
        rb.addWidget(self._recovery_dismiss)
        self._recovery_banner.setVisible(False)
        self._recovery_dismiss.clicked.connect(self._dismiss_recovery)
        left_layout.addWidget(self._recovery_banner)

        # Past runs: every run in the output folder, with Train further and delete.
        # Like the recovery banner above, an allowed exception to "controls live on Home".
        self._past_runs = []
        self._past_box = QFrame()
        self._past_box.setObjectName("af_past_runs")
        self._past_box.setStyleSheet(
            "QFrame#af_past_runs{background:#15130e;border:1px solid #3a3a1f;border-radius:6px;}")
        pv = QVBoxLayout(self._past_box)
        pv.setContentsMargins(10, 8, 10, 8)
        pv.setSpacing(6)
        past_title = QLabel("Past runs")
        past_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #d4af37;")
        past_title.setToolTip("Train a finished run further from its last saved state, or "
                              "delete its training files once the LoRA is made.")
        pv.addWidget(past_title)
        past_holder = QWidget()
        past_holder.setStyleSheet("background: transparent;")
        self._past_rows = QVBoxLayout(past_holder)
        self._past_rows.setContentsMargins(0, 0, 0, 0)
        self._past_rows.setSpacing(4)
        past_scroll = QScrollArea()
        past_scroll.setWidgetResizable(True)
        past_scroll.setFrameShape(QFrame.NoFrame)
        past_scroll.setStyleSheet("QScrollArea{background: transparent;}")
        past_scroll.setMaximumHeight(220)
        past_scroll.setWidget(past_holder)
        pv.addWidget(past_scroll)
        self._past_box.setVisible(False)
        left_layout.addWidget(self._past_box)

        title = QLabel("Training Status")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #d4af37;")
        title.setToolTip("All run controls live on the Home page now — this tab is the live "
                         "preview: readiness, progress, log, and sample images.")
        left_layout.addWidget(title)

        # Low-VRAM active indicator (hidden unless the user enabled+acknowledged it).
        self._lowvram_indicator = QLabel("")
        self._lowvram_indicator.setWordWrap(True)
        self._lowvram_indicator.setStyleSheet(
            "color: #ff9a5c; background:#2a1c10; border:1px solid #8a5a12; "
            "border-radius:5px; padding:5px 8px; font-size:11px; font-weight:600;")
        self._lowvram_indicator.setVisible(False)
        left_layout.addWidget(self._lowvram_indicator)

        # Readiness summary — mirrors the global rail so the Train tab never looks
        # "blank": shows images / naming / caption state for the loaded dataset.
        self._readiness_summary = QLabel("Load a dataset in the Dataset tab to begin.")
        self._readiness_summary.setWordWrap(True)
        self._readiness_summary.setObjectName("train_readiness")
        left_layout.addWidget(self._readiness_summary)
        self._style_readiness("dim")

        # Settings summary (static — collapsed at the bottom)
        config_box = CollapsibleBox("Anima Settings")
        cg_layout = config_box.content_layout()
        self._config_summary = QLabel(get_config_summary())
        self._config_summary.setObjectName("label_config_summary")
        self._config_summary.setWordWrap(True)
        self._config_summary.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 11px; "
            "color: #9a9aa2; background-color: #0c0b0a; "
            "border: 1px solid #2a2a1e; border-radius: 5px; padding: 8px;"
        )
        cg_layout.addWidget(self._config_summary)

        # Dataset path
        ds_grp = QGroupBox("Dataset")
        ds_layout = QVBoxLayout(ds_grp)
        ds_row = QHBoxLayout()
        self._dataset_path_edit = QLineEdit()
        self._dataset_path_edit.setPlaceholderText("Load a folder in the Dataset tab…")
        self._dataset_path_edit.setReadOnly(True)
        ds_browse = QPushButton("Browse…")
        ds_browse.setFixedWidth(96)
        ds_browse.clicked.connect(self._browse_dataset)
        ds_row.addWidget(self._dataset_path_edit)
        ds_row.addWidget(ds_browse)
        ds_layout.addLayout(ds_row)

        # LoRA name — the required, lead-with-this field (large, bold, red while empty)
        name_grp = QGroupBox("LoRA Name  ★ required")
        name_layout = QVBoxLayout(name_grp)
        self._lora_name_edit = QLineEdit()
        self._lora_name_edit.setPlaceholderText("Name this LoRA first — e.g. my_character_v1")
        self._lora_name_edit.setMinimumHeight(40)
        self._lora_name_edit.textChanged.connect(self._on_lora_name_changed)
        self._lora_name_edit.textChanged.connect(self._update_name_required_style)
        name_layout.addWidget(self._lora_name_edit)

        # Saved Sets live under Advanced now (collapsed) — they're a power-user
        # convenience, not part of the core name→start path.
        sets_box = CollapsibleBox("Saved Sets")
        sets_layout = sets_box.content_layout()

        save_row = QHBoxLayout()
        save_row.addWidget(QLabel("Set name:"))
        self._set_name_edit = QLineEdit()
        self._set_name_edit.setPlaceholderText("name this set")
        save_row.addWidget(self._set_name_edit, 1)
        self._save_set_btn = QPushButton("💾 Save Set")
        save_row.addWidget(self._save_set_btn)
        sets_layout.addLayout(save_row)

        load_row = QHBoxLayout()
        load_row.addWidget(QLabel("Saved sets:"))
        self._sets_combo = QComboBox()
        self._sets_combo.setMinimumWidth(160)
        load_row.addWidget(self._sets_combo, 1)
        self._load_set_btn = QPushButton("📂 Load")
        from utils.styles import asset_url
        self._delete_set_btn = QPushButton(" Delete")
        self._delete_set_btn.setIcon(QIcon(asset_url("trash.png")))
        self._delete_set_btn.setIconSize(QSize(14, 14))
        load_row.addWidget(self._load_set_btn)
        load_row.addWidget(self._delete_set_btn)
        sets_layout.addLayout(load_row)

        restore_row = QHBoxLayout()
        self._restore_caps_btn = QPushButton("↩ Restore captions")
        self._restore_caps_btn.setToolTip(
            "Put the selected set's autosaved caption files back into its dataset folder.\n"
            "Snapshots are saved automatically when captioning finishes and when the\n"
            "final .txt files are built.")
        restore_row.addWidget(self._restore_caps_btn)
        restore_row.addStretch()
        sets_layout.addLayout(restore_row)

        self._save_set_btn.clicked.connect(self._save_set)
        self._load_set_btn.clicked.connect(self._load_set)
        self._delete_set_btn.clicked.connect(self._delete_set)
        self._restore_caps_btn.clicked.connect(self._restore_captions_from_set)
        self._refresh_sets_combo()

        # Optimizer & Network — expanded and first in the Train Presets panel (users
        # asked to actually see the optimizer presets).
        opt_box = CollapsibleBox("Optimizer & Network", expanded=True)
        opt_layout = opt_box.content_layout()
        opt_layout.setSpacing(6)

        # Two named presets. Prodigy+ ScheduleFree stays the forgiving default;
        # AdamW8bit + constant LR mirrors the classic Civitai trainer recipe for
        # comparison runs (user feedback round 1).
        optim_row = QHBoxLayout()
        optim_row.addWidget(QLabel("Optimizer preset:"))
        self._optimizer_combo = QComboBox()
        self._optimizer_combo.addItem(
            "Prodigy+ ScheduleFree — auto LR (recommended)", "prodigy")
        self._optimizer_combo.addItem(
            "AdamW8bit — constant LR (Civitai classic)", "adamw8bit")
        self._optimizer_combo.currentIndexChanged.connect(self._on_optimizer_changed)
        optim_row.addWidget(self._optimizer_combo, 1)
        opt_layout.addLayout(optim_row)

        # Learning rate — only meaningful (and only shown) for AdamW8bit; Prodigy is
        # learning-rate-free.
        self._lr_row_widget = QWidget()
        lr_row = QHBoxLayout(self._lr_row_widget)
        lr_row.setContentsMargins(0, 0, 0, 0)
        lr_row.addWidget(QLabel("Learning rate:"))
        self._lr_spin = QDoubleSpinBox()
        self._lr_spin.setDecimals(6)
        self._lr_spin.setRange(0.000001, 0.01)
        self._lr_spin.setValue(1e-4)
        lr_row.addWidget(self._lr_spin)
        lr_row.addStretch()
        opt_layout.addWidget(self._lr_row_widget)
        self._lr_row_widget.setVisible(False)  # shown only for AdamW8bit

        dim_row = QHBoxLayout()
        dim_row.addWidget(QLabel("Network dim:"))
        self._dim_spin = QSpinBox()
        self._dim_spin.setRange(1, 128)
        self._dim_spin.setValue(16)
        self._dim_spin.valueChanged.connect(self._update_config_summary)
        dim_row.addWidget(self._dim_spin)
        dim_row.addWidget(QLabel("Alpha:"))
        self._alpha_spin = QSpinBox()
        self._alpha_spin.setRange(1, 128)
        self._alpha_spin.setValue(8)
        self._alpha_spin.valueChanged.connect(self._update_config_summary)
        dim_row.addWidget(self._alpha_spin)
        dim_row.addStretch()
        opt_layout.addLayout(dim_row)

        self._opt_note = QLabel(self._OPT_NOTES["prodigy"])
        self._opt_note.setWordWrap(True)
        self._opt_note.setStyleSheet("font-size: 10px; color: #8a8a93; font-style: italic;")
        opt_layout.addWidget(self._opt_note)

        # Run Options (bucketing / state / continue / metadata) — static, collapsed
        run_box = CollapsibleBox("Run Options")
        run_layout = run_box.content_layout()
        run_layout.setSpacing(6)

        # Training resolution — customer feedback round 2: expose the base bucket
        # resolution instead of hardwiring 1024. Buckets still span 512–1536.
        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Training resolution:"))
        self._resolution_combo = QComboBox()
        for r in (512, 768, 1024, 1280, 1536):
            label = f"{r} × {r}" + ("  (default)" if r == 1024 else "")
            self._resolution_combo.addItem(label, r)
        self._set_resolution(1024)
        self._resolution_combo.setToolTip(
            "Base resolution the images are bucketed around. Higher values capture more "
            "detail but cost VRAM and time; aspect-ratio buckets always span 512–1536."
        )
        self._resolution_combo.currentIndexChanged.connect(self._update_config_summary)
        res_row.addWidget(self._resolution_combo, 1)
        run_layout.addLayout(res_row)

        self._bucket_check = QCheckBox("Enable aspect-ratio bucketing (no cropping)")
        self._bucket_check.setChecked(True)
        run_layout.addWidget(self._bucket_check)

        self._save_state_check = QCheckBox("Save training state (resumable)")
        self._save_state_check.setChecked(True)
        self._save_state_check.setToolTip(
            "Write a resumable training state so you can Stop and continue later."
        )
        run_layout.addWidget(self._save_state_check)

        ckpt_row = QHBoxLayout()
        ckpt_row.addWidget(QLabel("Checkpoint every"))
        self._ckpt_steps_spin = QSpinBox()
        self._ckpt_steps_spin.setRange(0, 5000)
        self._ckpt_steps_spin.setSingleStep(50)
        self._ckpt_steps_spin.setValue(250)
        self._ckpt_steps_spin.setToolTip(
            "Save a resumable state this often (in steps) so a mid-epoch Stop loses at most "
            "this many steps. 0 = save only at epoch boundaries."
        )
        ckpt_row.addWidget(self._ckpt_steps_spin)
        ckpt_row.addWidget(QLabel("steps (0 = per epoch)"))
        ckpt_row.addStretch()
        run_layout.addLayout(ckpt_row)
        self._save_state_check.toggled.connect(
            lambda b: self._ckpt_steps_spin.setEnabled(b)
        )

        # LoRA epoch-save cadence — customer feedback round 2: user-set instead of the
        # fixed epochs//5 formula, and "keep last N" so early epochs prune themselves.
        epoch_save_row = QHBoxLayout()
        epoch_save_row.addWidget(QLabel("Save LoRA every"))
        self._save_epochs_spin = QSpinBox()
        self._save_epochs_spin.setRange(0, 99)
        self._save_epochs_spin.setValue(0)
        self._save_epochs_spin.setSpecialValueText("auto")
        self._save_epochs_spin.setToolTip(
            "Write a .safetensors LoRA every N epochs. auto = a fifth of the run "
            "(the old behavior)."
        )
        epoch_save_row.addWidget(self._save_epochs_spin)
        epoch_save_row.addWidget(QLabel("epochs, keep last"))
        self._keep_epochs_spin = QSpinBox()
        self._keep_epochs_spin.setRange(0, 99)
        self._keep_epochs_spin.setValue(3)
        self._keep_epochs_spin.setSpecialValueText("all")
        self._keep_epochs_spin.setToolTip(
            "Older epoch saves are deleted so only the newest N remain — early epochs "
            "you'll never ship clean themselves up. all = never delete."
        )
        epoch_save_row.addWidget(self._keep_epochs_spin)
        epoch_save_row.addWidget(QLabel("saves"))
        epoch_save_row.addStretch()
        run_layout.addLayout(epoch_save_row)

        self._resume_check = QCheckBox("Resume from last saved state")
        self._resume_check.setChecked(False)
        self._resume_check.setVisible(False)
        run_layout.addWidget(self._resume_check)

        self._metadata_check = QCheckBox("Embed trigger word in LoRA metadata")
        self._metadata_check.setChecked(True)
        run_layout.addWidget(self._metadata_check)

        cont_row = QHBoxLayout()
        cont_row.addWidget(QLabel("Start from existing LoRA:"))
        self._network_weights_edit = QLineEdit()
        self._network_weights_edit.setPlaceholderText("optional .safetensors to continue training")
        cont_row.addWidget(self._network_weights_edit)
        cont_browse = QPushButton("Browse…")
        cont_browse.setFixedWidth(96)
        cont_browse.clicked.connect(self._browse_network_weights)
        cont_row.addWidget(cont_browse)
        run_layout.addLayout(cont_row)

        # Sample Previews (auto-generated images shown on the right during training)
        sample_box = CollapsibleBox("Sample Previews", expanded=True)
        sample_layout = sample_box.content_layout()
        sample_layout.setSpacing(6)

        self._sample_enable_check = QCheckBox("Auto-generate preview images during training")
        self._sample_enable_check.setChecked(True)
        sample_layout.addWidget(self._sample_enable_check)

        sample_layout.addWidget(QLabel("Sample prompts (one per line; trigger auto-prepended):"))
        self._sample_prompts_edit = QTextEdit()
        self._sample_prompts_edit.setFixedHeight(60)
        self._sample_prompts_edit.setPlaceholderText(
            "Auto-fills with random real captions once every image is captioned — "
            "or grab a fresh set →"
        )
        sample_layout.addWidget(self._sample_prompts_edit)

        sample_btn_row = QHBoxLayout()
        self._sample_count_lbl = QLabel(f"{SAMPLE_COUNT} preview images per epoch.")
        self._sample_count_lbl.setStyleSheet("color: #8a8a93; font-size: 11px;")
        sample_btn_row.addWidget(self._sample_count_lbl)
        self._gen_prompts_btn = QPushButton(f"🎲 Grab {SAMPLE_COUNT} random captions")
        self._gen_prompts_btn.setToolTip(
            "Fill the box with that many of the dataset's actual captions, chosen at random, "
            "so previews render from prompts that look exactly like the training data. "
            "Requires every image to be captioned."
        )
        self._gen_prompts_btn.clicked.connect(self._on_grab_prompts_clicked)
        sample_btn_row.addWidget(self._gen_prompts_btn)
        sample_btn_row.addStretch()
        sample_layout.addLayout(sample_btn_row)

        # Step calculator
        calc_grp = QGroupBox("Step Calculator")
        calc_layout = QVBoxLayout(calc_grp)

        # Subject type
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Subject type:"))
        self._subject_combo = QComboBox()
        self._subject_combo.addItems([
            "Person / Face",
            "Object / Concept",
            "Art Style",
        ])
        self._subject_combo.setToolTip(
            "Person / Face  — overfit risk is high, keep steps lower\n"
            "Object / Concept — forgiving, moderate steps\n"
            "Art Style — needs higher steps to capture subtle nuance"
        )
        self._subject_combo.currentIndexChanged.connect(self._on_subject_changed)
        type_row.addWidget(self._subject_combo, 1)
        calc_layout.addLayout(type_row)

        # Target steps
        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Target steps:"))
        self._target_steps_spin = QSpinBox()
        self._target_steps_spin.setRange(500, 40000)
        self._target_steps_spin.setSingleStep(100)
        self._target_steps_spin.setValue(500)
        self._target_steps_spin.setToolTip("Auto-suggested to hit the subject type's exposures-per-image target. Override freely.")
        self._target_steps_spin.valueChanged.connect(self._recalculate)
        target_row.addWidget(self._target_steps_spin)
        self._suggest_label = QLabel("")
        self._suggest_label.setStyleSheet("color: #8a8a93; font-size: 11px; font-style: italic;")
        target_row.addWidget(self._suggest_label)
        target_row.addStretch()
        calc_layout.addLayout(target_row)

        # Uncap toggle — power-user escape hatch. Off by default; the auto suggestion is
        # capped at SOFT_CAP_STEPS so a large dataset won't run overnight. Checking it
        # lets the suggestion scale past the cap (the floor still applies).
        uncap_row = QHBoxLayout()
        self._uncap_check = QCheckBox("Remove step cap (advanced)")
        self._uncap_check.setToolTip(self._uncap_tooltip(SOFT_CAP_STEPS))
        self._uncap_check.toggled.connect(self._on_uncap_toggled)
        uncap_row.addWidget(self._uncap_check)
        uncap_row.addStretch()
        calc_layout.addLayout(uncap_row)

        self._uncap_warn = QLabel(self._uncap_warning(SOFT_CAP_STEPS))
        self._uncap_warn.setWordWrap(True)
        self._uncap_warn.setStyleSheet("color: #e0a93c; font-size: 11px;")
        self._uncap_warn.setVisible(False)
        calc_layout.addWidget(self._uncap_warn)

        self._step_calc_label = QLabel("No images loaded")
        self._step_calc_label.setObjectName("label_step_calc")
        self._step_calc_label.setWordWrap(True)
        self._step_calc_label.setStyleSheet(
            "color: #f4d160; font-size: 13px; font-weight: 600; "
            "padding: 6px; background-color: #161208; "
            "border: 1px solid #3a3a1f; border-radius: 5px;"
        )
        calc_layout.addWidget(self._step_calc_label)

        # Action buttons
        btn_grp = QGroupBox("Actions")
        btn_layout = QVBoxLayout(btn_grp)
        btn_layout.setSpacing(8)

        # Preview Config lives under Advanced — Start already regenerates the config
        # on every launch, so it's an inspection aid, not part of the main path. It
        # generates the real TOMLs and shows them (user feedback: config preview).
        gen_btn = QPushButton("⚙ Preview Config Files")
        gen_btn.setObjectName("btn_primary")
        gen_btn.setToolTip("Generate the exact TOML files training will use and view them")
        gen_btn.clicked.connect(self._preview_config)

        lowvram_btn = QPushButton("🧰 Low VRAM…")
        lowvram_btn.setToolTip(LOWVRAM_TOOLTIP)
        lowvram_btn.clicked.connect(self._open_lowvram)
        btn_layout.addWidget(lowvram_btn)
        self._lowvram_btn = lowvram_btn

        forge_row = QHBoxLayout()
        deliver_btn = QPushButton("📤 Deliver to Forge")
        deliver_btn.setToolTip("Copy the trained LoRA into Forge's models/Lora folder")
        deliver_btn.clicked.connect(self._deliver_to_forge)
        test_btn = QPushButton("🖼 Test in Forge")
        test_btn.setToolTip("Render the LoRA via Forge's txt2img API and show the results")
        test_btn.clicked.connect(self._test_in_forge)
        forge_row.addWidget(deliver_btn)
        forge_row.addWidget(test_btn)
        self._forge_test_btn = test_btn
        btn_layout.addLayout(forge_row)

        comfy_btn = QPushButton("📤 Deliver to ComfyUI")
        comfy_btn.setToolTip("Copy the trained LoRA into your ComfyUI models/loras folder "
                             "(set it in Setup → Forge / API)")
        comfy_btn.clicked.connect(self._deliver_to_comfyui)
        btn_layout.addWidget(comfy_btn)

        self._config_path_label = QLabel("No config generated yet")
        self._config_path_label.setObjectName("label_field")
        self._config_path_label.setWordWrap(True)
        self._config_path_label.setStyleSheet("font-size: 11px; color: #8a8a93;")
        btn_layout.addWidget(self._config_path_label)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a1e;")
        btn_layout.addWidget(sep)

        start_stop_row = QHBoxLayout()
        self._start_btn = QPushButton("▶  Start Training")
        self._start_btn.setObjectName("btn_start")
        self._start_btn.clicked.connect(lambda: self._start_training(confirm=True))

        self._stop_btn = QPushButton("■  Stop Training")
        self._stop_btn.setObjectName("btn_stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_training)

        start_stop_row.addWidget(self._start_btn)
        start_stop_row.addWidget(self._stop_btn)
        btn_layout.addLayout(start_stop_row)
        # Launching lives on the FRONT only — a second Start inside the Train Options
        # modal confused a tester ("Home has Start, Options has another Start"). The
        # buttons stay alive (run-state code toggles their enabled flags) but hidden.
        self._start_btn.setVisible(False)
        self._stop_btn.setVisible(False)

        # ---- Assemble left panel ----
        # LoRA name + dataset path are owned here (engine reads them) but the front page is
        # the single visible source — keep them parented (alive + kept in sync by Home) yet
        # hidden on this preview tab. The Step Calculator is relocated onto Home.
        name_grp.setParent(left_widget)
        name_grp.setVisible(False)
        ds_grp.setParent(left_widget)
        ds_grp.setVisible(False)
        self._step_calc_group = calc_grp

        # Sample Previews, Actions, and the Advanced set-once block are relocated onto the
        # Home command center (single source of truth). They stay owned & wired by this tab
        # — all engine logic is untouched — but are displayed on Home via control_panel().
        # Two-column layout: the modal was a single tall stack and felt cramped
        # (user feedback asked for a full Presets page — the columns give it page
        # room while Home stays the only control surface).
        relocated = QWidget()
        rl = QHBoxLayout(relocated)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(18)

        # Left column — the per-run dials: optimizer presets (most-requested) + previews.
        left_col = QVBoxLayout()
        left_col.setSpacing(14)
        left_col.addWidget(opt_box)
        left_col.addWidget(sample_box)
        left_col.addStretch()

        # Right column — actions + the set-once advanced blocks.
        right_col = QVBoxLayout()
        right_col.setSpacing(14)
        right_col.addWidget(btn_grp)
        adv_label = QLabel("Advanced (set once)")
        adv_label.setStyleSheet("color: #6a6a72; font-size: 11px; font-weight: 600; "
                                "letter-spacing: 1px; padding-top: 6px;")
        right_col.addWidget(adv_label)
        right_col.addWidget(gen_btn)
        for box in (sets_box, run_box, config_box):
            right_col.addWidget(box)
        right_col.addStretch()

        rl.addLayout(left_col, 1)
        rl.addLayout(right_col, 1)
        self._relocated_controls = relocated

        left_layout.addStretch()
        self._update_name_required_style()
        self._refresh_lowvram_indicator()

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setMinimumWidth(360)
        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # ---- Right panel: progress + log ----
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(12, 20, 20, 20)
        right_layout.setSpacing(10)

        log_title = QLabel("Training Progress & Log")
        log_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #d4af37;")
        right_layout.addWidget(log_title)

        # Thick shared progress widget (same one used on Home)
        self._run_progress = RunProgress()
        right_layout.addWidget(self._run_progress)

        # Tick marks showing where preview images will render
        self._tickbar = TickBar()
        right_layout.addWidget(self._tickbar)

        # Analog dials — Epoch / Loss / Speed / ETA, live from the training log
        self._dials = DialRow()
        right_layout.addWidget(self._dials)

        # Live sample preview (filled from {output_dir}/sample during training).
        # Grouped into one labeled, portrait-tiled row per epoch — newest on top — so
        # the earliest epoch that already looks right is obvious at a glance.
        preview_head = QHBoxLayout()
        preview_title = QLabel("Live Preview")
        preview_title.setStyleSheet("font-size: 12px; font-weight: 600; color: #8a8a93;")
        preview_head.addWidget(preview_title)
        preview_head.addStretch()
        right_layout.addLayout(preview_head)
        self._preview_container = QWidget()
        self._preview_grid = QGridLayout(self._preview_container)
        self._preview_grid.setContentsMargins(0, 0, 0, 0)
        self._preview_grid.setHorizontalSpacing(8)
        self._preview_grid.setVerticalSpacing(8)
        self._preview_grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._preview_hint = QLabel("Preview images appear here as training reaches each tick mark above.")
        self._preview_hint.setStyleSheet("font-size: 11px; color: #8a8a93; font-style: italic;")
        self._preview_grid.addWidget(self._preview_hint, 0, 0, 1, PREVIEW_COLS)
        self._preview_scroll = QScrollArea()
        self._preview_scroll.setWidgetResizable(True)
        self._preview_scroll.setWidget(self._preview_container)
        # Grows with the window rather than a fixed 430 px: on a short window the fixed
        # height plus the dials overflowed the column and the log was drawn on top of
        # the previews. The previews get most of the spare height; the log keeps a
        # readable minimum below them.
        self._preview_scroll.setMinimumHeight(220)
        self._preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        right_layout.addWidget(self._preview_scroll, 3)

        # Log output
        self._log_edit = QTextEdit()
        self._log_edit.setReadOnly(True)
        self._log_edit.setObjectName("log_output")
        self._log_edit.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; "
            "background-color: #0c0b0a; color: #c6c6ce; "
            "border: 1px solid #2a2a1e; border-radius: 5px;"
        )
        self._log_edit.setMinimumHeight(110)
        right_layout.addWidget(self._log_edit, 1)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([640, 460])

    # ------------------------------------------------------------------
    # Trainer signals
    # ------------------------------------------------------------------

    def _connect_trainer(self):
        self._trainer.training_started.connect(self._on_training_started)
        self._trainer.training_finished.connect(self._on_training_finished)
        self._trainer.log_line.connect(self._on_log_line)
        self._trainer.safety_note.connect(self.status_message.emit)
        self._trainer.progress_updated.connect(self._on_progress_updated)

    def _rp(self, **payload):
        """Update the Train tab's RunProgress and mirror the same payload to Home."""
        self._run_progress.apply(payload)
        self.run_progress.emit(payload)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _soft_cap(self) -> int:
        return models.get(self._model).steps.soft_cap_steps

    def _suggested_steps(self) -> int:
        """Recommended step count from subject type, image count, and roster size.

        Delegates to the shared core.step_calculator so Home and Train never drift.
        """
        return suggest_target_steps(
            self._lora_type_for_subject(), self._image_count,
            n_characters=self._detected_character_count(),
            uncapped=self._uncap_check.isChecked(), model=self._model)

    def _detected_character_count(self) -> int:
        """Distinct named characters in the loaded dataset's roster (>=1)."""
        if not self._dataset_path:
            return 1
        try:
            from core import characters as ch
            n = len([c for c in ch.load(self._dataset_path).roster if c.token.strip()])
            return max(n, 1)
        except Exception:
            return 1

    _OPT_NOTES = {
        "prodigy": ("Prodigy+ ScheduleFree auto-tunes the learning rate and needs no "
                    "schedule — the most forgiving choice for anchoring concepts."),
        "adamw8bit": ("AdamW8bit with a constant learning rate — the classic Civitai-era "
                      "recipe, handy for comparing against older runs. Uses the learning "
                      "rate above (default 1e-4)."),
    }
    _OPT_TILE = {"prodigy": "Prodigy", "adamw8bit": "AdamW8bit"}

    def _current_optimizer(self) -> str:
        return self._optimizer_combo.currentData() or "prodigy"

    # OneTrainer optimizer enum -> Home tile name.
    _OT_OPT_TILE = {"ADAMW_8BIT": "AdamW8bit", "ADAMW": "AdamW", "PRODIGY": "Prodigy",
                    "PRODIGY_PLUS_SCHEDULE_FREE": "Prodigy+ SF", "ADAFACTOR": "Adafactor"}

    def optimizer_label(self) -> str:
        """Short name for the Home cockpit tile."""
        if self.engine() == models.ONETRAINER:
            return self.network_summary()[0]
        return self._OPT_TILE.get(self._current_optimizer(), "Prodigy")

    def network_summary(self) -> tuple:
        """(optimizer label, rank, alpha, resolution px) the next run will really use.
        Kohya runs read this tab's controls; a OneTrainer run reads its preset with
        the advanced overrides laid over it, since those controls don't drive it."""
        if self.engine() != models.ONETRAINER:
            return (self._OPT_TILE.get(self._current_optimizer(), "Prodigy"),
                    self._dim_spin.value(), self._alpha_spin.value(), 1024)
        from core import config_overrides
        from core.engines.onetrainer import preset
        try:
            cfg = config_overrides.apply(preset.load_template(), self._config_overrides)
        except ValueError:
            cfg = preset.load_template()
        opt = str(cfg.get("optimizer", {}).get("optimizer", ""))
        alpha = float(cfg.get("lora_alpha", 0))
        return (self._OT_OPT_TILE.get(opt, opt.replace("_", " ").title()),
                int(cfg.get("lora_rank", 0)), int(alpha) if alpha.is_integer() else alpha,
                int(str(cfg.get("resolution", "0")).split(",")[0].split("x")[0]))

    def _set_optimizer(self, optimizer: str):
        idx = self._optimizer_combo.findData((optimizer or "prodigy").lower())
        self._optimizer_combo.setCurrentIndex(idx if idx >= 0 else 0)

    def _set_resolution(self, resolution: int):
        idx = self._resolution_combo.findData(int(resolution or 1024))
        # Unknown value (hand-edited set JSON) falls back to the 1024 default entry.
        self._resolution_combo.setCurrentIndex(idx if idx >= 0 else 2)

    def _on_optimizer_changed(self, *_):
        opt = self._current_optimizer()
        self._lr_row_widget.setVisible(opt == "adamw8bit")
        self._opt_note.setText(self._OPT_NOTES.get(opt, ""))
        self.optimizer_changed.emit(self.optimizer_label())
        self._update_config_summary()

    def _update_config_summary(self):
        self._config_summary.setText(get_config_summary(
            optimizer=self._current_optimizer(),
            network_dim=self._dim_spin.value(),
            network_alpha=self._alpha_spin.value(),
            train_text_encoder=self._train_text_encoder,
            resolution=self._resolution_combo.currentData(),
        ))

    def _on_subject_changed(self):
        self._apply_suggestion()
        self._recalculate()
        self.subject_type_changed.emit()
        self._refresh_readiness_summary()

    def _on_uncap_toggled(self, checked: bool):
        """Show/hide the warning, persist the choice, and re-suggest under the new cap state."""
        self._uncap_warn.setVisible(checked)
        if self._app_settings:
            self._app_settings.set("default_uncap_steps", checked)
        self._apply_suggestion()
        self._recalculate()

    def is_style_subject(self) -> bool:
        """True when training an art style — naming is genuinely not needed then."""
        return self._subject_combo.currentText().strip().lower().startswith("art style")

    def _style_readiness(self, level: str):
        """Color the readiness summary: 'dim' (no dataset), 'ok' (green), 'warn' (amber)."""
        color = {"dim": "#8a8a93", "ok": "#7ed957", "warn": "#e0a93c"}.get(level, "#8a8a93")
        self._readiness_summary.setStyleSheet(
            f"color:{color}; font-size:12px; font-weight:600; padding:6px 8px; "
            "background-color:#161208; border:1px solid #3a3a1f; border-radius:5px;")

    def _refresh_readiness_summary(self):
        """Recompute the at-a-glance readiness line from the loaded dataset folder."""
        from core import workflow
        folder = self._dataset_path
        if not folder:
            self._readiness_summary.setText("Load a dataset in the Dataset tab to begin.")
            self._style_readiness("dim")
            return
        load = workflow.dataset_state(folder)
        name = workflow.naming_state(folder)
        cap = workflow.caption_state(folder)
        parts = [f"✓ {load['images']} images" if load["done"] else "⚠ no images found"]
        if self.is_style_subject():
            parts.append("naming not needed for styles")
        elif name["done"]:
            parts.append(f"✓ {name['named']} named")
        else:
            parts.append("naming optional")
        if cap["done"]:
            parts.append("✓ captioned")
        elif cap["captioned"]:
            parts.append(f"⚠ {cap['captioned']}/{cap['images']} captioned")
        else:
            parts.append("⚠ not captioned")
        self._readiness_summary.setText("    ·    ".join(parts))
        self._style_readiness("ok" if (load["done"] and cap["done"]) else "warn")

    def _apply_suggestion(self):
        if models.get(self._model).steps is None:   # engine sizes the run itself (Auto)
            self._suggest_label.setText("")
            return
        if self._image_count <= 0:
            self._suggest_label.setText("")
            return
        suggested = self._suggested_steps()
        # Block valueChanged signal so we don't double-recalculate
        self._target_steps_spin.blockSignals(True)
        self._target_steps_spin.setValue(suggested)
        self._target_steps_spin.blockSignals(False)
        if (not self._uncap_check.isChecked()
                and is_capped(self._lora_type_for_subject(), self._image_count,
                          model=self._model)):
            self._suggest_label.setText(
                f"(suggested · capped at {self._soft_cap():,} — uncap to train longer)")
        else:
            self._suggest_label.setText("(suggested)")

    def _browse_dataset(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Dataset Folder", self._dataset_path or ""
        )
        if folder:
            from core.dataset_manager import count_images_in_folder
            count = count_images_in_folder(folder)
            self.set_dataset(folder, count)

    def _update_name_required_style(self):
        """Red outline + bold gold text on the required LoRA-name field while it's empty."""
        empty = not self._lora_name_edit.text().strip()
        if empty:
            self._lora_name_edit.setStyleSheet(
                "QLineEdit { font-size: 16px; font-weight: 700; color: #f4d160; "
                "border: 2px solid #b8442e; border-radius: 6px; padding: 4px 10px; }"
                "QLineEdit:focus { border: 2px solid #d4af37; }"
            )
        else:
            self._lora_name_edit.setStyleSheet(
                "QLineEdit { font-size: 16px; font-weight: 700; color: #f4d160; "
                "border: 1px solid #3a3a1f; border-radius: 6px; padding: 4px 10px; }"
                "QLineEdit:focus { border: 1px solid #d4af37; }"
            )

    def _on_lora_name_changed(self):
        # Reset config path label when name changes
        self._config_path_label.setText("Config not yet generated.")
        self._config_path_label.setStyleSheet("font-size: 11px; color: #8a8a93;")
        self._refresh_resume_option()

    def build_run_definition(self):
        """Snapshot current settings into a RunDefinition. Returns (rd|None, message)."""
        from core.batch import RunDefinition
        valid, msg = self._validate_for_model()
        if not valid:
            return None, msg
        self._ensure_sample_prompts()
        s = QSettings(SETTINGS_ORG, SETTINGS_APP)
        model_index, threshold, _overwrite = read_tagger_defaults()
        _label, tagger_model_id, tagger_use_onnx = TAGGER_MODELS[model_index]
        caption_order = "tags_first" if s.value("combine_order", 0, type=int) == 1 else "nl_first"
        describe_id, describe_cache, _describe_label = read_describe_defaults()
        rd = RunDefinition(
            lora_name=self._lora_name_edit.text().strip(),
            dataset_folder=self._dataset_path,
            image_count=self._image_count,
            trigger_word=self._trigger_word,
            optimizer=self._current_optimizer(),
            learning_rate=self._lr_spin.value(),
            network_dim=self._dim_spin.value(),
            network_alpha=self._alpha_spin.value(),
            train_text_encoder=self._train_text_encoder,
            target_steps=self._target_steps_spin.value(),
            resolution=self._resolution_combo.currentData(),
            enable_bucket=self._bucket_check.isChecked(),
            save_state=self._save_state_check.isChecked(),
            save_every_n_steps=self._ckpt_steps_spin.value(),
            save_every_n_epochs=self._save_epochs_spin.value(),
            save_last_n_epochs=self._keep_epochs_spin.value(),
            network_weights=self._network_weights_edit.text().strip(),
            embed_metadata=self._metadata_check.isChecked(),
            sample_enabled=self._sample_enable_check.isChecked(),
            sample_prompts=[ln for ln in self._sample_prompts_edit.toPlainText().splitlines() if ln.strip()],
            subject_type=self._lora_type_for_subject(),
            quality_prefix=self._quality_prefix,
            caption_order=caption_order,
            tagger_model_id=tagger_model_id,
            tagger_threshold=threshold,
            tagger_use_onnx=tagger_use_onnx,
            describe_model_id=describe_id,
            describe_cache_dir=describe_cache or "",
            caption_rules=parse_rules(AppSettings().get("caption_rules_json")),
            style_anchor=self._dataset_style_anchor(),
            sdscripts_path=self._setup_path,
            dit_path=self._dit_path,
            qwen3_path=self._qwen3_path,
            vae_path=self._vae_path,
            output_dir=self._output_dir,
            model=self._model,
            onetrainer_root=self._onetrainer_root,
            caption_style=self._caption_style,
            config_overrides=dict(self._config_overrides),
            debug_profiles=bool(AppSettings().get("debug_profiles")),
            added_folders=list(self._added_folders),
            boosted=list(self._boosted),
        )
        return rd, ""

    def apply_run_definition(self, rd):
        """Inverse of build_run_definition: push a saved set back into the widgets."""
        self.set_model(getattr(rd, "model", "") or models.DEFAULT_MODEL)
        self.set_config_overrides(getattr(rd, "config_overrides", None) or {})
        if getattr(rd, "caption_style", ""):
            self.set_caption_style(rd.caption_style)
        self._lora_name_edit.setText(rd.lora_name or "")
        self._set_optimizer(getattr(rd, "optimizer", "prodigy"))
        self._lr_spin.setValue(rd.learning_rate)
        self._dim_spin.setValue(rd.network_dim)
        self._alpha_spin.setValue(rd.network_alpha)
        self._train_text_encoder = rd.train_text_encoder
        self._target_steps_spin.setValue(rd.target_steps)
        self._set_resolution(getattr(rd, "resolution", 1024))
        self._bucket_check.setChecked(rd.enable_bucket)
        self._save_state_check.setChecked(rd.save_state)
        self._ckpt_steps_spin.setValue(rd.save_every_n_steps)
        self._save_epochs_spin.setValue(getattr(rd, "save_every_n_epochs", 0))
        self._keep_epochs_spin.setValue(getattr(rd, "save_last_n_epochs", 3))
        self._network_weights_edit.setText(rd.network_weights or "")
        self._metadata_check.setChecked(rd.embed_metadata)
        # Not restored from the set: previews are on unless switched off for this one run.
        self._sample_enable_check.setChecked(True)
        self._sample_prompts_edit.setPlainText("\n".join(rd.sample_prompts or []))
        idx = {"character": 0, "concept": 1, "style": 2}.get(rd.subject_type, 0)
        self._subject_combo.setCurrentIndex(idx)
        # Internal dataset/trigger state used by config generation
        self._dataset_path = rd.dataset_folder
        self._added_folders = list(getattr(rd, "added_folders", None) or [])
        self._boosted = list(getattr(rd, "boosted", None) or [])
        self._image_count = rd.image_count
        self._trigger_word = rd.trigger_word
        self.set_quality_prefix(getattr(rd, "quality_prefix", "") or "")
        if rd.dataset_folder:
            self._dataset_path_edit.setText(rd.dataset_folder)
        self._recalculate()
        self._refresh_resume_option()
        # Ask MainWindow to load the dataset into the Dataset tab + restore trigger + prefix
        self.load_set_requested.emit(
            rd.dataset_folder or "", rd.trigger_word or "", self._quality_prefix)

    def _refresh_sets_combo(self):
        from core import sets
        self._sets_combo.blockSignals(True)
        self._sets_combo.clear()
        self._sets_combo.addItems(sets.list_sets())
        self._sets_combo.blockSignals(False)

    def refresh_sets(self):
        """Public refresh for MainWindow — autosave creates/updates sets outside this tab."""
        self._refresh_sets_combo()

    def _restore_captions_from_set(self):
        from core import sets
        name = self._sets_combo.currentText().strip()
        if not name:
            QMessageBox.information(self, "Restore Captions", "Pick a saved set first.")
            return
        snaps = sets.list_caption_snapshots(name)
        if not snaps:
            QMessageBox.information(
                self, "Restore Captions",
                f"No caption snapshots exist for '{name}' yet.\n\n"
                "They're saved automatically when captioning finishes and when the "
                "final .txt files are built.")
            return
        rd = sets.load_set(name)
        folder = (rd.dataset_folder if rd else "") or self._dataset_path
        if not folder or not Path(folder).is_dir():
            QMessageBox.warning(self, "Restore Captions",
                                "The set's dataset folder no longer exists.")
            return
        if len(snaps) > 1:
            box = QMessageBox(self)
            box.setWindowTitle("Restore Captions")
            box.setIcon(QMessageBox.Question)
            box.setText(f"'{name}' has two restore points. Which one?")
            processed_btn = box.addButton(
                f"Final captions ({snaps['processed']} files)", QMessageBox.AcceptRole)
            captioned_btn = box.addButton(
                f"Raw caption passes ({snaps['captioned']} files)", QMessageBox.AcceptRole)
            cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
            box.setDefaultButton(processed_btn)
            box.exec()
            clicked = box.clickedButton()
            if clicked is cancel_btn or clicked is None:
                return
            stage = "processed" if clicked is processed_btn else "captioned"
        else:
            stage = next(iter(snaps))
        if QMessageBox.question(
            self, "Restore Captions",
            f"Overwrite the caption files in\n{folder}\nwith the '{stage}' snapshot "
            f"({snaps[stage]} files)?",
        ) != QMessageBox.Yes:
            return
        n = sets.restore_captions(folder, name, stage)
        # Rescan the folder so the Dataset gallery shows the restored captions. This is a
        # caption-file rescan, not a full set restore, so the trigger word is left alone —
        # but the prefix is this same named set's own value, not a foreign stale one, so
        # it's safe (and correct) to pass it through.
        self.load_set_requested.emit(folder, "", (rd.quality_prefix if rd else "") or "")
        self.status_message.emit(
            f"Restored {n} caption file(s) from '{name}' ({stage}).")

    def _save_set(self):
        from core import sets
        rd, msg = self.build_run_definition()
        if rd is None:
            QMessageBox.warning(self, "Cannot Save Set", msg)
            return
        name = self._set_name_edit.text().strip()
        decision = sets.set_save_decision(name, sets.list_sets())
        if decision == "empty":
            QMessageBox.information(self, "Save Set", "Enter a set name first.")
            return
        if decision == "exists":
            if QMessageBox.question(
                self, "Overwrite Set",
                f"A set named '{name}' already exists. Overwrite it?",
            ) != QMessageBox.Yes:
                return
        sets.save_set(name, rd)
        self._refresh_sets_combo()
        self._sets_combo.setCurrentText(name)
        self._set_name_edit.clear()
        self.status_message.emit(f"Saved set '{name}'.")

    def _load_set(self):
        from core import sets
        name = self._sets_combo.currentText().strip()
        if not name:
            return
        rd = sets.load_set(name)
        if rd is None:
            QMessageBox.warning(self, "Load Set", f"Could not load set '{name}'.")
            return
        self.apply_run_definition(rd)
        self.status_message.emit(f"Loaded set '{name}'.")

    def _delete_set(self):
        from core import sets
        name = self._sets_combo.currentText().strip()
        if not name:
            return
        if QMessageBox.question(self, "Delete Set", f"Delete set '{name}'?") \
                != QMessageBox.Yes:
            return
        sets.delete_set(name)
        self._refresh_sets_combo()
        self.status_message.emit(f"Deleted set '{name}'.")

    def show_recovery_banner(self, rd):
        self.refresh_past_runs()
        if any(r.name == rd.lora_name and r.can_continue for r in self._past_runs):
            return          # its Past runs row already offers Train further
        from core.state_utils import find_saved_state
        from pathlib import Path as _P
        state = find_saved_state(rd.output_dir, rd.lora_name)
        where = _P(state).name if state else "a saved state"
        self._recovery_label.setText(
            f"⚠ '{rd.lora_name}' was interrupted — resume from {where}?")
        if getattr(self, "_recovery_connected", False):
            self._recovery_btn.clicked.disconnect()
        self._recovery_btn.clicked.connect(lambda: self._restore_interrupted(rd))
        self._recovery_connected = True
        self._recovery_banner.setVisible(True)

    def _dismiss_recovery(self):
        self._recovery_banner.setVisible(False)

    def _restore_interrupted(self, rd):
        self.apply_run_definition(rd)
        if self._resume_state_path:
            self._resume_check.setChecked(True)
        self._recovery_banner.setVisible(False)
        self.status_message.emit(
            f"Restored '{rd.lora_name}'. Review and Start to resume.")

    # ---- Past runs ----

    def refresh_past_runs(self):
        from core import past_runs
        while self._past_rows.count():
            w = self._past_rows.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        try:
            runs = past_runs.list_runs(self._output_dir, self._onetrainer_root)
        except OSError as e:
            self.status_message.emit(f"Could not read past runs: {e}")
            runs = []
        busy = self.is_training()
        for run in runs:
            self._past_rows.addWidget(self._past_run_row(run, busy))
        self._past_runs = runs
        self._past_box.setVisible(bool(runs))

    def _past_run_row(self, run, busy: bool) -> QWidget:
        from core import run_manifest
        row = QWidget()
        rv = QVBoxLayout(row)
        rv.setContentsMargins(0, 0, 0, 4)
        rv.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        h = QHBoxLayout()           # the three actions, under the name
        h.setSpacing(6)
        rv.addLayout(top)
        rv.addLayout(h)
        detail = f"{models.get(run.rd.model).name} · {run.steps_done:,} steps trained"
        if run.problem:
            detail += f" · {run.problem}"
        elif run.status in (run_manifest.RUNNING, run_manifest.INTERRUPTED):
            detail += " · stopped early"
        label = QLabel(f"<b>{run.name}</b><br><span style='color:#8a8a93;'>{detail}</span>")
        label.setWordWrap(True)
        label.setToolTip(run.run_dir)
        top.addWidget(label, 1)
        further = QPushButton("Train further")
        further.setEnabled(run.can_continue and not busy)
        further.setToolTip(
            f"Can't train further: {run.problem}." if run.problem else
            f"Continue from {Path(run.resume_from).name} and train more steps.")
        further.clicked.connect(lambda _=False, r=run: self._train_further(r))
        h.addWidget(further)
        add = QPushButton("Add character")
        add.setEnabled(run.can_continue and not busy)
        add.setToolTip(
            f"Can't add to it: {run.problem}." if run.problem else
            "Add a character or element: pick new pictures, name them, and train "
            "them in further — shown "
            f"{self._emphasis():g}x as often as the set's own pictures.")
        add.clicked.connect(lambda _=False, r=run: self._add_to_run(r))
        h.addWidget(add)
        boost = QPushButton("Boost")
        boost.setEnabled(run.can_continue and not busy)
        boosted = list(getattr(run.rd, "boosted", None) or [])
        boost.setToolTip(
            f"Can't boost: {run.problem}." if run.problem else
            "Pick characters already in the set to show "
            f"{self._emphasis():g}x as often, and train further."
            + (f" Boosted now: {', '.join(boosted)}." if boosted else ""))
        boost.clicked.connect(lambda _=False, r=run: self._boost_run(r))
        h.addWidget(boost)
        delete = QPushButton("✕")
        delete.setObjectName("af_icon_btn")
        delete.setFixedSize(28, 28)
        delete.setEnabled(not busy)
        delete.setToolTip("Delete this run's training files (keeps the finished LoRA)")
        delete.clicked.connect(lambda _=False, r=run: self._delete_past_run(r))
        top.addWidget(delete, 0, Qt.AlignTop)
        h.addStretch()
        return row

    def _further_default(self, run) -> int:
        """More steps to offer: the rest of a run that stopped early, else a quarter
        of what it has trained so far."""
        target = int(getattr(run.rd, "target_steps", 0) or 0)
        if target > run.steps_done:
            return target - run.steps_done
        return max(250, round(run.steps_done / 4 / 50) * 50)

    def _train_further(self, run, more: int = 0):
        """Continue `run` for `more` steps (asked for when 0)."""
        from PySide6.QtWidgets import QInputDialog
        if self.is_training():
            self.status_message.emit("Finish or stop the current run first.")
            return
        if not run.can_continue:
            QMessageBox.warning(self, "Train Further", f"Can't train '{run.name}' further: "
                                f"{run.problem}.")
            return
        if not more:
            more, ok = QInputDialog.getInt(
                self, "Train Further",
                f"'{run.name}' has {run.steps_done:,} steps behind it.\nHow many more steps?",
                self._further_default(run), 50, 40000, 50)
            if not ok:
                return
        rd = run.rd
        rd.output_dir = self._output_dir
        original_target = rd.target_steps
        self.apply_run_definition(rd)
        try:
            if run.engine == models.ONETRAINER:
                self._target_steps_spin.setValue(run.steps_done + more)
                self._continue_epoch = run.epochs_done
            else:
                # Loading the dataset re-suggests a step target; put the run's own
                # back so its epochs keep the repeats they trained with.
                self._target_steps_spin.setValue(original_target)
                params = dict(self._training_params)
                per_epoch = int(params.get("steps_per_epoch") or 0)
                if not per_epoch:
                    QMessageBox.warning(self, "Train Further",
                                        "The dataset has no images to train on.")
                    return
                # sd-scripts resumes at the start of the epoch the state is in.
                epochs = run.steps_done // per_epoch + max(1, -(-more // per_epoch))
                params.update(epochs=epochs, total_steps=epochs * per_epoch,
                              exposures_per_image=params.get("repeats", 0) * epochs)
                self._training_params = params
                self._resume_state_path = run.resume_from
                self._resume_check.setText(
                    f"Resume from last saved state ({Path(run.resume_from).name})")
                self._resume_check.setVisible(True)
                self._resume_check.setChecked(True)
            self._start_training(confirm=True)
        finally:
            self._continue_epoch = 0

    # ---- Add character / element ----

    def _emphasis(self) -> float:
        from core import added_sets
        return added_sets.emphasis(self._app_settings)

    def _weighted_image_count(self) -> int:
        from core import added_sets
        if not (self._added_folders or self._boosted):
            return self._image_count
        return added_sets.weighted_count(self._image_count, self._dataset_path,
                                         self._added_folders, self._emphasis(),
                                         self._boosted)

    def _added_subsets(self, base_repeats: int) -> list:
        from core import added_sets
        if not (self._added_folders or self._boosted):
            return []
        return [(path, added_sets.kohya_repeats(base_repeats, w)) for path, _n, w in
                added_sets.training_folders(self._dataset_path, self._added_folders,
                                            self._boosted, self._emphasis())]

    def _add_to_run(self, run):
        """Copy new pictures into a named sub-folder of the run's dataset, caption the
        ones that came without captions, then train the run further on everything
        with the new pictures weighted up."""
        from PySide6.QtWidgets import QInputDialog
        from core import added_sets
        from core.dataset_manager import SUPPORTED_EXTENSIONS
        if self.is_training() or self._add_runner is not None:
            self.status_message.emit("Finish or stop the current run first.")
            return
        if not run.can_continue:
            QMessageBox.warning(self, "Add Character / Element",
                                f"Can't add to '{run.name}': {run.problem}.")
            return
        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self, f"Pictures to add to '{run.name}'", run.rd.dataset_folder,
            f"Images ({patterns})")
        if not files:
            return
        name, ok = QInputDialog.getText(
            self, "Add Character / Element",
            f"Name for these {len(files)} picture(s) — it becomes their trigger word:")
        if not ok or not name.strip():
            return
        more, ok = QInputDialog.getInt(
            self, "Add Character / Element",
            f"'{run.name}' has {run.steps_done:,} steps behind it.\n"
            f"How many more steps? The new pictures are shown {self._emphasis():g}x "
            "as often as the rest.", 3000, 50, 40000, 50)
        if not ok:
            return
        try:
            sub, copied = added_sets.add_pictures(run.rd.dataset_folder, name, files)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Add Character / Element", str(e))
            return
        if not copied:
            QMessageBox.warning(self, "Add Character / Element", "None of those files "
                                "are pictures the trainer can read.")
            return
        if sub not in run.rd.added_folders:
            run.rd.added_folders = list(run.rd.added_folders) + [sub]
        folder = str(Path(run.rd.dataset_folder) / sub)
        self.status_message.emit(f"Added {copied} picture(s) to {folder}.")
        if added_sets.uncaptioned(folder):
            self._caption_added(run, folder, name.strip(), more)
        else:
            self._train_further(run, more)

    def _boost_run(self, run):
        """Choose which of the set's characters train at the emphasis weight, then
        train further."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QInputDialog, QListWidget
        from PySide6.QtWidgets import QListWidgetItem
        from core import added_sets
        if self.is_training():
            self.status_message.emit("Finish or stop the current run first.")
            return
        if not run.can_continue:
            QMessageBox.warning(self, "Boost Characters",
                                f"Can't boost '{run.name}': {run.problem}.")
            return
        found = added_sets.subjects(run.rd.dataset_folder)
        if not found:
            QMessageBox.warning(self, "Boost Characters", "No character names were found "
                                "in this set's file names (NAME_SERIAL_CATEGORY).")
            return
        current = {b.lower() for b in (getattr(run.rd, "boosted", None) or [])}
        dlg = QDialog(self)
        dlg.setWindowTitle("Boost Characters")
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(
            f"Checked characters are shown {self._emphasis():g}x as often in the next "
            "Train further. Group shots count for everyone in them."))
        picks = QListWidget()
        for subject, count in found:
            item = QListWidgetItem(f"{subject}  —  {count} picture(s)")
            item.setData(Qt.UserRole, subject)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if subject.lower() in current else Qt.Unchecked)
            picks.addItem(item)
        v.addWidget(picks)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        v.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        chosen = [picks.item(i).data(Qt.UserRole) for i in range(picks.count())
                  if picks.item(i).checkState() == Qt.Checked]
        more, ok = QInputDialog.getInt(
            self, "Boost Characters",
            f"'{run.name}' has {run.steps_done:,} steps behind it.\nHow many more steps?",
            self._further_default(run), 50, 40000, 50)
        if not ok:
            return
        run.rd.boosted = chosen
        self._train_further(run, more)

    def _caption_added(self, run, folder: str, trigger: str, more: int):
        from core import caption_policy
        from core.caption_runner import CaptionRunner
        reason = self._gpu_busy_check()
        if reason:
            QMessageBox.warning(self, "Add Character / Element",
                                f"Cannot caption the new pictures — {reason}.")
            return
        rd = run.rd
        job = rd.to_caption_job(self._setup_path, "", caption_policy.KEEP)
        job.dataset_folder = folder
        job.trigger = trigger
        # The set's own trigger and prefix still lead, so the new pictures are
        # learned in the set's style.
        job.prefix = ", ".join(b for b in (rd.trigger_word.strip(),
                                           (rd.quality_prefix or "").strip()) if b)
        runner = CaptionRunner(self)
        runner.log_line.connect(self._on_log_line)
        runner.finished.connect(
            lambda ok, r=run, m=more: self._on_added_captioned(ok, r, m))
        self._add_runner = runner
        self._log_edit.clear()
        self._on_log_line(f"[LoRA Forge] Captioning the new pictures in {folder}…")
        self._rp(kind="phase", label="Captioning new pictures…")
        if not runner.start(job):
            self._add_runner = None
            QMessageBox.warning(self, "Add Character / Element",
                                "Captioning could not start — check the sd-scripts path "
                                "in Setup.")

    def _on_added_captioned(self, ok: bool, run, more: int):
        runner, self._add_runner = self._add_runner, None
        if runner is not None:
            runner.deleteLater()
        if not ok:
            self._rp(kind="error", label="Captioning stopped")
            self.status_message.emit("Captioning the new pictures stopped; nothing was "
                                     "trained. The pictures are kept in the set.")
            return
        self._train_further(run, more)

    def _delete_past_run(self, run):
        from core import past_runs
        if self.is_training():
            self.status_message.emit("Finish or stop the current run first.")
            return
        kept = (f"{run.name}.safetensors (the finished LoRA)" if run.has_lora
                else "nothing — this run never finished a LoRA")
        reply = QMessageBox.question(
            self, "Delete Training Files",
            f"Delete the training files for '{run.name}'?\n\n"
            "This removes its epoch and step saves, saved states, backups, caches, "
            f"previews, logs and configs from:\n{run.run_dir}\n\n"
            f"Kept: {kept}. Your dataset images and caption files are not touched.\n\n"
            "This can't be undone, and the run can't be trained further afterwards.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        try:
            removed = past_runs.delete_training_files(run, self._output_dir)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Delete Training Files",
                                f"Could not delete everything for '{run.name}': {e}")
            self.refresh_past_runs()
            return
        self.status_message.emit(f"Deleted {removed} training item(s) for '{run.name}'.")
        self.refresh_past_runs()

    def _resume_step_offset(self) -> int:
        """Steps already behind a Kohya resume: sd-scripts restarts at the start of
        the epoch its state is in, so whole epochs only."""
        if not (self._resume_check.isChecked() and self._resume_state_path):
            return 0
        from core.past_runs import kohya_progress
        steps, _epochs = kohya_progress(self._resume_state_path)
        per_epoch = int((self._training_params or {}).get("steps_per_epoch") or 0)
        return (steps // per_epoch) * per_epoch if per_epoch else 0

    def _add_to_batch(self):
        rd, msg = self.build_run_definition()
        if rd is None:
            QMessageBox.warning(self, "Cannot Add to Batch", msg)
            return
        if models.get(rd.model).auto_memory:
            # A GPU under the model's floor can never run it; say so now, not mid-queue.
            from core import moss_memory, moss_run
            try:
                moss_run.launch_plan()
            except moss_memory.MossVramError as e:
                QMessageBox.warning(self, "Cannot Add to Batch", str(e))
                return
        self.add_to_batch_requested.emit(rd)
        self.reset_previews_to_on()
        self.status_message.emit(f"Added '{rd.lora_name}' to batch queue.")

    def _browse_network_weights(self):
        start = self._output_dir or ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select LoRA to continue from", start, "Safetensors (*.safetensors)")
        if path:
            self._network_weights_edit.setText(path)

    # ------------------------------------------------------------------
    # Sample prompts + preview schedule
    # ------------------------------------------------------------------

    def _lora_type_for_subject(self) -> str:
        return {0: "character", 1: "concept", 2: "style"}.get(
            self._subject_combo.currentIndex(), "")

    def _maybe_autofill_sample_prompts(self, folder_path: str):
        """On a NEW dataset, refresh the sample box from the dataset's own captions:
        grab N random real caption blocks when every image is captioned, otherwise
        clear it so a previous dataset's prompts never linger. Fires once per folder."""
        if not folder_path or folder_path == self._sample_autofill_folder:
            return
        self._sample_autofill_folder = folder_path
        from core.workflow import caption_state
        if caption_state(folder_path).get("done"):
            self._fill_sample_prompts(folder_path)
        else:
            self._sample_prompts_edit.clear()

    def _fill_sample_prompts(self, folder_path: str):
        """Drop verbatim caption blocks into the box: one per named character, topped up
        with random captions to at least SAMPLE_COUNT previews."""
        from core.sample_prompts import preview_caption_blocks
        blocks = preview_caption_blocks(folder_path, SAMPLE_COUNT)
        if not blocks:
            return
        self._sample_prompts_edit.setPlainText("\n".join(blocks))
        self._sample_enable_check.setChecked(True)
        self.status_message.emit(f"Filled {len(blocks)} sample prompt(s) from the dataset.")

    def _ensure_sample_prompts(self):
        """Guarantee real dataset captions back the previews before a run is snapshotted
        or launched. The box is session-ephemeral and the load-time autofill fires before
        captioning exists (load → caption → train), so an untouched box would otherwise
        reach the trainer empty and previews would collapse to a single trigger-only
        image per epoch. Fills only when empty — never clobbers authored prompts."""
        if not self._sample_enable_check.isChecked():
            return
        if self._sample_prompts_edit.toPlainText().strip():
            return
        if not self._dataset_path:
            return
        from core.workflow import caption_state
        if caption_state(self._dataset_path).get("done"):
            self._fill_sample_prompts(self._dataset_path)

    def refresh_sample_prompts_from_captions(self, *_):
        """Captioning just finished: fill the (empty) sample box from the new captions
        so the prompts are visible/editable before launch. Wired in MainWindow."""
        self._ensure_sample_prompts()

    def _on_grab_prompts_clicked(self):
        if not self._dataset_path or not Path(self._dataset_path).is_dir():
            QMessageBox.warning(self, "No Dataset", "Load a captioned dataset first.")
            return
        from core.workflow import caption_state
        if not caption_state(self._dataset_path).get("done"):
            QMessageBox.warning(
                self, "Not Fully Captioned",
                "Caption every image first — sample prompts are grabbed from the finished "
                "captions.")
            return
        self._fill_sample_prompts(self._dataset_path)

    def _dataset_style_anchor(self):
        """The style activation word (@-anchor) for the loaded dataset, if any."""
        if not self._dataset_path:
            return ""
        try:
            from core import characters as ch
            return ch.load(self._dataset_path).style_anchor.strip()
        except Exception:
            return ""

    def _sample_every(self) -> int:
        """Epochs between preview rounds for the selected model."""
        if self.engine() == models.KOHYA:
            from core.kohya_recipes import recipe
            return recipe(self._model).sample_every_n_epochs
        return SAMPLE_EVERY_N_EPOCHS

    def _sample_positions(self):
        """Return (fraction, epoch) pairs at which preview images will render, for the
        tick bar. Fractions of the run (not absolute step numbers) so the tick bar can
        rescale itself against whatever total is currently known — see TickBar."""
        params = self._training_params
        epochs = params.get("epochs", 0)
        if not epochs or not self._sample_enable_check.isChecked():
            return []
        every = self._sample_every()
        fractions = []
        if self._app_settings and self._app_settings.get("sample_at_first"):
            fractions.append((0.0, 0))
        e = every
        while e <= epochs:
            fractions.append((e / epochs, e))
            e += every
        return fractions

    def reset_previews_to_on(self):
        """Previews off lasts for one run; the next one starts with them on again."""
        self._sample_enable_check.setChecked(True)

    def _update_sample_schedule(self):
        self._tickbar.set_schedule(self._sample_positions())
        self._tickbar.set_total(self._training_params.get("total_steps", 0))

    def _refresh_resume_option(self):
        from core.state_utils import find_saved_state
        from pathlib import Path as _P
        name = self._lora_name_edit.text().strip()
        state = find_saved_state(self._output_dir, name) if (self._output_dir and name) else None
        self._resume_state_path = state
        if state:
            self._resume_check.setText(f"Resume from last saved state ({_P(state).name})")
            self._resume_check.setVisible(True)
        else:
            self._resume_check.setVisible(False)
            self._resume_check.setChecked(False)

    def _recalculate(self):
        if self.engine() == models.ONETRAINER:
            # OneTrainer plans its own epochs from the image count (Auto) or the target;
            # Kohya's calculate_training_params is meaningless here and must not run on 0.
            self._training_params = {}
            if self._image_count > 0:
                target = self.get_target_steps()
                self._step_calc_label.setText(
                    f"Krea 2 · {self.summary_steps():,} steps planned "
                    f"({'Auto' if target == 0 else 'fixed target'})")
                self._rp(kind="progress", step=0, total=self.summary_steps())
            else:
                self._step_calc_label.setText("No images loaded")
                self._rp(kind="reset")
            self._style_step_calc("ok")
            self._update_sample_schedule()
            return
        if self._image_count > 0:
            target = self._target_steps_spin.value()
            params = calculate_training_params(self._weighted_image_count(), target_steps=target,
                                              model=self._model)
            self._training_params = params
            text = format_calculation_string(params)
            if self._uncap_check.isChecked() and target > self._soft_cap():
                text += (f"\n⚠ Uncapped — {target:,} steps. Long run; watch for over-training.")
                level = "warn"
            else:
                level = "ok"
            self._step_calc_label.setText(text)
            self._style_step_calc(level)
            self._trainer.set_total_steps(params["total_steps"])
            self._rp(kind="progress", step=0, total=params["total_steps"])
        else:
            self._training_params = {}
            self._step_calc_label.setText("No images loaded")
            self._style_step_calc("ok")
            self._rp(kind="reset")
        self._update_sample_schedule()

    def _style_step_calc(self, level: str):
        """Color the step-calc readout by exposure safety: ok (gold) / warn (amber) / over (red)."""
        color, bg, border = {
            "ok": ("#f4d160", "#161208", "#3a3a1f"),
            "warn": ("#e0a93c", "#241a0a", "#6e5320"),
            "over": ("#ff6b5c", "#2a1210", "#7a2a22"),
        }.get(level, ("#f4d160", "#161208", "#3a3a1f"))
        self._step_calc_label.setStyleSheet(
            f"color: {color}; font-size: 13px; font-weight: 600; "
            f"padding: 6px; background-color: {bg}; "
            f"border: 1px solid {border}; border-radius: 5px;"
        )

    def _kohya_config_kwargs(self, run_dir: str) -> dict:
        """generate_configs arguments for the current UI, writing under run_dir."""
        params = self._training_params
        lora_name = self._lora_name_edit.text().strip()
        extra = {}
        from core.kohya_recipes import recipe
        if self._app_settings:
            extra.update(self._app_settings.build_extra_training_args())
            extra.update(self._app_settings.prepare_sample_args(
                run_dir, lora_name, self._trigger_word, self._dataset_style_anchor(),
                sample_flags=recipe(self._model).sample_flags,
                sample_every_n_epochs=recipe(self._model).sample_every_n_epochs))
        # Low-VRAM overrides (only present when the user enabled+acknowledged it this session).
        from core import lowvram
        auto_memory = models.get(self._model).auto_memory
        lv = (lowvram.get_current() or {}) if not auto_memory else {}   # auto-memory models ignore Low-VRAM
        return dict(
            model=self._model,
            memory_flags=(self._memory_flags if auto_memory else None),
            output_dir=run_dir,
            micro_batch=lv.get("micro_batch"),
            grad_accum=lv.get("grad_accum"),
            blocks_to_swap=lv.get("blocks_to_swap"),
            fp8_base=bool(lv.get("fp8_base")),
            lora_name=lora_name,
            dit_path=self._dit_path,
            qwen3_path=self._qwen3_path,
            vae_path=self._vae_path,
            dataset_folder=self._dataset_path,
            added_subsets=self._added_subsets(params["repeats"]),
            epochs=params["epochs"],
            repeats=params["repeats"],
            optimizer=self._current_optimizer(),
            learning_rate=self._lr_spin.value(),
            network_dim=self._dim_spin.value(),
            network_alpha=self._alpha_spin.value(),
            train_text_encoder=self._train_text_encoder,
            resolution=self._resolution_combo.currentData(),
            enable_bucket=self._bucket_check.isChecked(),
            save_state=self._save_state_check.isChecked(),
            save_every_n_steps=self._ckpt_steps_spin.value(),
            save_every_n_epochs=self._save_epochs_spin.value(),
            save_last_n_epochs=self._keep_epochs_spin.value(),
            resume_state_path=self._resume_state_path if self._resume_check.isChecked() else None,
            network_weights=(self._network_weights_edit.text().strip() or None),
            training_comment=(self._trigger_word if self._metadata_check.isChecked() and self._trigger_word else None),
            extra_args=extra,
        )

    def _generate_config(self):
        valid, msg = self._validate_for_config()
        if not valid:
            QMessageBox.warning(self, "Cannot Generate Config", msg)
            return

        self._ensure_sample_prompts()
        run_dir = self._run_dir()  # per-run folder: {output_dir}/{lora_name}
        try:
            main_cfg, dataset_cfg = generate_configs(
                **self._kohya_config_kwargs(run_dir), overrides=self._config_overrides)
            self._config_path = main_cfg
            self._dataset_config_path = dataset_cfg
            self._config_path_label.setText(
                f"✔ Config: {main_cfg}\n✔ Dataset: {dataset_cfg}"
            )
            self._config_path_label.setStyleSheet(
                "font-size: 11px; color: #d4af37;"
            )
            self.status_message.emit(f"Config generated: {main_cfg}")
        except Exception as e:
            QMessageBox.critical(self, "Config Error", str(e))

    def _preview_config(self):
        """Generate the exact TOMLs training will use and show them read-only.

        No parallel rendering path: this previews the same files _start_training
        regenerates at launch, so what you see is what the trainer reads.
        """
        self._generate_config()
        if not self._config_path:
            return  # _generate_config already surfaced the validation/config error
        from ui.forge_modal import ForgeModal
        parts = []
        for path in (self._config_path, self._dataset_config_path):
            if not path:
                continue
            try:
                body = Path(path).read_text(encoding="utf-8")
            except OSError as e:
                body = f"(could not read: {e})"
            parts.append(f"# ══ {path}\n\n{body}")
        viewer = QTextEdit()
        viewer.setReadOnly(True)
        viewer.setPlainText("\n\n".join(parts))
        viewer.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 11px; color: #c9c9ce; "
            "background-color: #0c0b0a; border: 1px solid #2a2a1e; border-radius: 5px;")
        viewer.setMinimumHeight(420)
        modal = ForgeModal(
            self.window(), title="Config Preview", eyebrow="Step 02 · Inspect",
            subtitle="The exact files the trainer reads — regenerated from the current settings.",
            max_width=760)
        modal.body.addWidget(viewer)
        modal.add_footer_button("Close", primary=True).clicked.connect(modal.close_modal)
        modal.open()

    def _start_training(self, confirm: bool = True):
        reason = self._gpu_busy_check()
        if reason:
            QMessageBox.warning(
                self, "Cannot Start Training",
                f"Cannot start — {reason}. Wait for it to finish, or stop it first.")
            return

        if self.engine() == models.ONETRAINER:
            self._start_onetrainer(confirm)
            return
        self._ot_output = ""
        self._run_engine = models.KOHYA

        valid, msg = self._validate_for_training()
        if not valid:
            QMessageBox.warning(self, "Cannot Start Training", msg)
            return

        if not self._check_empty_captions(interactive=confirm):
            return

        if not self._check_undersized_images(interactive=confirm):
            return

        if confirm and not self._confirm_preflight():
            return

        # Boosted characters train from copies rebuilt from the set as it is now.
        from core import added_sets
        try:
            added_sets.prepare_boosts(self._dataset_path, self._boosted)
        except OSError as e:
            QMessageBox.warning(self, "Cannot Start Training",
                                f"Could not prepare the boosted characters: {e}")
            return

        # Always (re)generate the config at launch so the current UI state is
        # honored — in particular the resume checkbox. Reusing a stale config from
        # a previous Start would silently ignore a resume request and restart from
        # zero (the exact bug this fixes).
        self._config_path = None
        self._generate_config()
        if not self._config_path or not Path(self._config_path).exists():
            return

        self._log_edit.clear()
        for w in self._moss_warnings:
            self._on_log_line(f"[LoRA Forge] {w}")
        if not self._sample_enable_check.isChecked():
            self._on_log_line(
                "[LoRA Forge] Previews are OFF for this run — no sample images.")
        params = self._training_params
        total = params.get("total_steps", 3000)
        self._rp(kind="progress", step=0, total=total)
        self._trainer.set_total_steps(total)

        # Pre-launch VRAM guard (best-effort; never blocks if the probe is unavailable).
        # Skipped when Low-VRAM mode is active — fitting on less VRAM is the whole point.
        from core import gpu_check, lowvram
        free = gpu_check.free_vram_mb()
        lv_active = not models.get(self._model).auto_memory and lowvram.get_current() is not None
        if not lv_active and self._app_settings is not None and free is not None:
            need = self._app_settings.get("min_free_vram_mb")
            if need and free < need:
                apps = gpu_check.resident_gpu_apps()
                detail = (" Detected: " + ", ".join(apps) + ".") if apps else ""
                warn_text = (
                    f"Only {free / 1024:.1f} GB VRAM free (need ~{need / 1024:.1f} GB)."
                    f"{detail}\n\nTraining may run out of memory. Continue anyway?")
                if confirm:
                    reply = QMessageBox.warning(
                        self, "Low GPU Memory", warn_text,
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                    )
                    if reply != QMessageBox.Yes:
                        return
                else:
                    # Unattended (Walk Away / pipeline) run: auto-continue so the
                    # warning can't strand training while nobody is at the keyboard.
                    if not countdown_continue_warning(
                        self, "Low GPU Memory",
                        warn_text + "\n\nUnattended run — continuing automatically "
                        "in 10 seconds.",
                    ):
                        return

        # Record the active run so a crash can be recovered on next launch
        from core import run_manifest, sets
        rd, _ = self.build_run_definition()
        if rd is not None:
            sets.mark_run_active(rd)
            run_manifest.write_start(self._run_dir(), rd)

        self._trainer.set_safety(self._run_dir(), self._lora_name_edit.text().strip(),
                                 self._keep_epochs_spin.value(),
                                 resume=bool(self._resume_check.isChecked()
                                             and self._resume_state_path))
        self._trainer.set_step_offset(self._resume_step_offset())
        self._trainer.start(self._config_path, self._setup_path, model=self._model)

    def _check_empty_captions(self, interactive: bool = True) -> bool:
        """Guard against empty/missing .txt captions (training fails on them).

        Interactive: offer a one-click trigger-word fill (trigger-only training),
        continue-anyway, or cancel. Non-interactive (unattended pipeline): auto-fill
        with the trigger when one is set, otherwise proceed as before. Returns True
        to proceed with the run.
        """
        from core import dataset_manager
        empty = dataset_manager.find_empty_captions(self._dataset_path)
        if not empty:
            return True
        trigger = (self._trigger_word or "").strip()
        if not interactive:
            if trigger:
                n = dataset_manager.fill_empty_captions(self._dataset_path, trigger)
                self.status_message.emit(
                    f"Filled {n} empty caption(s) with the trigger word “{trigger}”.")
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Empty Captions")
        box.setText(
            f"{len(empty)} of {self._image_count} images have empty or missing captions.")
        info = "Training fails on captionless images."
        if trigger:
            info += (f"\n\nFill the empty ones with the trigger word “{trigger}” "
                     "(trigger-only training), continue as-is, or cancel and caption first.")
        else:
            info += ("\n\nNo trigger word is set, so one-click fill isn't available — "
                     "run captioning (or set a trigger word), or continue at your own risk.")
        box.setInformativeText(info)
        fill_btn = None
        if trigger:
            fill_btn = box.addButton("Fill with trigger word", QMessageBox.AcceptRole)
        box.addButton("Continue anyway", QMessageBox.DestructiveRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(fill_btn or cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel_btn:
            return False
        if fill_btn is not None and clicked is fill_btn:
            n = dataset_manager.fill_empty_captions(self._dataset_path, trigger)
            self.status_message.emit(
                f"Filled {n} empty caption(s) with the trigger word “{trigger}”.")
        return True

    def _check_undersized_images(self, interactive: bool = True) -> bool:
        """Guard against images with a side under 64 px, which make aspect-ratio
        bucketing divide by zero and kill the run at exit code 1 during dataset prep.

        Only relevant when bucketing is on (bucketing-off center-crops and never hits
        the zero-division path). Interactive: name the offenders and offer a one-click
        "turn bucketing off and continue", or cancel to fix the dataset. Unattended:
        auto-disable bucketing so a walk-away run still produces a LoRA. Returns True
        to proceed with the run.
        """
        if not self._bucket_check.isChecked():
            return True
        from core import dataset_manager
        small = dataset_manager.find_undersized_images(self._dataset_path)
        if not small:
            return True
        listing = "\n".join(f"  • {Path(p).name} — {w}×{h}" for p, w, h in small[:8])
        if len(small) > 8:
            listing += f"\n  • …and {len(small) - 8} more"
        if not interactive:
            self._bucket_check.setChecked(False)
            self.status_message.emit(
                f"Bucketing auto-disabled: {len(small)} image(s) under 64 px would crash it "
                "— those will be center-cropped instead.")
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Images Too Small for Bucketing")
        box.setText(
            f"{len(small)} image(s) have a side under 64 px, which makes aspect-ratio "
            "bucketing fail with a “division by zero” error.")
        box.setInformativeText(
            "Bucketing can't build a bucket smaller than 64 px, so the run would stop "
            "immediately (exit code 1).\n\n" + listing +
            "\n\nTurn bucketing off (those images get center-cropped instead) and "
            "continue, or cancel and remove/enlarge the small images first.")
        box.addButton("Turn off bucketing & continue", QMessageBox.AcceptRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.exec()
        if box.clickedButton() is cancel_btn:
            return False
        self._bucket_check.setChecked(False)
        self.status_message.emit(
            "Bucketing turned off — small images will be center-cropped.")
        return True

    def _confirm_preflight(self) -> bool:
        """Show a pre-flight summary before a (potentially long) run. Returns True to proceed.

        The exact TOMLs the trainer will read ride along under "Show Details…" so the
        recipe can be checked at the last moment (user feedback: the config preview is
        most useful right before launch). Same generation path as Start — no parallel
        rendering.
        """
        from pathlib import Path
        name = self._lora_name_edit.text().strip()
        run_dir = self._run_dir()
        total = self._training_params.get("total_steps", 0)
        resuming = self._resume_check.isChecked() and self._resume_state_path
        if resuming:
            mode = f"↻ RESUME from {Path(self._resume_state_path).name}"
        else:
            mode = "✦ Fresh run"
        previews = f"{Path(run_dir) / 'sample'}"
        if self._app_settings is not None:
            if self._app_settings.get("sample_enable"):
                every = self._sample_every()
                previews += "  (every epoch)" if every == 1 else f"  (every {every} epochs)"
            else:
                previews = "⚠ OFF — this run will make no sample images"
        info = (
            f"• {self._image_count} images · {total} steps\n"
            f"• {mode}\n"
            f"• LoRA → {Path(run_dir) / (name + '.safetensors')}\n"
            f"• Previews → {previews}\n"
            f"• Exact config files → “Show Details…” below"
        )
        box = QMessageBox(self)
        # the brand badge instead of the stock "?" — launch is the ceremony moment
        from PySide6.QtGui import QPixmap
        from utils.styles import asset_url
        _badge = QPixmap(asset_url("emblem.png"))
        if not _badge.isNull():
            box.setIconPixmap(_badge.scaledToHeight(64, Qt.SmoothTransformation))
        else:
            box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Start Training")
        box.setText(f"Start run “{name}”?")
        box.setInformativeText(info)
        box.setDetailedText(self._config_preview_text())
        start_btn = box.addButton("▶  Start", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(start_btn)
        box.exec()
        return box.clickedButton() is start_btn

    def _config_preview_text(self) -> str:
        """Generate the real config TOMLs and return their text (for Show Details…).

        Empty string on any failure — the confirm dialog then simply has no details
        pane; Start regenerates and surfaces errors on its own path.
        """
        try:
            self._generate_config()
        except Exception:
            return ""
        parts = []
        for path in (self._config_path, self._dataset_config_path):
            if not path:
                continue
            try:
                parts.append(f"══ {path}\n\n{Path(path).read_text(encoding='utf-8')}")
            except OSError:
                continue
        return "\n\n".join(parts)

    def _stop_training(self):
        reply = QMessageBox.question(
            self,
            "Stop Training",
            "Are you sure you want to stop the training process?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            if self._session is not None:
                # The session reports its own end (canceled) once the process tree
                # is gone; finishing here as well would end the run twice.
                self._session.cancel()
                return
            self._trainer.stop()
            self._on_log_line("[LoRA Forge] Training stopped by user.")
            self._on_training_finished(False)

    def _toggle_pause(self):
        """Pause the live run in place (VRAM stays held), or resume it."""
        if not self.is_training():
            return
        want = not self._paused
        if self._session is not None:
            ok = self._session.set_paused(want)
        else:
            ok = self._trainer.pause() if want else self._trainer.resume()
        if not ok:
            if want:
                self.status_message.emit("Couldn't pause — the run isn't in its training stage.")
            return
        self._set_paused(want)
        self._on_log_line("[LoRA Forge] Training paused." if want
                          else "[LoRA Forge] Training resumed.")
        self.status_message.emit("Training paused — GPU memory stays reserved."
                                 if want else "Training resumed.")

    def _set_paused(self, paused: bool):
        self._paused = bool(paused)
        self.training_paused.emit(self._paused)

    # ------------------------------------------------------------------
    # Live sample preview
    # ------------------------------------------------------------------

    def follow_batch_samples(self, provider):
        """A queued run started training: show its previews here. `provider` returns
        its preview folder (OneTrainer only knows it once the session has started)."""
        self._batch_samples = provider
        self._last_preview = None
        self._preview_timer.start()
        self._poll_sample_dir()

    def unfollow_batch_samples(self):
        """The queued run stopped training: keep its final previews on screen."""
        if self._batch_samples is None:
            return
        self._poll_sample_dir()
        self._batch_samples = None
        self._preview_timer.stop()

    def _poll_sample_dir(self):
        from pathlib import Path
        from core.dataset_manager import latest_files
        if self._batch_samples is not None:
            folder = self._batch_samples() or ""
        elif self._output_dir:
            folder = self._samples_dir()
        else:
            return
        if self._batch_samples is not None or self._run_engine == models.ONETRAINER:
            # OneTrainer writes each prompt's previews into its own subfolder.
            from core.dataset_manager import SUPPORTED_EXTENSIONS
            root = Path(folder) if folder else None
            found = ([f for f in root.rglob("*") if f.is_file()
                      and f.suffix.lower() in SUPPORTED_EXTENSIONS]
                     if root is not None and root.is_dir() else [])
            found.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            files = [str(f) for f in found]
        else:
            files = latest_files(folder, None)
        if files == self._last_preview:
            return
        self._last_preview = files
        self._render_preview(files)

    def _render_preview(self, files):
        from PySide6.QtGui import QPixmap
        self._preview_files = files
        # Clear current preview widgets (keep the hint widget alive for reuse).
        while self._preview_grid.count():
            item = self._preview_grid.takeAt(0)
            w = item.widget()
            if w is not None and w is not self._preview_hint:
                w.deleteLater()
        if not files:
            self._preview_grid.addWidget(self._preview_hint, 0, 0, 1, PREVIEW_COLS)
            self._preview_hint.show()
            return
        self._preview_hint.hide()
        # Size the columns to the viewport so a row fits exactly — never overflowing off
        # the right. Portrait tiles: the image keeps its native (square) aspect, with a
        # "Show prompt" label below it, so each tile reads taller than it is wide.
        gap, cols = 8, PREVIEW_COLS
        vw = self._preview_scroll.viewport().width()
        col_w = max(80, (vw - (cols - 1) * gap - 4) // cols)

        def _make_tile(path):
            pm = QPixmap(path)
            if pm.isNull():
                return None
            scaled = pm.scaled(col_w, col_w, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            thumb = _ClickableThumb(path)
            thumb.setPixmap(scaled)
            thumb.setFixedSize(scaled.size())
            thumb.setToolTip(path)
            thumb.clicked.connect(self._show_image)
            prompt_btn = QPushButton("Show prompt")
            prompt_btn.setObjectName("preview_prompt_link")
            prompt_btn.setCursor(Qt.PointingHandCursor)
            prompt_btn.setFlat(True)
            prompt_btn.setStyleSheet(
                "QPushButton#preview_prompt_link { color: #8a8a93; font-size: 10px; "
                "text-decoration: underline; border: none; background: transparent; padding-top: 2px; }"
                "QPushButton#preview_prompt_link:hover { color: #d4af37; }")
            prompt_btn.clicked.connect(lambda _checked=False, p=path: self._show_prompt_for(p))
            tile = QWidget()
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(0, 0, 0, 0)
            tile_layout.setSpacing(2)
            tile_layout.addWidget(thumb, alignment=Qt.AlignHCenter)
            tile_layout.addWidget(prompt_btn)
            return tile

        # One labeled, divided row per epoch/step round, newest on top — scan down a
        # column to watch one prompt evolve and pick the earliest epoch that already
        # looks right. The pre-training render (no steps taken yet) is round "epoch 0".
        from core.samples import group_by_round
        row = 0
        for label, group in group_by_round(files):
            if row > 0:
                divider = QFrame()
                divider.setFrameShape(QFrame.HLine)
                divider.setStyleSheet("background-color: #2a2a1e; max-height: 1px; border: none;")
                self._preview_grid.addWidget(divider, row, 0, 1, cols)
                row += 1
            band = QLabel(label.upper())
            band.setStyleSheet("color: #f4d160; font-size: 11px; font-weight: 700; "
                               "letter-spacing: 1px; padding-top: 4px;")
            self._preview_grid.addWidget(band, row, 0, 1, cols)
            row += 1
            shown = 0
            for path in group:
                tile = _make_tile(path)
                if tile is not None:
                    self._preview_grid.addWidget(tile, row + shown // cols, shown % cols)
                    shown += 1
            row += max(1, (shown + cols - 1) // cols)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_preview_files", None):
            self._render_preview(self._preview_files)

    def _show_image(self, path: str):
        from PySide6.QtWidgets import QDialog, QScrollArea
        from PySide6.QtGui import QPixmap
        dlg = QDialog(self)
        dlg.setWindowTitle(path)
        dlg.setMinimumSize(560, 560)
        lay = QVBoxLayout(dlg)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        lbl = QLabel()
        lbl.setPixmap(QPixmap(path))
        lbl.setAlignment(Qt.AlignCenter)
        sa.setWidget(lbl)
        lay.addWidget(sa)
        dlg.exec()

    def _show_prompt_for(self, path: str):
        """Look up and display the exact prompt that rendered the sample at `path`,
        read from this run's {lora_name}_sample.txt (the file sd-scripts was pointed at)."""
        from core.samples import prompt_for_file
        lora_name = self._lora_name_edit.text().strip()
        prompts_file = str(Path(self._run_dir()) / "configs" / f"{lora_name}_sample.txt")
        # A queued run's sample sits in its own {run_dir}/sample, named for its LoRA.
        run_dir = Path(path).parent.parent
        own = run_dir / "configs" / f"{run_dir.name}_sample.txt"
        if Path(path).parent.name == "sample" and own.is_file():
            prompts_file = str(own)
        prompt = prompt_for_file(path, prompts_file)
        if prompt is None:
            prompt = "Prompt not found (the run's sample-prompts file may have moved or changed)."
        QMessageBox.information(self, "Sample prompt", prompt)

    # ------------------------------------------------------------------
    # Forge pipe
    # ------------------------------------------------------------------

    def _open_lowvram(self):
        from ui.lowvram_dialog import LowVramDialog
        LowVramDialog(self).exec()
        self._refresh_lowvram_indicator()

    def _refresh_lowvram_indicator(self):
        from core import lowvram
        cur = lowvram.get_current()
        if cur and models.get(self._model).auto_memory:
            # MOSS picks its own memory settings; Low-VRAM mode doesn't apply to it.
            self._lowvram_indicator.setVisible(False)
        elif cur:
            fp8 = " + fp8" if cur.get("fp8_base") else ""
            self._lowvram_indicator.setText(
                f"⚠ Low-VRAM active — micro-batch {cur.get('micro_batch')} × "
                f"accum {cur.get('grad_accum')}, swap {cur.get('blocks_to_swap')} blocks{fp8}. "
                f"Slower, same quality. Resets when you close the app.")
            self._lowvram_indicator.setVisible(True)
        else:
            self._lowvram_indicator.setVisible(False)

    def _run_dir(self) -> str:
        """Per-run output folder ({output_dir}/{lora_name}); isolates each run's
        LoRA, sample previews, logs and state. Falls back to the base when unset."""
        from core.paths import run_output_dir
        return run_output_dir(self._output_dir, self._lora_name_edit.text().strip())

    def _lora_output_path(self):
        from pathlib import Path
        if self._ot_output:
            return Path(self._ot_output)   # the file the OneTrainer session shipped
        name = self._lora_name_edit.text().strip()
        if not name or not self._output_dir:
            return None
        return Path(self._run_dir()) / f"{name}.safetensors"

    def _deliver_to_forge(self, silent: bool = False):
        if not self._app_settings:
            return False
        a = self._app_settings
        lora_dir = a.get("forge_lora_dir")
        src = self._lora_output_path()
        if not lora_dir:
            if not silent:
                QMessageBox.warning(self, "No Forge folder", "Set the Forge LoRA folder in the Setup tab.")
            return False
        if not src or not src.is_file():
            if not silent:
                QMessageBox.warning(self, "No LoRA", f"{src} not found — train it first.")
            return False
        from core import forge_api
        from core.paths import delivery_filename
        try:
            out = forge_api.deliver_lora(
                str(src), lora_dir, a.get("forge_api_url"),
                dest_name=delivery_filename(self.get_lora_name(), self._trigger_word))
            self._on_log_line(f"[Forge] Delivered LoRA → {out}")
            if not silent:
                QMessageBox.information(self, "Delivered to Forge", f"Copied to:\n{out}")
            return True
        except Exception as e:
            self._on_log_line(f"[Forge] Deliver failed: {e}")
            if not silent:
                QMessageBox.warning(self, "Deliver Failed", str(e))
            return False

    def _deliver_to_comfyui(self, silent: bool = False):
        """Copy the trained LoRA into the user's ComfyUI loras folder.

        Plain copy only — ComfyUI workflows vary too much for a test-render API
        (user feedback: the copy alone is the useful part).
        """
        if not self._app_settings:
            return False
        lora_dir = self._app_settings.get("comfyui_lora_dir")
        src = self._lora_output_path()
        if not lora_dir:
            if not silent:
                QMessageBox.warning(self, "No ComfyUI folder",
                                    "Set the ComfyUI LoRA folder in the Setup tab first.")
            return False
        if not src or not src.is_file():
            if not silent:
                QMessageBox.warning(self, "No LoRA", f"{src} not found — train it first.")
            return False
        from core import forge_api
        from core.paths import delivery_filename
        try:
            out = forge_api.deliver_lora(
                str(src), lora_dir,  # no API refresh for Comfy
                dest_name=delivery_filename(self.get_lora_name(), self._trigger_word))
            self._on_log_line(f"[ComfyUI] Delivered LoRA → {out}")
            if not silent:
                QMessageBox.information(self, "Delivered to ComfyUI", f"Copied to:\n{out}")
            return True
        except Exception as e:
            self._on_log_line(f"[ComfyUI] Deliver failed: {e}")
            if not silent:
                QMessageBox.warning(self, "Deliver Failed", str(e))
            return False

    def _test_in_forge(self, save_dir=None):
        if not self._app_settings:
            return
        from PySide6.QtCore import QThread
        from core.forge_worker import ForgeRenderWorker
        from core.paths import delivery_filename
        a = self._app_settings
        # The test prompt's <lora:...> tag must match the DELIVERED filename, which
        # carries the trigger suffix.
        name = delivery_filename(self._lora_name_edit.text().strip(),
                                 self._trigger_word)[:-len(".safetensors")]
        prompts = [p.strip() for p in a.get("sample_prompts").splitlines() if p.strip()]
        if not prompts:
            prompts = ["upper body portrait, looking at viewer"]
        self._forge_images = []
        self._forge_save_dir = save_dir
        self._forge_thread = QThread(self)
        self._forge_worker = ForgeRenderWorker(a.get("forge_api_url"), name, self._trigger_word, prompts)
        self._forge_worker.moveToThread(self._forge_thread)
        self._forge_thread.started.connect(self._forge_worker.run)
        self._forge_worker.log_line.connect(self._on_log_line)
        self._forge_worker.image_ready.connect(self._on_forge_image)
        self._forge_worker.finished.connect(self._on_forge_test_done)
        self._forge_thread.start()
        self.status_message.emit("Forge test-render started…")

    def _on_forge_image(self, png_bytes: bytes, idx: int):
        self._forge_images.append(png_bytes)
        if self._forge_save_dir:
            from pathlib import Path
            d = Path(self._forge_save_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"test_{len(self._forge_images):02d}.png").write_bytes(png_bytes)

    def _on_forge_test_done(self, ok: bool):
        self._forge_thread.quit()
        self._forge_thread.wait()
        if self._forge_save_dir:
            self._on_log_line(f"[Forge] Saved {len(self._forge_images)} test image(s) to {self._forge_save_dir}")
            return
        if self._forge_images:
            self._show_forge_results(self._forge_images)
        elif not ok:
            QMessageBox.warning(self, "Test Failed",
                                "No images returned. Is Forge running with --api and the LoRA delivered?")

    def _show_forge_results(self, images):
        from PySide6.QtWidgets import QDialog, QScrollArea, QWidget
        from PySide6.QtGui import QPixmap, QImage
        dlg = QDialog(self)
        dlg.setWindowTitle("Forge Test Render")
        dlg.setMinimumSize(540, 640)
        lay = QVBoxLayout(dlg)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        lay.addWidget(sa)
        cont = QWidget()
        cl = QVBoxLayout(cont)
        sa.setWidget(cont)
        for b in images:
            img = QImage.fromData(b)
            pm = QPixmap.fromImage(img).scaledToWidth(480, Qt.SmoothTransformation)
            lbl = QLabel()
            lbl.setPixmap(pm)
            cl.addWidget(lbl)
        dlg.exec()

    @Slot()
    def _on_training_started(self):
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._set_paused(False)
        self.training_active.emit(True)
        self._rp(kind="phase", label="Preparing…")
        self._stepping = False
        self._manifest_step = 0
        self._denoiser = LogDenoiser()
        from core.af_log import RunLog
        from core.version import __version__
        self._run_log = RunLog()
        self._run_log.open(f"LoRA Forge v{__version__} — training run started")
        self.status_message.emit("Training started…")
        self.refresh_past_runs()
        self._last_preview = []
        self._preview_timer.start()

    @Slot(bool)
    def _on_training_finished(self, success: bool):
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._set_paused(False)
        self.training_active.emit(False)
        self._preview_timer.stop()
        self._poll_sample_dir()  # catch the final sample set
        self.reset_previews_to_on()
        from core import run_manifest
        kohya = (self._run_engine or self.engine()) == models.KOHYA
        # A user Stop must read as "interrupted" (resumable), never "failed" --
        # find_resumable() only ever looks for running/interrupted status. A OneTrainer
        # run has no Kohya state, so find_resumable() never offers one; its manifest
        # is what Past runs reads to train it further.
        run_manifest.mark(
            self._run_dir(), run_manifest.DONE if success else run_manifest.INTERRUPTED)
        if success:
            from core import sets
            if kohya:
                sets.clear_active_run()
            note = getattr(self._trainer, "last_safety_note", "") if kohya else ""
            if note:
                # Run safety shipped an earlier snapshot: say so, not "success".
                self._rp(kind="done", label="Done — earlier snapshot shipped")
                self.status_message.emit(note)
            else:
                self._rp(kind="done", label="Complete!")
                self.status_message.emit("Training finished successfully.")
            # Every model's LoRA goes to the LoRA folder set in Setup (on by default).
            if self._app_settings and self._app_settings.get("forge_auto_deliver"):
                self._deliver_to_forge(silent=True)
        else:
            self._rp(kind="error", label="Stopped")
            # A run that stops this early usually never reached a training step, and
            # the reason is a traceback well above the visible end of the log pane.
            # Name the file so it can just be attached to a bug report.
            run_log = getattr(self, "_run_log", None)
            if run_log is not None:
                self._log_edit.append(
                    f"\n[LoRA Forge] Full log of this run saved to {run_log.path}"
                    "\n[LoRA Forge] Attach that file when reporting a problem — it "
                    "holds the launch command and the error above."
                )
            # A state was just written before the process exited. Surface it and
            # arm resume so the next Start continues from the last checkpoint
            # instead of restarting from zero (uncheck the box to start fresh).
            if kohya:
                self._refresh_resume_option()
            if kohya and self._resume_state_path:
                self._resume_check.setChecked(True)
                from pathlib import Path as _P
                self.status_message.emit(
                    f"Stopped. Start will RESUME from {_P(self._resume_state_path).name} "
                    f"— uncheck 'Resume from last saved state' to start fresh."
                )
            else:
                self.status_message.emit("Training stopped or failed.")
        run_log = getattr(self, "_run_log", None)
        if run_log is not None:
            run_log.close("Run ended: " + ("success" if success else "stopped or failed"))
        self.refresh_past_runs()

    @Slot(str)
    def _on_log_line(self, line: str):
        # To disk before the denoiser, and unfiltered: the pane is for watching a
        # run, the file is for diagnosing one.
        run_log = getattr(self, "_run_log", None)
        if run_log is not None:
            run_log.write(line)
        shown = self._denoiser.filter(line)
        if shown is not None:
            metrics = parse_tqdm(line)
            if metrics.get("total"):
                pct = int(100 * metrics.get("step", 0) / metrics["total"])
                shown = f"{shown}  ({pct}% done)"
            self._log_edit.append(shown)
            sb = self._log_edit.verticalScrollBar()
            sb.setValue(sb.maximum())
        self._update_dials(line)
        if not self._stepping:
            phase = phase_for_line(line)
            if phase:
                self._rp(kind="phase", label=phase)

    def _update_dials(self, line: str):
        """Drive the Epoch/Loss/Speed/ETA dials from a training log line."""
        m = self._EPOCH_INC.search(line) if hasattr(self, "_EPOCH_INC") else None
        if m is None:
            m = _re.search(r"current_epoch:\s*(\d+)", line)
        if m:
            total_epochs = int(self._training_params.get("epochs", 0)) if \
                getattr(self, "_training_params", None) else 0
            # sd-scripts logs current_epoch 0-based at the START of each epoch. The dial shows
            # the COMPLETED epoch (whose samples we're viewing): 0 while epoch 1 trains, and it
            # advances to N only once epoch N has finished. Never used to auto-stop.
            self._dials.set_epoch(int(m.group(1)), total_epochs)
        # Only the main training bar (desc="steps") feeds the dials — the "Sampling"
        # bar during preview renders and the caching/loading bars are also tqdm and
        # would otherwise swing Speed/ETA to nonsense between steps.
        if not line.lstrip().lower().startswith("steps"):
            return
        metrics = parse_tqdm(line)
        if "loss" in metrics:
            self._dials.set_loss(metrics["loss"])
        if "it_s" in metrics:
            self._dials.set_speed(metrics["it_s"])
        if "eta" in metrics:
            self._dials.set_eta(metrics["eta"], metrics.get("elapsed", 0))

    @Slot(int)
    def _on_progress_updated(self, step: int):
        total = self._trainer.total_steps
        self._tickbar.set_total(total)  # sd-scripts' own reported total is authoritative
        self._tickbar.set_progress(step)
        if step >= 1 and not self._stepping:
            self._stepping = True
            self._rp(kind="phase", label="Training")
        self._rp(kind="progress", step=step, total=total)
        # Throttled run_manifest write: this signal fires every step, and a multi-
        # thousand-step run would otherwise hammer the disk. Write at most once every
        # 50 steps, plus always on the terminal step so the manifest isn't stale.
        at_terminal = bool(total) and step >= total
        if step - self._manifest_step >= 50 or at_terminal:
            from core import run_manifest
            run_manifest.update(self._run_dir(), global_step=step)
            self._manifest_step = step
        # step < 1 (the initial 0/total parse): leave the current phase label in place

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_for_config(self) -> tuple:
        """Validate enough to generate config files."""
        if not self._setup_path:
            return False, "sd-scripts path is not set. Go to Setup tab."
        if not Path(self._setup_path).is_dir():
            return False, "sd-scripts path does not exist."
        from core import model_check
        self._memory_flags, self._moss_warnings = None, []
        auto_memory = models.get(self._model).auto_memory
        if auto_memory:
            from core import moss_memory, moss_run
            problem = moss_run.files_problem(self._dit_path, self._qwen3_path, self._vae_path)
            if problem:
                return False, problem
            try:
                self._memory_flags, self._moss_warnings = moss_run.launch_plan()
            except moss_memory.MossVramError as e:
                return False, str(e)
        for label, p, role in (() if auto_memory else (
            ("Anima DiT checkpoint", self._dit_path, model_check.ROLE_DIT),
            ("Qwen3 text encoder", self._qwen3_path, model_check.ROLE_TEXT_ENCODER),
            ("Qwen-Image VAE", self._vae_path, model_check.ROLE_VAE),
        )):
            if not p or not Path(p).exists():
                return False, f"{label} is not set or does not exist. Go to Setup tab."
            # Existence alone used to be the whole check, so a wrong file reached the
            # trainer and died there with "Missing keys in checkpoint" — exit code 1
            # a second or two in, which the UI could only show as Preparing → Stopped.
            # model_check reads the safetensors header and says so in English instead.
            # It only ever reports a *positive* mismatch, so an odd-but-valid setup
            # can still start.
            problem = model_check.check_model_file(p, role)
            if problem:
                return False, problem
        if not self._output_dir:
            return False, "Output directory is not set. Go to Setup tab."
        if not self._dataset_path or not Path(self._dataset_path).is_dir():
            return False, "Dataset folder is not set or does not exist."
        if self._image_count == 0:
            return False, "Dataset folder contains no supported images."
        lora_name = self._lora_name_edit.text().strip()
        if not lora_name:
            return False, "LoRA name cannot be empty."
        if not self._training_params:
            return False, "Step calculation has not run. Ensure dataset is loaded."
        nw = self._network_weights_edit.text().strip()
        if nw and not Path(nw).is_file():
            return False, "The 'Start from existing LoRA' file does not exist."
        if self._resume_check.isChecked() and not (
            self._resume_state_path and Path(self._resume_state_path).is_dir()
        ):
            return False, "Resume is checked but no saved state was found."
        return True, ""

    def _default_onetrainer_session(self, parent):
        from core.engines.onetrainer.session import TrainingSession
        return TrainingSession(parent)

    def _start_onetrainer(self, confirm: bool):
        valid, msg = self._validate_for_onetrainer()
        if not valid:
            QMessageBox.warning(self, "Cannot Start Training", msg)
            return
        from core.naming import trigger_from_lora_name
        notes = []
        if not self._trigger_word:
            # Unattended runs must not stop to ask; a LoRA with no trigger has no way
            # to be called, so it is called by the name the user already typed.
            # (Forge It names it before captioning, so the captions carry it too.)
            self._trigger_word = trigger_from_lora_name(self._lora_name_edit.text())
            notes.append(f"[LoRA Forge] No trigger word set — using {self._trigger_word!r}.")
        if not self._check_empty_captions(interactive=confirm):
            return
        rd, msg = self.build_run_definition()
        if rd is None:
            QMessageBox.warning(self, "Cannot Start Training", msg)
            return
        from core.engines.onetrainer import engine
        from core.engines.onetrainer.adapter import to_onetrainer_params
        self._run_engine, self._ot_output, self._ot_samples_dir = models.ONETRAINER, "", ""
        self._log_edit.clear()
        try:
            factory = self._onetrainer_factory or self._default_onetrainer_session
            session = factory(self)
            params = to_onetrainer_params(rd)
            params.continue_epoch = int(self._continue_epoch or 0)
        except Exception as e:
            QMessageBox.warning(self, "Cannot Start Training", str(e))
            return
        session.state_changed.connect(self._on_ot_state)
        session.progress.connect(self._on_ot_progress)
        session.done.connect(self._on_ot_done)
        session.failed.connect(self._on_ot_failed)
        session.canceled.connect(self._on_ot_canceled)
        self._session = session
        from core import run_manifest
        run_manifest.write_start(self._run_dir(), rd)
        self._on_training_started()
        for line in notes:
            self._on_log_line(line)
        try:
            for advice in engine.advisories(rd.dataset_folder, rd.trigger_word):
                self._on_log_line(f"[LoRA Forge] {advice}")
        except Exception as e:  # advice is optional; a failure here never blocks a run
            self._on_log_line(f"[LoRA Forge] Pre-run checks could not run: {e}")
        try:
            started = session.start(params)    # a refusal arrives via failed()
        except Exception as e:
            self._on_log_line(f"[LoRA Forge] The run could not start: {e}")
            self._end_ot(False)
            return
        if started and self._session is session:
            self._ot_samples_dir = session.samples_dir()

    _OT_PHASES = {"preflight": "Checking…", "generating": "Preparing…",
                  "training": "Loading model…", "rendering": "Rendering final previews…"}

    def _on_ot_state(self, state: str):
        label = self._OT_PHASES.get(state)
        if label and not self._stepping:
            self._rp(kind="phase", label=label)

    def _on_ot_progress(self, d: dict):
        step, total = int(d.get("global_step") or 0), int(d.get("global_total") or 0)
        self._tickbar.set_total(total)
        self._tickbar.set_progress(step)
        if d.get("epoch_total"):
            self._dials.set_epoch(int(d.get("epoch") or 0), int(d["epoch_total"]))
        if d.get("loss") is not None:
            self._dials.set_loss(d["loss"])
        if step >= 1 and not self._stepping:
            self._stepping = True
            self._rp(kind="phase", label="Training")
        self._rp(kind="progress", step=step, total=total)

    def _end_ot(self, success: bool):
        session = self._session
        if session is None:
            return                      # already ended (e.g. Stop then canceled)
        try:
            self._ot_samples_dir = session.samples_dir() or self._ot_samples_dir
        except Exception:
            pass
        self._session = None
        self._on_training_finished(success)
        if hasattr(session, "deleteLater"):
            session.deleteLater()

    def _on_ot_done(self, path: str):
        if self._session is None:
            return
        self._ot_output = path
        for note in self._session.notes():
            self._on_log_line(f"[LoRA Forge] {note}")
        self._on_log_line(f"[LoRA Forge] Finished: {path}")
        self._end_ot(True)

    def _on_ot_failed(self, message: str):
        if self._session is None:
            return
        self._on_log_line(f"[LoRA Forge] {message}")
        self._end_ot(False)

    def _on_ot_canceled(self):
        if self._session is None:
            return
        self._on_log_line("[LoRA Forge] Training stopped by user.")
        self._end_ot(False)

    def _samples_dir(self) -> str:
        if self._session is not None:
            return self._session.samples_dir()
        if self._run_engine == models.ONETRAINER:
            return self._ot_samples_dir
        return str(Path(self._run_dir()) / "sample")

    def stop_for_exit(self):
        """The app is closing mid-run: stop the whole trainer process tree so it does
        not keep holding the GPU after the window is gone."""
        if self._session is not None:
            self._session.cancel()
        elif self._trainer.is_running():
            self._trainer.stop()

    def _validate_common(self) -> tuple:
        if not self._output_dir:
            return False, "Output directory is not set. Go to Setup tab."
        if not self._dataset_path or not Path(self._dataset_path).is_dir():
            return False, "Dataset folder is not set or does not exist."
        if self._image_count == 0:
            return False, "Dataset folder contains no supported images."
        if not self._lora_name_edit.text().strip():
            return False, "LoRA name cannot be empty."
        return True, ""

    def _validate_for_onetrainer(self) -> tuple:
        from core.engines.onetrainer import engine
        ok, why = engine.validate(self._onetrainer_root)
        if not ok:
            return False, f"Krea 2 trains with OneTrainer: {why} Set its folder in the Setup tab."
        return self._validate_common()

    def _validate_for_model(self) -> tuple:
        if self.engine() == models.ONETRAINER:
            return self._validate_for_onetrainer()
        return self._validate_for_config()

    def _validate_for_training(self) -> tuple:
        valid, msg = self._validate_for_config()
        if not valid:
            return False, msg
        from core.kohya_recipes import recipe
        script = recipe(self._model).train_script
        if not (Path(self._setup_path) / script).is_file():
            if script == "anima_train_network.py":
                return False, (
                    "anima_train_network.py not found in sd-scripts path.\n"
                    "Update sd-scripts to a version with Anima support (Setup tab)."
                )
            return False, (
                f"{script} not found in sd-scripts path.\n"
                "Update sd-scripts (re-run install.bat)."
            )
        return True, ""
