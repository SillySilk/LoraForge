import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication, QMessageBox
from ui.setup_tab import SetupTab

_app = QApplication.instance() or QApplication([])


def test_fine_tuning_groups_are_stashed_for_modals():
    s = SetupTab()
    # App Defaults + Advanced Training are hidden (shown in Fine-Tuning modals, not inline).
    assert s._advanced_group.isHidden() and s._defaults_group.isHidden()
    assert hasattr(s, "_open_defaults_modal") and hasattr(s, "_open_advanced_modal")


def test_setting_modal_reparents_and_restashes():
    s = SetupTab()
    grp = s._defaults_group
    s._open_defaults_modal()
    assert grp.isHidden() is False          # shown inside the modal
    s._restash_setting(grp)                  # what modal.closed does
    assert grp.isHidden() is True and grp.parent() is s


def test_font_mode_combo_saves_and_toggles_family_combo():
    s = SetupTab()
    prev_mode = s._app.get("ui_font_mode")
    prev_family = s._app.get("ui_font_family")
    try:
        s._font_mode_combo.setCurrentIndex(2)   # Custom…
        assert s._app.get("ui_font_mode") == "custom"
        assert not s._font_family_combo.isHidden()
        # picking a font in custom mode persists the family name
        assert s._app.get("ui_font_family") != ""
        s._font_mode_combo.setCurrentIndex(1)   # System font
        assert s._app.get("ui_font_mode") == "system"
        assert s._font_family_combo.isHidden()
        s._font_mode_combo.setCurrentIndex(0)   # Forge fonts (default)
        assert s._app.get("ui_font_mode") == "forge"
    finally:
        s._app.set("ui_font_mode", prev_mode)
        s._app.set("ui_font_family", prev_family)


def test_policy_radio_reflects_and_writes_the_setting():
    from core.caption_policy import ASK, OVERWRITE
    s = SetupTab()
    prev_policy = s._app.get("caption_existing_policy")
    try:
        assert s._policy_buttons[ASK].isChecked()
        s._policy_buttons[OVERWRITE].setChecked(True)
        assert s.get_app_settings().get("caption_existing_policy") == OVERWRITE
    finally:
        s._app.set("caption_existing_policy", prev_policy)


def test_caption_rules_table_loads_without_write_back_and_saves_on_edit():
    """The rules table is populated in _bind_app_widgets BEFORE itemChanged is connected,
    so constructing SetupTab from a seeded store must not alter that store. Editing a cell
    afterwards (connection now live) must persist."""
    from core.caption_rules import dump_rules, parse_rules
    from core.settings import AppSettings
    app_probe = AppSettings()
    prev = app_probe.get("caption_rules_json")
    try:
        seeded = dump_rules([("man", "woman")])
        app_probe.set("caption_rules_json", seeded)
        s = SetupTab()
        assert s._app.get("caption_rules_json") == seeded      # load did not write back
        assert s._rules_table.rowCount() == 1
        assert s._rules_table.item(0, 0).text() == "man"
        assert s._rules_table.item(0, 1).text() == "woman"
        s._rules_table.item(0, 1).setText("woman!!")           # edit after load
        assert parse_rules(s._app.get("caption_rules_json")) == [("man", "woman!!")]
    finally:
        app_probe.set("caption_rules_json", prev)


def test_add_and_remove_rule_row():
    from core.caption_rules import parse_rules
    from core.settings import AppSettings
    app_probe = AppSettings()
    prev = app_probe.get("caption_rules_json")
    try:
        s = SetupTab()
        s._rules_table.setRowCount(0)
        s._add_rule_row()
        assert s._rules_table.rowCount() == 1
        s._rules_table.item(0, 0).setText("1boy")
        assert parse_rules(s._app.get("caption_rules_json")) == [("1boy", "")]
        s._rules_table.selectRow(0)
        s._remove_selected_rule()
        assert s._rules_table.rowCount() == 0
        assert parse_rules(s._app.get("caption_rules_json")) == []
    finally:
        app_probe.set("caption_rules_json", prev)


def test_setup_tab_survives_an_unrecognized_policy_in_the_store():
    """SetupTab is built unconditionally at app start; a corrupted preference must not
    take the whole app down with a KeyError."""
    from core.caption_policy import ASK
    app = SetupTab().get_app_settings()
    prev = app.get("caption_existing_policy")
    try:
        app.set("caption_existing_policy", "nonsense-value")
        t = SetupTab()                       # must not raise
        assert t._policy_buttons[ASK].isChecked()
    finally:
        app.set("caption_existing_policy", prev)


class _FakeProc:
    """Stands in for the QProcess the version probe reads from."""
    def __init__(self, text):
        self._text = text.encode("utf-8")

    def readAllStandardOutput(self):
        return self._text


def test_parse_torch_probe_reads_the_version_line():
    from ui.setup_tab import parse_torch_probe
    assert parse_torch_probe("torch 2.5.1+cu121 cuda 12.1") == (2, 5)
    assert parse_torch_probe("torch 2.10.0+cu128 cuda 12.8") == (2, 10)
    assert parse_torch_probe("ModuleNotFoundError: No module named 'torch'") is None
    assert parse_torch_probe("") is None


def test_detected_pytorch_survives_a_restart():
    """Home's health row read an in-memory flag that reset to False on every launch, so
    PyTorch showed as missing until the user clicked Check PyTorch Version — every time.
    A successful probe is now remembered."""
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.5.1+cu121 cuda 12.1"))
        assert s.is_pytorch_ok()
        assert SetupTab().is_pytorch_ok()        # a fresh instance == an app restart
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_a_too_old_torch_is_remembered_as_not_ok():
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.1.0+cu118 cuda 11.8"))
        assert not s.is_pytorch_ok()
        assert not SetupTab().is_pytorch_ok()
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_unparseable_output_does_not_erase_a_known_good_result():
    """A probe that fails to run (interpreter missing, import error) must not flip a
    previously-detected PyTorch to 'missing' on the Home health row."""
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.5.1+cu121 cuda 12.1"))
        s._handle_torch_check_output(_FakeProc("Traceback (most recent call last):"))
        assert s.is_pytorch_ok()
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_probe_emits_status_change_so_home_can_refresh():
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    seen = []
    s.pytorch_status_changed.connect(lambda: seen.append(True))
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.5.1+cu121 cuda 12.1"))
        assert seen
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_startup_update_toggle_roundtrips():
    s = SetupTab()
    prev = s._app.get("startup_update_check")
    try:
        s._startup_update_check.setChecked(False)
        assert s._app.get("startup_update_check") is False
        s._startup_update_check.setChecked(True)
        assert s._app.get("startup_update_check") is True
    finally:
        s._app.set("startup_update_check", prev)


def test_force_libuv_checkbox_roundtrips():
    s = SetupTab()
    prev = s._app.get("force_use_libuv_off")
    try:
        s._force_libuv_check.setChecked(True)
        assert s._app.get("force_use_libuv_off") is True
        s._force_libuv_check.setChecked(False)
        assert s._app.get("force_use_libuv_off") is False
    finally:
        s._app.set("force_use_libuv_off", prev)


def test_libuv_status_label_reflects_the_registry_probe(monkeypatch):
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: "1")
    monkeypatch.setattr("ui.setup_tab.windows_system_env_libuv", lambda: None)
    s = SetupTab()
    s._refresh_libuv_status()
    assert s._clear_libuv_btn.isEnabled()
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: None)
    s._refresh_libuv_status()
    assert not s._clear_libuv_btn.isEnabled()


def test_libuv_status_label_explains_a_system_scope_only_value(monkeypatch):
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: None)
    monkeypatch.setattr("ui.setup_tab.windows_system_env_libuv", lambda: "1")
    s = SetupTab()
    s._refresh_libuv_status()
    assert not s._clear_libuv_btn.isEnabled()
    assert "System scope" in s._libuv_status_label.text()


def test_clear_libuv_confirms_then_clears(monkeypatch):
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: "1")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    calls = []
    monkeypatch.setattr("ui.setup_tab.clear_windows_user_env_libuv", lambda: calls.append(True) or True)
    s = SetupTab()
    s._clear_libuv_from_windows()
    assert calls == [True]
    assert "Cleared USE_LIBUV" in s._torch_log.toPlainText()


def test_clear_libuv_declines_without_confirmation(monkeypatch):
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: "1")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    calls = []
    monkeypatch.setattr("ui.setup_tab.clear_windows_user_env_libuv", lambda: calls.append(True))
    s = SetupTab()
    s._clear_libuv_from_windows()
    assert calls == []


def test_clear_libuv_is_a_no_op_when_nothing_is_set(monkeypatch):
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: None)
    monkeypatch.setattr("ui.setup_tab.windows_system_env_libuv", lambda: None)
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                         staticmethod(lambda *a, **k: asked.append(True) or QMessageBox.Yes))
    calls = []
    monkeypatch.setattr("ui.setup_tab.clear_windows_user_env_libuv", lambda: calls.append(True))
    s = SetupTab()
    s._clear_libuv_from_windows()
    assert asked == []   # no dialog when there's nothing to clear
    assert calls == []   # and the real clear function is never reached either


def test_clear_libuv_logs_a_failure_message_when_the_delete_fails(monkeypatch):
    monkeypatch.setattr("ui.setup_tab.windows_user_env_libuv", lambda: "1")
    monkeypatch.setattr("ui.setup_tab.windows_system_env_libuv", lambda: None)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    monkeypatch.setattr("ui.setup_tab.clear_windows_user_env_libuv", lambda: False)
    s = SetupTab()
    s._clear_libuv_from_windows()
    assert "Could not clear" in s._torch_log.toPlainText()


def test_reset_training_environment_clears_cached_version_and_reprobes(monkeypatch):
    """_check_torch_version's real QProcess callback is asynchronous — it fires well
    after _check_torch_version() itself has returned and _reset_pending has been set.
    Mock it that way here (return True = "a probe launched") rather than calling
    _handle_torch_check_output synchronously from inside the mock, which would race
    the `self._reset_pending = self._check_torch_version()` assignment in
    _reset_training_environment and consume the flag before it's ever set."""
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.5.1+cu121 cuda 12.1"))
        assert s.is_pytorch_ok()
        monkeypatch.setattr(s, "_check_torch_version", lambda: True)  # simulates a probe launching
        s._reset_training_environment()
        assert s._reset_pending is True
        # ...simulate that probe's async callback resolving later, with unparseable output.
        s._handle_torch_check_output(_FakeProc("Traceback (most recent call last):"))
        assert s._settings.value("torch_version", "", type=str) == ""
        assert not s.is_pytorch_ok()
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_reset_training_environment_does_not_strand_a_known_good_result_if_the_reprobe_never_runs(monkeypatch):
    """A Reset whose probe subprocess never actually calls back (e.g. missing
    interpreter — _check_torch_version's own early return) must not erase the
    last known-good state. Only a probe that actually comes back and fails to
    parse should clear it."""
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.5.1+cu121 cuda 12.1"))
        assert s.is_pytorch_ok()
        monkeypatch.setattr(s, "_check_torch_version", lambda: None)  # never calls back
        s._reset_training_environment()
        assert s.is_pytorch_ok()
        assert s._settings.value("torch_version", "", type=str) != ""
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_reset_training_environment_does_not_leak_pending_state_to_a_later_unrelated_probe(monkeypatch):
    """A Reset whose own probe never launches (broken interpreter) must not leave
    _reset_pending set for some LATER, unrelated probe to consume — that would let
    an unrelated ambiguous probe destructively clear known-good state, which is
    exactly the bug Finding 1 was fixed to prevent for this call site."""
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        s._handle_torch_check_output(_FakeProc("torch 2.5.1+cu121 cuda 12.1"))
        assert s.is_pytorch_ok()
        monkeypatch.setattr(s, "_venv_python", lambda: "")  # forces the "no interpreter" early return
        s._reset_training_environment()
        assert s._reset_pending is False
        # A later, entirely unrelated probe (e.g. a manual "Check PyTorch Version"
        # click) whose output happens to be ambiguous must NOT wipe the cache.
        s._handle_torch_check_output(_FakeProc("Traceback (most recent call last):"))
        assert s.is_pytorch_ok()
        assert s._settings.value("torch_version", "", type=str) != ""
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


def test_reset_training_environment_does_not_emit_status_change_before_the_reprobe_resolves(monkeypatch):
    """With the deferred-clear behavior, _reset_training_environment itself no longer
    emits pytorch_status_changed synchronously — that only happens once a probe
    actually resolves, inside _handle_torch_check_output (see the parse/reset-pending
    branches there). A mocked _check_torch_version that never calls back (e.g. the
    real method's early return when no interpreter is found) must not see the signal
    fire from the reset call itself."""
    s = SetupTab()
    prev = s._settings.value("torch_version", "", type=str)
    try:
        monkeypatch.setattr(s, "_check_torch_version", lambda: None)
        seen = []
        s.pytorch_status_changed.connect(lambda: seen.append(True))
        s._reset_training_environment()
        assert not seen
    finally:
        s._settings.setValue("torch_version", prev)
        s._settings.sync()


# --- MOSS-Image model slots ---------------------------------------------------

def _moss_files(tmp_path):
    from test_model_check import (FLUX2_VAE_KEYS, MOSS_DIT_KEYS, MOSS_TE_KEYS,
                                  write_safetensors)
    return (
        write_safetensors(tmp_path / "moss_image_base_bf16.safetensors", MOSS_DIT_KEYS),
        write_safetensors(tmp_path / "qwen3.5_9b_int8_convrot.safetensors", MOSS_TE_KEYS),
        write_safetensors(tmp_path / "flux2-vae.safetensors", FLUX2_VAE_KEYS),
    )


def _restore(s, keys, saved):
    for k, v in zip(keys, saved):
        if v is None:
            s._settings.remove(k)
        else:
            s._settings.setValue(k, v)
    s._settings.sync()


def test_moss_paths_round_trip_through_settings(tmp_path):
    keys = ("moss_dit_path", "moss_te_path", "moss_vae_path")
    s = SetupTab()
    saved = [s._settings.value(k, None) for k in keys]
    try:
        dit, te, vae = _moss_files(tmp_path)
        s._moss_dit_edit.setText(str(dit))
        s._moss_te_edit.setText(str(te))
        s._moss_vae_edit.setText(str(vae))
        s._save_settings()
        again = SetupTab()
        assert again.model_paths("moss") == (str(dit), str(te), str(vae))
        assert again.get_moss_dit_path() == str(dit)
        assert again.get_moss_te_path() == str(te)
        assert again.get_moss_vae_path() == str(vae)
    finally:
        _restore(s, keys, saved)


def test_environment_check_names_the_missing_moss_file(tmp_path):
    s = SetupTab()
    sd = tmp_path / "sd"
    sd.mkdir()
    s._sdscripts_edit.setText(str(sd))
    s._output_edit.setText(str(tmp_path / "out"))
    for edit in (s._moss_dit_edit, s._moss_te_edit, s._moss_vae_edit):
        edit.setText("")
    from core.kohya_recipes import recipe
    (sd / recipe("moss").train_script).write_text("")
    ok, msg = s.is_environment_valid("moss")
    assert not ok and "MOSS-Image DiT" in msg and "not set" in msg
    dit, te, vae = _moss_files(tmp_path)
    s._moss_dit_edit.setText(str(dit))
    ok, msg = s.is_environment_valid("moss")
    assert not ok and "MOSS text encoder (Qwen3.5-9B)" in msg
    s._moss_te_edit.setText(str(te))
    ok, msg = s.is_environment_valid("moss")
    assert not ok and "MOSS VAE (FLUX.2)" in msg
    s._moss_vae_edit.setText(str(vae))
    ok, msg = s.is_environment_valid("moss")
    assert ok, msg


def test_environment_check_refuses_a_wrong_file_in_a_moss_slot(tmp_path):
    from test_model_check import MOSS_TE_W4A8_KEYS, write_safetensors
    s = SetupTab()
    sd = tmp_path / "sd"
    sd.mkdir()
    from core.kohya_recipes import recipe
    (sd / recipe("moss").train_script).write_text("")
    s._sdscripts_edit.setText(str(sd))
    s._output_edit.setText(str(tmp_path / "out"))
    dit, te, vae = _moss_files(tmp_path)
    s._moss_dit_edit.setText(str(dit))
    s._moss_vae_edit.setText(str(vae))
    s._moss_te_edit.setText(str(write_safetensors(tmp_path / "te.safetensors", MOSS_TE_W4A8_KEYS)))
    ok, msg = s.is_environment_valid("moss")
    assert not ok and "W4A8" in msg and "not supported" in msg


def test_model_paths_for_anima_are_the_anima_fields():
    s = SetupTab()
    assert s.model_paths("anima") == (s.get_dit_path(), s.get_qwen3_path(), s.get_vae_path())


def test_missing_script_wording_differs_for_anima_and_moss(tmp_path):
    s = SetupTab()
    sd = tmp_path / "sd"
    sd.mkdir()
    s._sdscripts_edit.setText(str(sd))
    s._output_edit.setText(str(tmp_path / "out"))
    ok, msg = s.is_environment_valid("anima")
    assert not ok and msg == (
        "sd-scripts path does not contain anima_train_network.py (update sd-scripts).")
    ok, msg = s.is_environment_valid("moss")
    assert not ok and "(re-run install.bat)." in msg


def test_opening_setup_keeps_saved_describe_paths(monkeypatch):
    """Selecting the saved describe model saves the picker; that used to run before
    the path boxes were filled, so every launch blanked the GGUF files (and the
    custom repo ID / model folder)."""
    from core.settings import AppSettings, DEFAULTS
    from core.describe_models import DESCRIBE_MODELS, GGUF_REPO_ID
    store = {
        "describe_model_index": [r[1] for r in DESCRIBE_MODELS].index(GGUF_REPO_ID),
        "describe_gguf_model": "D:/m/model.gguf",
        "describe_gguf_mmproj": "D:/m/mmproj-model.gguf",
        "describe_model_custom_id": "org/kept",
        "describe_cache_dir": "D:/cache",
    }
    monkeypatch.setattr(AppSettings, "get", lambda self, k: store.get(k, DEFAULTS.get(k)))
    monkeypatch.setattr(AppSettings, "set", lambda self, k, v: store.__setitem__(k, v))
    SetupTab()
    assert store["describe_gguf_model"] == "D:/m/model.gguf"
    assert store["describe_gguf_mmproj"] == "D:/m/mmproj-model.gguf"
    assert store["describe_model_custom_id"] == "org/kept"
    assert store["describe_cache_dir"] == "D:/cache"
