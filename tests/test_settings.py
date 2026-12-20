import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QSettings
from core.settings import AppSettings



def _unseeded(text: str) -> str:
    """The prompt lines without the fixed preview seed (asserted in test_preview_prompts)."""
    import re
    return re.sub(r" --d \d+$", "", text, flags=re.M)

def _appsettings(tmp_path):
    s = QSettings(str(tmp_path / "t.ini"), QSettings.IniFormat)
    return AppSettings(s)


def test_min_free_vram_default_is_int(tmp_path):
    a = _appsettings(tmp_path)
    val = a.get("min_free_vram_mb")
    assert isinstance(val, int) and val == 12000


def test_roundtrip_typed(tmp_path):
    a = _appsettings(tmp_path)
    a.set("default_network_dim", 32)
    a.set("save_every_n_steps", 100)
    a.set("logit_mean", 0.5)
    a.set("model_scan_dir", "C:/models")
    assert a.get("default_network_dim") == 32 and isinstance(a.get("default_network_dim"), int)
    assert a.get("save_every_n_steps") == 100 and isinstance(a.get("save_every_n_steps"), int)
    assert a.get("logit_mean") == 0.5
    assert a.get("model_scan_dir") == "C:/models"


def test_sample_prompts_session_only_not_persisted(tmp_path):
    # The sample-prompts box must not carry text across sessions: set is in-memory
    # only, so a fresh AppSettings (a new app launch) starts clean.
    path = str(tmp_path / "t.ini")
    a = AppSettings(QSettings(path, QSettings.IniFormat))
    a.set("sample_prompts", "block one\nblock two")
    assert a.get("sample_prompts") == "block one\nblock two"  # in-session roundtrip
    fresh = AppSettings(QSettings(path, QSettings.IniFormat))
    assert fresh.get("sample_prompts") == ""                  # not carried over


def test_normal_key_still_persists_across_instances(tmp_path):
    # Only sample_prompts is ephemeral; ordinary keys must still survive a restart.
    path = str(tmp_path / "t.ini")
    a = AppSettings(QSettings(path, QSettings.IniFormat))
    a.set("default_network_dim", 64)
    fresh = AppSettings(QSettings(path, QSettings.IniFormat))
    assert fresh.get("default_network_dim") == 64


def test_migration_copies_legacy_once(tmp_path):
    import core.settings as S
    old = QSettings(str(tmp_path / "old.ini"), QSettings.IniFormat)
    new = QSettings(str(tmp_path / "new.ini"), QSettings.IniFormat)
    old.setValue("dit_path", "X")
    old.sync()
    S._migrate_between(old, new)
    assert new.value("dit_path") == "X"
    # Idempotent + non-destructive: a second run must not re-copy or clobber.
    new.setValue("dit_path", "Y")
    S._migrate_between(old, new)
    assert new.value("dit_path") == "Y"


def test_migration_skips_populated_new_store(tmp_path):
    import core.settings as S
    old = QSettings(str(tmp_path / "old.ini"), QSettings.IniFormat)
    new = QSettings(str(tmp_path / "new.ini"), QSettings.IniFormat)
    old.setValue("dit_path", "OLD")
    new.setValue("vae_path", "ALREADY")
    old.sync(); new.sync()
    S._migrate_between(old, new)
    assert new.value("dit_path") is None      # not copied — new store already had data
    assert new.value("vae_path") == "ALREADY"


def test_defaults(tmp_path):
    a = _appsettings(tmp_path)
    assert a.get("default_optimizer") == "prodigy"
    assert a.get("forge_api_url") == "http://127.0.0.1:7860"
    assert a.get("sample_enable") is True          # previews on by default
    assert a.get("save_every_n_steps") == 250


def test_fp8_scaled_is_not_a_setting(tmp_path):
    # fp8_scaled is a no-op on Anima and must not be exposed as a knob.
    try:
        _appsettings(tmp_path).get("fp8_scaled")
        raise AssertionError("fp8_scaled should not be a known setting")
    except KeyError:
        pass


def test_extra_args_empty_by_default(tmp_path):
    assert _appsettings(tmp_path).build_extra_training_args() == {}


def test_extra_args_includes_enabled_only(tmp_path):
    a = _appsettings(tmp_path)
    a.set("flip_aug", True)
    a.set("caption_dropout_rate", 0.1)
    a.set("network_dropout", 0.2)
    a.set("weighting_scheme", "logit_normal")
    e = a.build_extra_training_args()
    assert e == {"flip_aug": True, "caption_dropout_rate": 0.1,
                 "network_dropout": 0.2, "weighting_scheme": "logit_normal"}


def test_extra_args_omits_zero_dropout(tmp_path):
    a = _appsettings(tmp_path)
    a.set("caption_dropout_rate", 0.0)
    assert "caption_dropout_rate" not in a.build_extra_training_args()


def test_sample_args_disabled_returns_empty(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_enable", False)
    assert a.prepare_sample_args(str(tmp_path), "lr") == {}


def test_sample_args_enabled_no_prompts_falls_back_to_trigger(tmp_path):
    # Enabled with no authored prompts: previews still render using the trigger alone.
    a = _appsettings(tmp_path)   # sample_enable defaults True
    a.set("sample_quality_prefix", "")  # isolate trigger behavior from the quality prefix
    args = a.prepare_sample_args(str(tmp_path), "lr", trigger_word="mychar")
    f = tmp_path / "configs" / "lr_sample.txt"
    assert f.is_file()
    assert _unseeded(f.read_text(encoding="utf-8")).strip() == "mychar"
    assert args["sample_prompts"].endswith("lr_sample.txt")


def test_sample_args_writes_file_with_trigger(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_quality_prefix", "")  # isolate trigger behavior from the quality prefix
    a.set("sample_prompts", "a girl on a bench\nmychar, a closeup")
    args = a.prepare_sample_args(str(tmp_path), "lr", trigger_word="mychar")
    f = tmp_path / "configs" / "lr_sample.txt"
    assert f.is_file()
    lines = _unseeded(f.read_text(encoding="utf-8")).strip().splitlines()
    assert lines[0] == "mychar, a girl on a bench"   # trigger prepended
    assert lines[1] == "mychar, a closeup"            # already had trigger, not doubled
    assert args["sample_prompts"].endswith("lr_sample.txt")
    assert args["sample_every_n_epochs"] == 1   # default: a preview every epoch


def test_prepare_sample_args_prepends_trigger_and_style_anchor(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_quality_prefix", "")  # isolate trigger/anchor behavior from the quality prefix
    a.set("sample_prompts", "standing in a field\nmychar, sitting on a bench")
    out = a.prepare_sample_args(str(tmp_path), "demo", trigger_word="mychar", style_anchor="@mystyle")
    written = _unseeded((tmp_path / "configs" / "demo_sample.txt").read_text(encoding="utf-8")).splitlines()
    # both activation words prepended to the first prompt
    assert written[0] == "mychar, @mystyle, standing in a field"
    # trigger already present -> not duplicated; anchor still added
    assert written[1] == "@mystyle, mychar, sitting on a bench"
    assert out["sample_prompts"].endswith("demo_sample.txt")


def test_sample_cadence_and_count_are_not_settings(tmp_path):
    """Hardwired constants, not configurable keys. A stale registry value is inert."""
    import pytest
    from core.settings import SAMPLE_EVERY_N_EPOCHS, SAMPLE_COUNT
    assert SAMPLE_EVERY_N_EPOCHS == 1
    assert SAMPLE_COUNT == 3
    a = _appsettings(tmp_path)
    for key in ("sample_every_n_epochs", "sample_count"):
        with pytest.raises(KeyError):
            a.get(key)


def test_prepare_sample_args_always_emits_cadence_one(tmp_path):
    """Even if an old QSettings store still holds 2, the emitted arg is 1."""
    a = _appsettings(tmp_path)
    a._s.setValue("sample_every_n_epochs", 2)   # simulate the drifted store
    a.set("sample_enable", True)
    a.set("sample_prompts", "a portrait")
    args = a.prepare_sample_args(str(tmp_path), "lr")
    assert args["sample_every_n_epochs"] == 1


def test_quality_prefix_leads_then_trigger(tmp_path):
    # Default quality prefix is on: it leads, the trigger follows, then the prompt body.
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_prompts", "sitting on a bench")
    a.prepare_sample_args(str(tmp_path), "demo", trigger_word="mychar")
    line = _unseeded((tmp_path / "configs" / "demo_sample.txt").read_text(encoding="utf-8")).splitlines()[0]
    assert line == "masterpiece, best quality, score_7, safe, mychar, sitting on a bench"


def test_quality_prefix_not_duplicated(tmp_path):
    # A quality token already in the prompt is not added again.
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_prompts", "best quality, a closeup")
    a.prepare_sample_args(str(tmp_path), "demo", trigger_word="mychar")
    line = _unseeded((tmp_path / "configs" / "demo_sample.txt").read_text(encoding="utf-8")).splitlines()[0]
    assert line.count("best quality") == 1
    assert line == "masterpiece, score_7, safe, mychar, best quality, a closeup"


def test_quality_prefix_cleared_gives_raw(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_quality_prefix", "")
    a.set("sample_prompts", "a closeup")
    a.prepare_sample_args(str(tmp_path), "demo", trigger_word="mychar")
    line = _unseeded((tmp_path / "configs" / "demo_sample.txt").read_text(encoding="utf-8")).splitlines()[0]
    assert line == "mychar, a closeup"


def test_prepare_sample_args_explicit_prompts_override_settings(tmp_path):
    # Batch runs pass their own snapshot; the live settings box must not leak in.
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_quality_prefix", "")
    a.set("sample_prompts", "stale box text")
    a.prepare_sample_args(str(tmp_path), "demo", trigger_word="mychar",
                          prompts=["a walk in the park", "mychar, at night"])
    lines = _unseeded((tmp_path / "configs" / "demo_sample.txt").read_text(encoding="utf-8")).strip().splitlines()
    assert lines == ["mychar, a walk in the park", "mychar, at night"]


def test_prepare_sample_args_explicit_empty_falls_back_to_trigger(tmp_path):
    # An explicit empty list (captionless dataset) still renders a minimal preview.
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_quality_prefix", "")
    a.set("sample_prompts", "stale box text")
    a.prepare_sample_args(str(tmp_path), "demo", trigger_word="mychar", prompts=[])
    lines = _unseeded((tmp_path / "configs" / "demo_sample.txt").read_text(encoding="utf-8")).strip().splitlines()
    assert lines == ["mychar"]


def test_ui_font_defaults(tmp_path):
    a = _appsettings(tmp_path)
    assert a.get("ui_font_mode") == "forge"
    assert a.get("ui_font_family") == ""


def test_ui_font_roundtrip(tmp_path):
    a = _appsettings(tmp_path)
    a.set("ui_font_mode", "custom")
    a.set("ui_font_family", "Arial")
    assert a.get("ui_font_mode") == "custom"
    assert a.get("ui_font_family") == "Arial"


def test_caption_existing_policy_defaults_to_ask(tmp_path):
    from core.caption_policy import ASK, KEEP
    a = _appsettings(tmp_path)
    assert a.get("caption_existing_policy") == ASK
    a.set("caption_existing_policy", KEEP)
    assert a.get("caption_existing_policy") == KEEP


def test_startup_update_check_defaults(tmp_path):
    a = _appsettings(tmp_path)          # existing helper at the top of test_settings.py
    assert a.get("startup_update_check") is True
    assert a.get("skipped_update_commit") == ""


def test_startup_update_check_roundtrip(tmp_path):
    a = _appsettings(tmp_path)
    a.set("startup_update_check", False)
    a.set("skipped_update_commit", "a" * 40)
    assert a.get("startup_update_check") is False
    assert a.get("skipped_update_commit") == "a" * 40


def test_sample_flags_appended(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_quality_prefix", "")
    a.set("sample_prompts", "a girl on a bench\nmychar, a closeup")
    a.prepare_sample_args(str(tmp_path), "lr", trigger_word="mychar",
                          sample_flags="--s 24 --l 3.0 --fs 5.0")
    lines = (tmp_path / "configs" / "lr_sample.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("mychar, a girl on a bench --s 24 --l 3.0 --fs 5.0 --d ")
    assert all(" --s 24 --l 3.0 --fs 5.0 --d " in ln for ln in lines)


def test_sample_flags_empty_matches_today(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_quality_prefix", "")
    a.set("sample_prompts", "a girl on a bench")
    a.prepare_sample_args(str(tmp_path), "lr")
    plain = (tmp_path / "configs" / "lr_sample.txt").read_text(encoding="utf-8")
    a.prepare_sample_args(str(tmp_path), "lr", sample_flags="")
    assert (tmp_path / "configs" / "lr_sample.txt").read_text(encoding="utf-8") == plain
    assert "--s" not in plain


def test_prepare_sample_args_cadence_override(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_enable", True)
    a.set("sample_prompts", "a portrait")
    assert a.prepare_sample_args(str(tmp_path), "lr", sample_every_n_epochs=3)[
        "sample_every_n_epochs"] == 3


def test_prepare_sample_args_flattens_multiline_prompt(tmp_path):
    a = _appsettings(tmp_path)
    a.set("sample_quality_prefix", "")
    a.prepare_sample_args(str(tmp_path), "lr", prompts=["line one.\nline two."], force=True)
    lines = (tmp_path / "configs" / "lr_sample.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].startswith("line one. line two. --d ")


def test_rename_chain_brings_animaforge_store_into_lora_forge(tmp_path):
    # The AnimaForge -> LoRA Forge rename must carry every saved setting over.
    import core.settings as S
    anima = QSettings(str(tmp_path / "anima.ini"), QSettings.IniFormat)
    pony = QSettings(str(tmp_path / "pony.ini"), QSettings.IniFormat)
    new = QSettings(str(tmp_path / "new.ini"), QSettings.IniFormat)
    anima.setValue("describe_cache_dir", "D:/models/JoyCaption")
    anima.sync()
    S._migrate_chain([(anima, "_migrated_from_animaforge"), (pony, "_migrated_from_pony")], new)
    assert new.value("describe_cache_dir") == "D:/models/JoyCaption"


def test_rename_chain_still_reaches_the_oldest_store(tmp_path):
    # A user who only ever had the PonyExpress store (no AnimaForge one) keeps it too.
    import core.settings as S
    anima = QSettings(str(tmp_path / "anima.ini"), QSettings.IniFormat)
    pony = QSettings(str(tmp_path / "pony.ini"), QSettings.IniFormat)
    new = QSettings(str(tmp_path / "new.ini"), QSettings.IniFormat)
    pony.setValue("dit_path", "P")
    pony.sync()
    S._migrate_chain([(anima, "_migrated_from_animaforge"), (pony, "_migrated_from_pony")], new)
    assert new.value("dit_path") == "P"


def test_store_names_are_lora_forge():
    import core.settings as S
    assert (S.SETTINGS_ORG, S.SETTINGS_APP) == ("LoRA Forge", "LoRA Forge")


def test_previews_off_is_not_remembered(tmp_path):
    """Off is a one-run choice: neither this session's nor an older version's saved
    "off" reaches the next launch."""
    a = _appsettings(tmp_path)
    a.set("sample_enable", False)
    assert a.get("sample_enable") is False
    assert _appsettings(tmp_path).get("sample_enable") is True
    a._s.setValue("sample_enable", False)   # written by versions up to 3.2.4
    a._s.sync()
    assert _appsettings(tmp_path).get("sample_enable") is True
