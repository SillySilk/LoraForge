"""Old AnimaForge-named files inside a dataset folder are adopted under the LoRA Forge names."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import caption_manifest as cm
from core import characters as C


def test_new_names():
    assert C.FILENAME == "loraforge_characters.json"
    assert cm.MANIFEST_REL == Path(".loraforge") / "progress.json"


def test_old_characters_file_is_renamed_and_read(tmp_path):
    (tmp_path / "animaforge_characters.json").write_text(
        json.dumps({"roster": [{"token": "rei", "description": "blue hair"}]}), encoding="utf-8")
    data = C.load(str(tmp_path))
    assert data.roster[0].token == "rei"
    assert (tmp_path / "loraforge_characters.json").is_file()
    assert not (tmp_path / "animaforge_characters.json").exists()


def test_old_progress_folder_is_renamed_and_read(tmp_path):
    old = tmp_path / ".animaforge"
    old.mkdir()
    (old / "progress.json").write_text(json.dumps({"version": 1, "images": {"a.png": {}}}),
                                       encoding="utf-8")
    assert "a.png" in cm.load(str(tmp_path)).get("images", {})
    assert (tmp_path / ".loraforge" / "progress.json").is_file()
    assert not old.exists()


def test_new_file_wins_when_both_exist(tmp_path):
    (tmp_path / "animaforge_characters.json").write_text(
        json.dumps({"style_anchor": "@old"}), encoding="utf-8")
    (tmp_path / "loraforge_characters.json").write_text(
        json.dumps({"style_anchor": "@new"}), encoding="utf-8")
    assert C.load(str(tmp_path)).style_anchor == "@new"
    assert (tmp_path / "animaforge_characters.json").exists()   # left alone, never clobbered
