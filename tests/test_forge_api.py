import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import forge_api


def test_build_test_payload_has_trigger_and_lora():
    p = forge_api.build_test_payload("mychar_v1", "mychar", "standing in a field")
    assert p["prompt"].startswith("mychar, standing in a field")
    assert "<lora:mychar_v1:1.0>" in p["prompt"]
    assert p["width"] == 1024 and p["steps"] == 24


def test_build_test_payload_no_double_trigger():
    p = forge_api.build_test_payload("lr", "mychar", "mychar, closeup")
    assert p["prompt"].count("mychar") == 1 or p["prompt"].startswith("mychar, closeup")
    assert "<lora:lr:1.0>" in p["prompt"]


def test_deliver_lora_copies_file(tmp_path):
    src = tmp_path / "out" / "mylora.safetensors"
    src.parent.mkdir()
    src.write_bytes(b"weights")
    dest_dir = tmp_path / "forge" / "Lora"
    out = forge_api.deliver_lora(str(src), str(dest_dir), api_url=None)
    assert Path(out).is_file()
    assert Path(out).read_bytes() == b"weights"
    assert Path(out).name == "mylora.safetensors"


def test_deliver_lora_renames_with_dest_name(tmp_path):
    src = tmp_path / "out" / "mylora.safetensors"
    src.parent.mkdir()
    src.write_bytes(b"weights")
    dest_dir = tmp_path / "comfy" / "loras"
    out = forge_api.deliver_lora(str(src), str(dest_dir), api_url=None,
                                 dest_name="mylora_mychar.safetensors")
    assert Path(out).name == "mylora_mychar.safetensors"
    assert Path(out).read_bytes() == b"weights"


def test_ping_false_on_bad_url():
    # Nothing listening on this port → graceful False, not an exception.
    assert forge_api.ping("http://127.0.0.1:9", timeout=1.0) is False


# ---- send a MOSS layout to the extension ---------------------------------------

import io as _io
import urllib.error as _ue

_LAYOUT = {"width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
           "summary": {"caption": "A red ball."},
           "items": [{"label": "object", "caption": "A ball.", "bbox": [1, 2, 300, 400]}]}


def _http_error(code):
    return _ue.HTTPError("http://x", code, "err", {}, _io.BytesIO(b'{"detail": "bad scene"}'))


def test_send_layout_posts_save_then_inbox(monkeypatch):
    calls = []

    def fake_post(api_url, path, body, timeout=300.0):
        calls.append((path, body))
        return {"path": "LoRA Forge/ball.json"} if path.endswith("/save") else {"ok": True}

    monkeypatch.setattr(forge_api, "_post", fake_post)
    assert forge_api.send_layout("http://f", _LAYOUT, "ball", "data:image/jpeg;base64,AA") == ""
    assert [c[0] for c in calls] == ["/moss_layout/scenes/save", "/moss_layout/inbox"]
    save = calls[0][1]
    assert save["path"] == "LoRA Forge/ball" and save["overwrite"] is True
    assert json.loads(save["content"]) == _LAYOUT
    assert calls[1][1] == {"scene": "LoRA Forge/ball.json", "image": "data:image/jpeg;base64,AA",
                           "keep_lora": False, "keep_characters": False}


def test_scene_name_keeps_names_the_extension_accepts():
    assert forge_api.scene_file_name("wall_080(1)") == "wall_080(1)"
    assert forge_api.scene_file_name("x" * 120) == "x" * 120


def test_scene_name_shortens_long_names_and_keeps_them_apart():
    a, b = (forge_api.scene_file_name("DALL·E " + "long words " * 14 + end) for end in ("one", "two"))
    assert len(a) <= 120 and len(b) <= 120
    assert a != b and a.startswith("DALL·E long words")


def test_scene_name_drops_a_trailing_dot():
    assert forge_api.scene_file_name("the end...") == "the end"


def test_send_layout_shortens_a_long_picture_name(monkeypatch):
    saved = []
    monkeypatch.setattr(forge_api, "_post", lambda api_url, path, body, timeout=300.0: (
        saved.append(body) or {"path": "LoRA Forge/x.json"}))
    assert forge_api.send_layout("http://f", _LAYOUT, "p" * 155) == ""
    assert len(saved[0]["path"]) <= len("LoRA Forge/") + 120


def test_send_layout_keep_options_are_checked_first_then_sent(monkeypatch):
    calls = []
    monkeypatch.setattr(forge_api, "_get", lambda api_url, path, **k: calls.append((path, None)))
    monkeypatch.setattr(forge_api, "_post", lambda api_url, path, body, timeout=300.0: (
        calls.append((path, body)) or {"path": "LoRA Forge/ball.json"}))
    assert forge_api.send_layout("http://f", _LAYOUT, "ball", keep_lora=True) == ""
    assert [c[0] for c in calls] == [
        "/moss_layout/inbox/options", "/moss_layout/scenes/save", "/moss_layout/inbox"]
    assert calls[2][1]["keep_lora"] is True and calls[2][1]["keep_characters"] is False


def test_send_layout_keep_refuses_an_extension_that_would_ignore_it(monkeypatch):
    def missing(*a, **k):
        raise _http_error(404)
    monkeypatch.setattr(forge_api, "_get", missing)
    monkeypatch.setattr(forge_api, "_post", lambda *a, **k: pytest.fail("nothing may be sent"))
    assert "out of date" in forge_api.send_layout("http://f", _LAYOUT, "ball", keep_characters=True)


def test_send_layout_forge_down(monkeypatch):
    def down(*a, **k):
        raise _ue.URLError("refused")
    monkeypatch.setattr(forge_api, "_post", down)
    assert forge_api.send_layout("http://127.0.0.1:7860", _LAYOUT, "ball") == (
        "Forge isn't reachable at http://127.0.0.1:7860. Start Forge, then Send again.")


def test_send_layout_old_extension(monkeypatch):
    def fake_post(api_url, path, body, timeout=300.0):
        if path == "/moss_layout/inbox":
            raise _http_error(404)
        return {"path": "LoRA Forge/ball.json"}
    monkeypatch.setattr(forge_api, "_post", fake_post)
    assert forge_api.send_layout("http://f", _LAYOUT, "ball") == (
        "Forge's MOSS Layout extension is missing or out of date. Update it, then restart Forge.")


def test_send_layout_other_http_error(monkeypatch):
    def fake_post(api_url, path, body, timeout=300.0):
        raise _http_error(400)
    monkeypatch.setattr(forge_api, "_post", fake_post)
    assert forge_api.send_layout("http://f", _LAYOUT, "ball") == "Forge refused the layout: bad scene"


def test_list_cast_files_ok(monkeypatch):
    monkeypatch.setattr(forge_api, "_get", lambda api_url, path, **k: {"files": ["a.jbcast", "b.jbcast"]})
    assert forge_api.list_cast_files("http://x") == (["a.jbcast", "b.jbcast"], "")


def test_list_cast_files_unreachable(monkeypatch):
    import urllib.error

    def down(*a, **k):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(forge_api, "_get", down)
    names, msg = forge_api.list_cast_files("http://x")
    assert names == [] and "isn't reachable" in msg


def test_read_cast_file_quotes_name(monkeypatch):
    seen = []
    monkeypatch.setattr(forge_api, "_get", lambda api_url, path, **k: seen.append(path) or {
        "characters": [{"abbr": "MM", "name": "Mandy", "description": "Tall.", "tags": []},
                       {"abbr": "", "name": "", "description": ""}]})
    chars, msg = forge_api.read_cast_file("http://x", "Billy and Beverly.jbcast")
    assert seen == ["/moss_layout/characters/file?name=Billy%20and%20Beverly.jbcast"]
    assert chars == [{"abbr": "MM", "name": "Mandy", "description": "Tall."}] and msg == ""
