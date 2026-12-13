"""MOSS Layout draft core: canvas size, box conversion, reply parsing, draft checks."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from core import moss_layout as ml

EXT_JS = Path(r"C:\AI\Apps\Forge Neo\forge-neo\extensions\sd-forge-moss-layout\javascript")


def _draft(**over):
    d = ml.build_draft(
        1024, 768,
        {"caption": "A watercolor park scene.", "meta": ["watercolor"], "canvas": "single"},
        [{"label": "character", "caption": "A girl in a red coat.", "bbox": [10, 20, 300, 400]},
         {"label": "text", "caption": "A sign reading OPEN.", "text": "OPEN",
          "bbox": [500, 100, 700, 200]}])
    d.update(over)
    return d


def test_canvas_size_square():
    assert ml.canvas_size(2000, 2000) == (1024, 1024)


def test_canvas_size_keeps_aspect():
    w, h = ml.canvas_size(1536, 1024)
    assert w % 16 == 0 and h % 16 == 0
    assert abs(w / h - 1.5) / 1.5 < 0.02


def test_canvas_size_tiny_and_wide():
    for size in ((40, 40), (4000, 100)):
        w, h = ml.canvas_size(*size)
        assert w >= 16 and h >= 16 and w % 16 == 0 and h % 16 == 0


def test_to_canvas_box_scales_and_clamps():
    assert ml.to_canvas_box([0, 0, 500, 1000], 1024, 768) == [0, 0, 512, 768]
    assert ml.to_canvas_box([900, 900, 1000, 1000], 1024, 1024) == [922, 922, 1024, 1024]


def test_to_canvas_box_drops_tiny_and_reversed():
    assert ml.to_canvas_box([10, 10, 15, 900], 1024, 1024) is None
    assert ml.to_canvas_box([500, 500, 400, 600], 1024, 1024) is None


def test_parse_find_reply_fenced_and_chatty():
    reply = ('<think>x</think>Sure!\n```json\n'
             '[{"label":"character","name":"girl","bbox_2d":[1,2,300,400]}]\n```')
    items = ml.parse_find_reply(reply)
    assert len(items) == 1 and items[0]["label"] == "character"


def test_parse_find_reply_rejects_pixel_coords():
    reply = '[{"label":"object","name":"car","bbox_2d":[10,10,1500,900]}]'
    with pytest.raises(ml.LayoutError) as e:
        ml.parse_find_reply(reply)
    assert "0–1000" in str(e.value)


def test_parse_find_reply_drops_unknown_labels():
    reply = ('[{"label":"sky","name":"sky","bbox_2d":[0,0,1000,300]},'
             '{"label":"object","name":"cup","bbox_2d":[100,100,300,300]}]')
    assert [i["label"] for i in ml.parse_find_reply(reply)] == ["object"]


def test_parse_summary_reply_defaults_bad_canvas():
    s = ml.parse_summary_reply('{"caption":"A poster.","meta":["poster"],"canvas":"poster"}')
    assert s == {"caption": "A poster.", "meta": ["poster"], "canvas": "single"}


def test_validate_draft_ok_and_errors():
    assert ml.validate_draft(_draft()) == ""
    assert "multiple of 16" in ml.validate_draft(_draft(width=1000))
    bad_text = _draft()
    del bad_text["items"][1]["text"]
    assert "text items require" in ml.validate_draft(bad_text)
    outside = _draft()
    outside["items"][0]["bbox"] = [10, 20, 1100, 400]
    assert "inside the canvas" in ml.validate_draft(outside)


@pytest.mark.skipif(not (shutil.which("node") and EXT_JS.is_dir()),
                    reason="needs node and the MOSS Layout extension")
def test_draft_compiles_in_extension_js(tmp_path):
    draft_file = tmp_path / "draft.json"
    draft_file.write_text(json.dumps(_draft()), encoding="utf-8")
    script = (
        "const fs=require('fs'),vm=require('vm'),path=require('path');"
        "const ctx=vm.createContext({});"
        "for (const f of ['fields.js','compile.js'])"
        " vm.runInContext(fs.readFileSync(path.join(process.argv[1],f),'utf8'),ctx);"
        "process.stdout.write(ctx.mlCompilePrompt(fs.readFileSync(process.argv[2],'utf8')));")
    out = subprocess.run(["node", "-e", script, str(EXT_JS), str(draft_file)],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    assert "abs_centralized" in out.stdout
