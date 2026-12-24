"""MOSS box captions as training files, checked against the bundled trainer's own maths."""
import ast
import json
import math
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import toml
from PIL import Image

from core import moss_captions as mc, whos_who as ww
from core.config_generator import generate_configs

_TRAINER = Path(__file__).resolve().parents[1] / "sd-scripts" / "library" / "dataset.py"


def test_bucket_matches_the_trainer():
    tree = ast.parse(_TRAINER.read_text(encoding="utf-8")) if _TRAINER.is_file() else None
    if tree is None:
        pytest.skip("sd-scripts is not installed")
    space = {"math": math, "np": np, "random": random, "Tuple": Tuple}
    exec(compile(ast.Module([n for n in tree.body if getattr(n, "name", "") == "BucketManager"],
                            []), "dataset", "exec"), space)
    rng = random.Random(3)
    for res in (768, 1024):
        manager = space["BucketManager"](True, (res, res), 512, 1536, 64)
        for _ in range(3000):
            w, h = rng.randint(300, 5000), rng.randint(300, 5000)
            if not 0.3 < w / h < 3.3:
                continue
            reso, scaled, _err = manager.select_bucket(w, h)
            assert mc.bucket_for(w, h, res) == (reso, scaled), (w, h, res)


def _draft(box, w=1536, h=1024, **extra):
    return {"width": w, "height": h, "bbox_coord_space": "abs", "bbox_format": "xyxy",
            "summary": {"caption": "Jack stands.\nJack: They wear a suit.", "canvas": "single"},
            "items": [{"label": "character", "bbox": box, "caption": "Jack “hi” (wave)", **extra}]}


def test_moss_own_example_box():
    # OpenMOSS's documented example: a 1536x1024 canvas.
    got = json.loads(mc.compile_layout(_draft([176, 224, 800, 864]), (1536, 1024), 1254))
    assert got["items"][0]["bbox"] == [-288, -592, 352, 32]
    assert (got["bbox_coord_space"], got["bbox_format"]) == ("abs_centralized", "yxyx")
    assert "width" not in got and list(got)[:2] == ["summary", "items"]


def test_boxes_follow_the_trainers_scale_and_crop():
    # 626x480 is not scaled, only cropped to 576x448: 25 px off each side, 16 off the top.
    text = mc.compile_layout(_draft([0, 0, 1252, 960], 1252, 960), (626, 480), 1024)
    assert json.loads(text)["items"][0]["bbox"] == [-224, -288, 224, 288]
    assert "\n" not in text and "“hi” (wave)" in text


def _run(tmp_path, box_captions=True, **kw):
    data = tmp_path / "set"
    data.mkdir(exist_ok=True)
    cfg, ds = generate_configs(
        output_dir=str(tmp_path / "out"), lora_name="t", dit_path="d", qwen3_path="q",
        vae_path="v", dataset_folder=str(data), epochs=1, repeats=1, model="moss",
        optimizer="adamw8bit", box_captions=box_captions, **kw)
    return data, cfg, toml.load(ds)


def _picture(data, name, layout=True, caption="Jack, a man waves."):
    Image.new("RGB", (626, 480), (len(name), 9, 9)).save(data / name)
    (data / name).with_suffix(".txt").write_text(caption, encoding="utf-8")
    if layout:
        p = ww.layout_path(str(data), ww.picture_id(data / name))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"people": "", "draft": _draft([0, 0, 600, 900], 1252, 960)}))


def test_both_captions_reach_the_trainer(tmp_path):
    data, cfg, ds = _run(tmp_path)
    assert ds["general"]["caption_extension"] == ".moss"
    _picture(data, "a.png")
    _picture(data, "bb.png", layout=False)
    line = mc.write_for_run(cfg)
    assert "1 of 2 pictures" in line
    text = (data / "a.moss").read_text(encoding="utf-8")
    boxes, plain = (p.strip() for p in text.split(ds["general"]["multiline_caption_separator"]))
    assert json.loads(boxes)["items"] and plain == "Jack, a man waves."
    assert (data / "bb.moss").read_text(encoding="utf-8").strip() == "Jack, a man waves."
    assert (data / "a.txt").read_text(encoding="utf-8") == "Jack, a man waves."


def test_off_leaves_the_run_alone(tmp_path):
    data, cfg, ds = _run(tmp_path, box_captions=False)
    _picture(data, "a.png")
    assert mc.write_for_run(cfg) == "" and not (data / "a.moss").exists()
    assert ds["general"]["caption_extension"] == ".txt"
    assert "enable_multiline_caption" not in ds["general"]


def test_refusals(tmp_path):
    data, cfg, _ds = _run(tmp_path)
    _picture(data, "a.png", layout=False)
    with pytest.raises(mc.BoxCaptionError, match="none have been made"):
        mc.write_for_run(cfg)
    _data, cfg, _ds = _run(tmp_path, overrides={"dataset_toml.general.flip_aug": True})
    with pytest.raises(mc.BoxCaptionError, match="flip_aug"):
        mc.write_for_run(cfg)
    _data, cfg, _ds = _run(tmp_path, enable_bucket=False)
    with pytest.raises(mc.BoxCaptionError, match="bucketing"):
        mc.write_for_run(cfg)
