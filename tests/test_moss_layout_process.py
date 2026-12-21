"""Which describe models may make layouts, and the worker's command line."""
from core import moss_layout_process as mp

JOY = "fancyfeast/llama-joycaption-beta-one-hf-llava"


def test_joycaption_refused():
    assert mp.layout_model_problem(JOY) == (
        "JoyCaption can't place boxes. Pick a Qwen 3.5 describe model in Setup for MOSS Layout.")


def test_qwen_allowed_no_warning():
    assert mp.layout_model_problem("Qwen/Qwen3.5-4B") == ""
    assert mp.layout_model_warning("Qwen/Qwen3.5-4B") == ""


def test_custom_and_gguf_warn():
    warn = "Make sure this describe model is a Qwen-style vision model that can place boxes."
    assert mp.layout_model_warning("someone/some-vlm") == warn
    assert mp.layout_model_warning("gguf:local") == warn
    assert mp.layout_model_problem("gguf:local") == ""


def test_build_layout_args_gguf_flags():
    args = mp.build_layout_args("s.py", "a.png", "a.layout.json", model_id="gguf:local",
                                gguf_model="m.gguf", gguf_mmproj="p.gguf", llama_server="ls.exe")
    assert args[:4] == ["s.py", "a.png", "--out", "a.layout.json"]
    assert "--gguf_model=m.gguf" in args and "--llama_server=ls.exe" in args
    assert not any(a.startswith("--cache_dir") for a in args)
    plain = mp.build_layout_args("s.py", "a.png", "o.json", model_id="Qwen/Qwen3.5-4B",
                                 cache_dir="C:/hf", omit={"text", "color"})
    assert "--cache_dir=C:/hf" in plain and "--omit=color,text" in plain
    assert not any(a.startswith("--name") for a in plain)
    assert not any(a.startswith("--gguf") for a in plain)


def test_build_layout_args_think_find():
    assert "--think_find" in mp.build_layout_args("s.py", "a.png", "o.json", think_find=True)
    assert "--think_find" not in mp.build_layout_args("s.py", "a.png", "o.json")


def test_build_layout_args_recheck():
    assert "--recheck=c.json" in mp.build_layout_args("s.py", "a.png", "o.json", recheck="c.json")
    assert not any(a.startswith("--recheck") for a in mp.build_layout_args("s.py", "a.png", "o.json"))


def test_build_layout_args_canvas():
    assert not any(a.startswith("--canvas") for a in mp.build_layout_args("s.py", "i.png", "o.json"))
    args = mp.build_layout_args("s.py", "i.png", "o.json", canvas="collage")
    assert "--canvas=collage" in args
