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


class _FakeProc:
    def __init__(self, *chunks):
        self.chunks, self.written = list(chunks), []

    def readAllStandardOutput(self):
        return self.chunks.pop(0).encode("utf-8") if self.chunks else b""

    def write(self, data):
        self.written.append(bytes(data))

    def state(self):
        from PySide6.QtCore import QProcess
        return QProcess.Running


def _proc(*chunks):
    from core.moss_cast import WHO_IS_WHO
    p = mp.MossLayoutProcess()
    p._process = _FakeProc(*(c.replace("MARK", WHO_IS_WHO) for c in chunks))
    logs, asks = [], []
    p.log_line.connect(logs.append)
    p.pick_needed.connect(asks.append)
    return p, logs, asks


def test_marker_emits_pick_needed():
    p, logs, asks = _proc("[Layout] 3 panels\nMARKC:/w/o.json.cast", ".json\n[Layout] more\n")
    p._on_read()
    p._on_read()
    assert asks == ["C:/w/o.json.cast.json"]
    assert logs == ["[Layout] 3 panels", "[Layout] more"]


def test_answer_writes_json_line():
    p, _, _ = _proc()
    p.answer({1: {"abbr": "MM", "name": "Mandy", "description": "Tall."}})
    assert p._process.written == [b'{"1": {"abbr": "MM", "name": "Mandy", "description": "Tall."}}\n']


def test_answer_none_writes_stop():
    p, _, _ = _proc()
    p.answer(None)
    assert p._process.written == [b"STOP\n"]


def test_marker_after_a_progress_bar_fragment():
    p, logs, asks = _proc("Loading 50%|#####     |\rMARKC:/o.cast.json\n")
    p._on_read()
    assert asks == ["C:/o.cast.json"]
    assert logs == ["Loading 50%|#####     |"]
