"""The layout worker's llama.cpp request body (the model run itself needs a GPU)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _backend():
    spec = importlib.util.spec_from_file_location("describe_backend_under_test",
                                                  ROOT / "scripts" / "describe_backend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gguf_request_body():
    body = _backend().gguf_request_body("p", "data:x", 300)
    assert body["max_tokens"] == 300
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    parts = body["messages"][-1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[0]["image_url"]["url"] == "data:x" and parts[1]["text"] == "p"


def test_models_that_cannot_stop_thinking_think_briefly_with_room_to_answer():
    # Muse Glimmer ignores enable_thinking and defaults to its longest thinking, which
    # used up the token budget before the answer.
    be = _backend()
    think = be.jc.gguf_thinking("{%- set reasoning_effort = reasoning_effort | default('xhigh') -%}")
    assert think["kwargs"] == {"reasoning_effort": "low"} and think["extra_tokens"] > 0
    body = be.gguf_request_body("p", "data:x", 300, think)
    assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert body["max_tokens"] == 300 + think["extra_tokens"]


def test_models_that_can_stop_thinking_are_asked_to():
    jc = _backend().jc
    off = {"kwargs": {"enable_thinking": False}, "extra_tokens": 0}
    assert jc.gguf_thinking("{% if enable_thinking %}") == off
    assert jc.gguf_thinking("{% if enable_thinking %}{{ reasoning_effort }}") == off
    assert jc.gguf_thinking("") == off
