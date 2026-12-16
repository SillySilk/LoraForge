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


def test_gguf_request_body_can_think():
    body = _backend().gguf_request_body("p", "data:x", 8192, think=True)
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
