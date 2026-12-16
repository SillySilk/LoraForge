"""One describe model, loaded once, asked many questions: transformers or llama.cpp.

Used by scripts/moss_layout_run.py, which asks several prompts per image (find the
boxes, describe each, describe the whole). joycaption_run.py keeps its own loop on
purpose: it is the working describe path, and this module copies its load recipe
rather than changing it. Helpers are imported from it so the two can't drift.
"""
import importlib.util
import json
import re
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_joycaption_run", _HERE / "joycaption_run.py")
jc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jc)
log = jc.log

SYSTEM = "You are a careful image analyst."


class BackendError(Exception):
    """The model could not be loaded or stopped answering; the message says why."""


def gguf_request_body(prompt: str, data_url: str, max_tokens: int, think: bool = False) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt}]},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "top_p": 0.9,
        # Qwen3.5 is a thinking model; reasoning is off unless asked for, since it eats
        # the token budget (the find pass may ask, with a budget sized for it).
        "chat_template_kwargs": {"enable_thinking": bool(think)},
    }


def _data_url(image) -> str:
    import base64
    import io
    image = image.convert("RGB")
    image.thumbnail((1536, 1536))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class GgufBackend:
    """A private llama-server for one local GGUF + mmproj, started as joycaption_run does."""

    def __init__(self, gguf_model: str, gguf_mmproj: str, llama_server: str, max_time: float):
        root = str(_HERE.parent)
        if root not in sys.path:
            sys.path.append(root)
        from core.describe_models import gguf_problem
        problem = gguf_problem(gguf_model, gguf_mmproj)
        if problem:
            raise BackendError(problem)
        server = Path(llama_server)
        if not server.is_file():
            raise BackendError(f"the llama.cpp engine is missing: {server}. "
                               f"Re-run install.bat to fetch it.")
        self.max_time = max_time
        port = jc._free_port()
        cmd = [str(server), "-m", gguf_model, "--mmproj", gguf_mmproj, "-ngl", "99",
               "-c", "16384", "-np", "1", "--host", "127.0.0.1", "--port", str(port),
               "--no-webui"]
        log(f"[Layout] Loading {Path(gguf_model).name} with llama.cpp…")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.server_log = Path(root) / "logs" / "llama_server.log"
        self.server_log.parent.mkdir(exist_ok=True)
        with open(self.server_log, "w", encoding="utf-8", errors="replace") as out:
            self.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                         creationflags=flags)
        jc._kill_with_parent(self.proc)
        self.base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 300
        while True:
            if self.proc.poll() is not None:
                raise BackendError(f"llama.cpp stopped while loading (exit "
                                   f"{self.proc.returncode}). Detail: {self.server_log}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() > deadline:
                self.proc.kill()
                raise BackendError(f"llama.cpp did not finish loading in 5 minutes. "
                                   f"Detail: {self.server_log}")
            time.sleep(1)
        log("[Layout] Model ready on llama.cpp.")

    def ask(self, image, prompt: str, max_tokens: int, think: bool = False) -> str:
        body = gguf_request_body(prompt, _data_url(image), max_tokens, think)
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.max_time + 60) as r:
                reply = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            if self.proc.poll() is not None:
                raise BackendError(f"llama.cpp stopped. Detail: {self.server_log}")
            raise BackendError(f"llama.cpp request failed: {e}")
        return reply["choices"][0]["message"].get("content") or ""

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()


class TransformersBackend:
    """A Hugging Face vision model, loaded 4-bit as joycaption_run loads it."""

    def __init__(self, model_id: str, cache_dir: str, no_4bit: bool, max_time: float):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.max_time = max_time
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cache_kw = {"cache_dir": cache_dir} if cache_dir else {}
        log(f"[Layout] Loading model {model_id}…")
        try:
            self.processor = AutoProcessor.from_pretrained(model_id, **cache_kw)
            model = None
            if self.device == "cuda" and not no_4bit:
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=["vision_tower", "multi_modal_projector",
                                           "visual", "lm_head"])
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id, quantization_config=bnb, torch_dtype=torch.bfloat16,
                    device_map={"": 0}, **cache_kw)
            if model is None:
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16, **cache_kw).to(self.device)
        except Exception:
            raise BackendError(f"could not load {model_id}:\n{traceback.format_exc()}")
        model.eval()
        self.model = model
        log(f"[Layout] Model ready on {self.device}.")

    def ask(self, image, prompt: str, max_tokens: int, think: bool = False) -> str:
        torch = self.torch
        convo = [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(convo, tokenize=False,
                                                  add_generation_prompt=True,
                                                  enable_thinking=bool(think))
        inputs = self.processor(text=[text], images=[image.convert("RGB")],
                                return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                      max_time=self.max_time)[0]
        ids = ids[inputs["input_ids"].shape[1]:]
        if think:   # keep the think tags so the reasoning can be cut off the answer
            text = self.processor.tokenizer.decode(ids, skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False)
            if "</think>" in text:
                text = text.rsplit("</think>", 1)[1]
            return re.sub(r"<\|[^|>]*\|>", "", text).strip()
        return self.processor.tokenizer.decode(ids, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False).strip()

    def close(self):
        pass


def open_backend(args):
    """The backend the run's flags name. "gguf:local" never reaches transformers."""
    if args.gguf_model or args.llama_server or args.model_id == "gguf:local":
        return GgufBackend(args.gguf_model, args.gguf_mmproj, args.llama_server, args.max_time)
    return TransformersBackend(args.model_id, args.cache_dir, args.no_4bit, args.max_time)
