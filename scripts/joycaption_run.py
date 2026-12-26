"""Generate natural-language captions for a folder of images using JoyCaption.

Writes one sidecar caption file per image (default extension '.nl'), leaving the
booru-tag '.tags' files and the merged '.txt' files untouched. Intended to be
launched as a subprocess by core/joycaption.py inside the sd-scripts venv.

Default model: fancyfeast/llama-joycaption-beta-one-hf-llava (anime/booru-aware,
uncensored); --model_id takes any Hugging Face vision-language repo that loads
through AutoModelForImageTextToText. Setup owns the choice; see core/describe_models.py.

Pass --cache_dir ONLY to override where models live. Omitting it lets Hugging Face
use HF_HUB_CACHE / HF_HOME / ~/.cache/huggingface/hub, so a model already on disk
(including via a directory junction) is found instead of re-downloaded.
"""
import argparse
import subprocess
import sys
import traceback
from pathlib import Path

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
DEFAULT_MODEL_ID = "fancyfeast/llama-joycaption-beta-one-hf-llava"
DEFAULT_PROMPT = "Write a descriptive caption for this image in a formal tone."

# bf16 needs roughly 2 bytes per parameter plus activations; 4-bit needs about a
# quarter of that. Used only to decide whether an unquantized fallback is viable.
_BF16_MIN_FREE_MB = 15000


def log(msg: str):
    print(msg, flush=True)


def strip_think(text: str) -> str:
    """Drop a reasoning block (`<think>…</think>`) a thinking model may still emit."""
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.replace("<think>", "").replace("</think>", "").strip()


def _transformers_version() -> str:
    try:
        import transformers
        return transformers.__version__
    except Exception:
        return "unknown"


def _free_vram_mb():
    """Free VRAM in MB, or None when nvidia-smi is absent or unparseable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        for line in out.stdout.splitlines():
            digits = "".join(c for c in line if c.isdigit())
            if digits:
                return int(digits)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _kill_with_parent(proc):
    """Tie a child process to this one, so stopping a caption run (which kills this
    script) also ends the llama.cpp server instead of leaving it holding the GPU.
    Windows job object with KILL_ON_JOB_CLOSE; elsewhere the atexit hook covers it."""
    import atexit
    atexit.register(lambda: proc.poll() is None and proc.kill())
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32

        class _Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", _IoCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE
        job = k32.CreateJobObjectW(None, None)
        info = _Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        handle = k32.OpenProcess(0x0001 | 0x0100, False, proc.pid)  # TERMINATE | SET_QUOTA
        k32.AssignProcessToJobObject(job, handle)
        _kill_with_parent.job = job  # the handle must live as long as this process
    except Exception as e:
        log(f"[Describe] (could not tie llama.cpp to this run: {e})")


def _free_port() -> int:
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def image_data_url(path, longest: int = 1536) -> str:
    """The image as a JPEG data URL, shrunk so its longest side is at most `longest`.
    llama.cpp can't read every format the app accepts (webp), and it caps image
    tokens anyway, so a smaller upload loses nothing."""
    import base64
    import io
    from PIL import Image
    image = Image.open(path).convert("RGB")
    image.thumbnail((longest, longest))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def caption_image(img, args, cast, characters, ask, everyone) -> str:
    """One picture's description, "" when the model gave none. `ask(prompt, max_tokens)`
    returns the raw reply. With --use_boxes the prompt says who is where, and the names in
    the reply are checked (core/named_captions.py)."""
    from core import named_captions
    from core.caption_clean import clean_caption
    who = []
    if args.use_boxes and characters.name_kind(img.name, args.subject) == "Character":
        who = named_captions.who_for(img)
        if not who:
            log(f"[Describe] {img.name} has no boxes, so its names can't be placed.")
    if who:
        # Room for several people; a cut-off reply would lose the last one's name.
        caption, wrong = named_captions.describe(
            lambda prompt: clean_caption(ask(prompt, max(args.max_new_tokens, 512))),
            args.prompt, who, everyone)
    else:
        caption, wrong = clean_caption(ask(characters.describe_prompt_for_image(
            args.prompt, cast, img.name, trigger=args.name, subject=args.subject),
            args.max_new_tokens)), []
    if caption:
        img.with_suffix(args.ext).write_text(caption, encoding="utf-8")
        named_captions.record(img, who, wrong)
        if wrong:
            log(f"[Describe] CHECK {img.name}: {'; '.join(wrong)}.")
    return caption


def everyone_in(args, folder) -> list:
    """Every name in the set, to catch one used for the wrong picture."""
    from core import whos_who
    return whos_who.person_names(whos_who.load(str(folder))) if args.use_boxes else []


def run_gguf(args, todo, cast, characters) -> int:
    """Caption `todo` with a local GGUF through a private llama.cpp server: load the
    model once, then send each image. Writes the same sidecars and log lines as the
    transformers path, so progress and the rest of the chain don't know the difference."""
    import json
    import time
    import urllib.error
    import urllib.request

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    from core.describe_models import gguf_problem, gguf_server_command

    problem = gguf_problem(args.gguf_model, args.gguf_mmproj)
    if problem:
        log(f"[Describe] ERROR: {problem}")
        return 1
    server = Path(args.llama_server)
    if not server.is_file():
        log(f"[Describe] ERROR: the llama.cpp engine is missing: {server}. "
            f"Re-run install.bat to fetch it.")
        return 1

    port = _free_port()
    cmd = gguf_server_command(str(server), args.gguf_model, args.gguf_mmproj, port)
    log(f"[Describe] Loading {Path(args.gguf_model).name} with llama.cpp…")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    server_log = Path(root) / "logs" / "llama_server.log"
    server_log.parent.mkdir(exist_ok=True)
    with open(server_log, "w", encoding="utf-8", errors="replace") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=flags)
    _kill_with_parent(proc)
    base = f"http://127.0.0.1:{port}"

    deadline = time.time() + 300
    while True:
        if proc.poll() is not None:
            log(f"[Describe] ERROR: llama.cpp stopped while loading (exit {proc.returncode}). "
                f"Detail: {server_log}")
            return 1
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    break
        except (urllib.error.URLError, OSError):
            pass
        if time.time() > deadline:
            proc.kill()
            log(f"[Describe] ERROR: llama.cpp did not finish loading in 5 minutes. "
                f"Detail: {server_log}")
            return 1
        time.sleep(1)
    log(f"[Describe] Model ready on llama.cpp. Captioning {len(todo)} image(s)…")

    done = 0
    try:
        think = gguf_thinking(gguf_template(base))
        everyone = everyone_in(args, args.image_folder)
        for img in todo:
            def ask(prompt, max_tokens, img=img):
                body = {
                    "messages": [
                        {"role": "system", "content": "You are a helpful image captioner."},
                        {"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": image_data_url(img)}},
                            {"type": "text", "text": prompt}]},
                    ],
                    # Fast enough that a long caption is affordable; 256 cut long
                    # prose off mid-sentence.
                    "max_tokens": max(max_tokens, 512) + think["extra_tokens"],
                    "temperature": 0.6,
                    "top_p": 0.9,
                    # A hidden reasoning block would eat the token budget before the
                    # caption starts.
                    "chat_template_kwargs": think["kwargs"],
                }
                req = urllib.request.Request(
                    base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=args.max_time + 60) as r:
                    reply = json.loads(r.read().decode("utf-8"))
                return reply["choices"][0]["message"].get("content") or ""

            try:
                caption = caption_image(img, args, cast, characters, ask, everyone)
                if not caption:
                    log(f"[Describe] SKIP {img.name}: no caption produced.")
                    continue
                done += 1
                log(f"[Describe] ({done}/{len(todo)}) {img.name}: {caption[:60]}…")
            except Exception as e:
                log(f"[Describe] ERROR on {img.name}: {e}")
                if proc.poll() is not None:
                    log(f"[Describe] ERROR: llama.cpp stopped. Detail: {server_log}")
                    return 1
    finally:
        if proc.poll() is None:
            proc.kill()
    log(f"[Describe] Done. Wrote {done} caption(s).")
    return 0


def gguf_thinking(template: str) -> dict:
    """How to ask this model for a plain answer, judged by its chat template.

    Qwen-style templates can switch thinking off. Muse Glimmer's can't, and defaults to
    its longest thinking, which eats the token budget before the answer: ask it to think
    briefly and leave room for that.
    """
    if "reasoning_effort" in template and "enable_thinking" not in template:
        return {"kwargs": {"reasoning_effort": "low"}, "extra_tokens": 1024}
    return {"kwargs": {"enable_thinking": False}, "extra_tokens": 0}


def gguf_template(base: str) -> str:
    """The loaded model's chat template, from llama-server."""
    import json
    import urllib.request
    with urllib.request.urlopen(base + "/props", timeout=30) as r:
        return json.loads(r.read().decode("utf-8")).get("chat_template") or ""


def load_cast(folder):
    """The folder's character cast, read before the heavy model loads so a damaged
    cast file fails in seconds with its name, not after a ~17 GB load.

    Returns (cast, "") or (None, problem). The app root is appended to sys.path, not
    prepended, so its packages never shadow a library imported later.
    """
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    from core import characters
    name = Path(characters.path_for(str(folder))).name
    try:
        cast = characters.load(str(folder))
        for image_name in list(cast.assignments):
            characters.explicit_tokens_for_image(cast, image_name)
    except Exception as e:
        return None, f"cannot read the cast file {name}: {e}"
    return cast, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_folder")
    parser.add_argument("--ext", default=".nl", help="sidecar extension to write")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--name", default="",
                        help="trigger word to call the subject by when no character is assigned")
    parser.add_argument("--subject", default="character",
                        help="the LoRA's subject type (character / concept / style); only a "
                             "character's name may name a person")
    parser.add_argument("--cache_dir", default=None, help="model cache directory")
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID,
                        help="Hugging Face repo ID of the describe model")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_time", type=float, default=90.0,
                        help="max seconds to spend generating one caption before moving on")
    parser.add_argument("--no_4bit", action="store_true",
                        help="disable 4-bit quantized loading (use full bf16)")
    parser.add_argument("--use_boxes", action="store_true",
                        help="tell the model who is where, from the set's box layouts")
    parser.add_argument("--redo_file", default="",
                        help="a text file of pictures to describe again, one path per line")
    parser.add_argument("--only_redo", action="store_true",
                        help="describe the pictures in --redo_file and no others")
    parser.add_argument("--gguf_model", default="",
                        help="a local .gguf model; runs through llama.cpp instead of transformers")
    parser.add_argument("--gguf_mmproj", default="", help="the GGUF model's vision (mmproj) file")
    parser.add_argument("--llama_server", default="", help="path to llama-server.exe")
    args = parser.parse_args()

    folder = Path(args.image_folder)
    if not folder.is_dir():
        log(f"[Describe] ERROR: folder not found: {folder}")
        return 1

    images = sorted(
        [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED],
        key=lambda f: f.name.lower(),
    )
    if not images:
        log("[Describe] No images found.")
        return 1

    # Decide which images need captioning before loading the heavy model.
    todo = []
    redo = {Path(p).name for p in Path(args.redo_file).read_text(encoding="utf-8").splitlines()
            } if args.redo_file else set()
    for img in images:
        if args.only_redo and img.name not in redo:
            continue
        sidecar = img.with_suffix(args.ext)
        if sidecar.is_file() and sidecar.read_text(encoding="utf-8").strip() and not (
                args.overwrite or img.name in redo):
            continue
        todo.append(img)

    if not todo:
        log("[Describe] All images already have captions (use overwrite to redo).")
        return 0

    # Named people go into the prompt so the prose uses their names (core/characters.py).
    cast, problem = load_cast(folder)
    if problem:
        log(f"[Describe] ERROR: {problem}")
        return 1
    from core import characters

    # "gguf:local" is the Setup choice, not a repo: never let it reach transformers.
    if args.gguf_model or args.llama_server or args.model_id == "gguf:local":
        return run_gguf(args, todo, cast, characters)

    model_id = args.model_id
    log(f"[Describe] Loading model {model_id}…")
    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except Exception:
        log("[Describe] ERROR importing dependencies:")
        log(traceback.format_exc())
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # cache_dir is only passed when explicitly given. Passing one unconditionally
    # overrides HF_HUB_CACHE / HF_HOME / ~/.cache/huggingface/hub, which made an
    # already-downloaded model (or a junction to one) invisible and triggered a
    # redundant ~17GB download. No flag == Hugging Face looks where it normally does.
    cache_kw = {"cache_dir": args.cache_dir} if args.cache_dir else {}

    free_mb = _free_vram_mb()
    log(f"[Describe] device={device} "
        f"vram_free={'unknown' if free_mb is None else str(free_mb) + 'MB'} "
        f"torch={torch.__version__} transformers={_transformers_version()}")
    log(f"[Describe] cache_dir={args.cache_dir or 'auto (Hugging Face default)'}")

    try:
        processor = AutoProcessor.from_pretrained(model_id, **cache_kw)
        model = None
        loaded_4bit = False
        # The big describe models are ~8B params (~17GB in bf16) — too large to run
        # comfortably on a 16GB GPU, where they spill into shared memory and crawl.
        # Load 4-bit (NF4) so they fit in ~6GB and run fast.
        if device == "cuda" and not args.no_4bit:
            try:
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    # Keep the vision tower + projector in bf16 — quantizing them causes
                    # "self and mat2 must have the same dtype (BFloat16 and Byte)" because
                    # Llava's vision path doesn't dequantize 4-bit weights.
                    # Qwen names its vision tower "visual"; keep that in bf16 too.
                    llm_int8_skip_modules=["vision_tower", "multi_modal_projector",
                                           "visual", "lm_head"],
                )
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    quantization_config=bnb,
                    torch_dtype=torch.bfloat16,
                    device_map={"": 0},
                    **cache_kw,
                )
                loaded_4bit = True
                log("[Describe] Loaded in 4-bit NF4.")
            except Exception:
                log("[Describe] 4-bit load failed:")
                log(traceback.format_exc())
                # Falling through to bf16 silently was the old behaviour, and on a
                # card that can't hold ~17GB it doesn't fail — it spills to shared
                # memory and crawls, which looks identical to a hang. Fail fast.
                if free_mb is not None and free_mb < _BF16_MIN_FREE_MB:
                    log(f"[Describe] ERROR: only {free_mb}MB VRAM free; the "
                        f"unquantized fallback needs ~{_BF16_MIN_FREE_MB}MB and would "
                        f"run unusably slowly. Fix the 4-bit load (is bitsandbytes "
                        f"installed?) or pick a smaller model in Setup.")
                    return 1
        if model is None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, **cache_kw,
            ).to(device)
        model.eval()
    except Exception:
        log(f"[Describe] ERROR loading model {model_id}:")
        log(traceback.format_exc())
        log("[Describe] Full detail is in logs/caption.log.")
        return 1

    log(f"[Describe] Model ready on {device} ({'4-bit' if loaded_4bit else 'bf16'}). "
        f"Captioning {len(todo)} image(s)…")

    # JoyCaption (llava) inserts the image placeholder itself from a plain-text
    # prompt. Qwen-style models need an explicit image part in the message, or the
    # processor finds an image with no slot for it.
    structured = getattr(model.config, "model_type", "") != "llava"

    def convo_for(prompt):
        user = ([{"type": "image"}, {"type": "text", "text": prompt}]
                if structured else prompt)
        convo = [
            {"role": "system", "content": "You are a helpful image captioner."},
            {"role": "user", "content": user},
        ]
        # enable_thinking=False stops Qwen3.5 spending the token budget on a hidden
        # reasoning block; templates without that switch ignore it.
        return processor.apply_chat_template(convo, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    done = 0
    everyone = everyone_in(args, folder)
    for img in todo:
        def ask(prompt, max_tokens, img=img):
            convo_string = convo_for(prompt)
            image = Image.open(img).convert("RGB")
            inputs = processor(text=[convo_string], images=[image], return_tensors="pt").to(device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            with torch.no_grad():
                generate_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.9,
                    max_time=args.max_time,  # hard cap per image so one never stalls the batch
                )[0]
            generate_ids = generate_ids[inputs["input_ids"].shape[1]:]
            return processor.tokenizer.decode(
                generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip()

        try:
            caption = caption_image(img, args, cast, characters, ask, everyone)
            if not caption:
                log(f"[Describe] SKIP {img.name}: no caption produced (hit {args.max_time:.0f}s cap?).")
                continue
            done += 1
            log(f"[Describe] ({done}/{len(todo)}) {img.name}: {caption[:60]}…")
        except Exception as e:
            log(f"[Describe] ERROR on {img.name}: {e}")

    log(f"[Describe] Done. Wrote {done} caption(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
