"""Describe-model registry and cache resolution.

Pure module — Qt and settings are imported lazily inside `read_describe_defaults`,
so the rules below are unit-testable without a display.

Why this exists: the old code passed an explicit `cache_dir` to every
`from_pretrained` call, which overrides HF_HOME / HF_HUB_CACHE / the default
~/.cache/huggingface/hub. A user who already held the model in the standard hub
cache (including via a directory junction) was invisible to LoRA Forge, which
then tried to re-download ~17GB. `resolve_cache_dir` returning None is the fix:
no cache_dir argument at all means Hugging Face looks where it normally does.
"""
from pathlib import Path

# Sentinel index for the "Custom (Hugging Face repo ID)" combo entry.
CUSTOM_INDEX = -1

# (label, repo_id, min_vram_gb, quantizable)
# min_vram_gb is the floor for the model's PREFERRED load mode (4-bit where
# quantizable, bf16 otherwise). It drives a warning, never a hard block.
DESCRIBE_MODELS = [
    ("JoyCaption Beta One 8B — best quality (8GB+ VRAM)",
     "fancyfeast/llama-joycaption-beta-one-hf-llava", 8, True),
    ("Qwen3.5 4B — faster, lighter (6GB+ VRAM)",
     "Qwen/Qwen3.5-4B", 6, True),
    ("Qwen3.5 2B — smallest, quickest (4GB+ VRAM)",
     "Qwen/Qwen3.5-2B", 4, True),
    ("Local GGUF file via llama.cpp — e.g. Qwen3.5 9B, fast (8GB+ VRAM)",
     "gguf:local", 8, False),
]

DEFAULT_MODEL_ID = DESCRIBE_MODELS[0][1]

# The describe choice that runs a local .gguf file through llama.cpp instead of
# Hugging Face transformers. Its files come from Setup, not from a download.
GGUF_REPO_ID = "gguf:local"

# How MOSS learns lettering (2026-12-10 visible-text test, 21 names): describe the
# letters themselves, not just that something "is written" (that phrasing produced
# no text at all), quote the words exactly, and keep their case (capitals fixed the
# hard names). Captions taught this way are what make text promptable later.
# No double quotes inside: the instruction travels as a command-line argument.
TEXT_RULE = (
    "If there is any visible text (a title, sign, label, caption, logo, speech bubble "
    "or writing on clothing), quote every word exactly in double quotation marks with "
    "its original capitalisation, and describe the lettering itself: its size, weight "
    "(bold, regular, thin), typeface style (serif, sans-serif, script, handwritten, "
    "pixel), colour, any outline, stroke, shadow or glow, what it is printed on, and "
    "exactly where it sits in the image, such as centred across the top or in the lower "
    "left corner. Text on several lines is quoted line by line.")

# (key, label, instruction). The instruction is what the describe model is asked;
# FORMAT_RULE is added to every one, and a character's name is added after that
# (core.characters.describe_prompt_for_image).
DESCRIBE_STYLES = [
    ("moss", "Long natural language — MOSS-Image and other LLM-encoder models",
     "Write a long, detailed descriptive caption for this image as one paragraph of "
     "plain prose. Describe the subject first (appearance, hair, clothing, pose and "
     "expression), then the setting, background, lighting, colours, camera angle and "
     "art style. " + TEXT_RULE + " Describe only what is visible."),
    ("formal", "Detailed prose — the classic JoyCaption caption",
     "Write a descriptive caption for this image in a formal tone."),
    ("short", "Short natural language — one or two sentences (SDXL, Flux)",
     "Write a short descriptive caption for this image in one or two plain sentences: "
     "the subject, what they are doing, and the setting. Quote any visible text exactly "
     "in double quotation marks and say where it is."),
]
# MOSS-Image is what gets trained most; its Qwen text encoder wants long prose.
DEFAULT_STYLE = "moss"

# General chat models wrap a caption in headings and notes; ask them not to.
# core.caption_clean strips whatever gets through anyway.
FORMAT_RULE = ("Reply with the caption only: no title, heading, label, markdown, "
               "preface or closing note.")


def describe_instruction(style: str) -> str:
    """The full describe instruction for a style key; an unknown key gets the default."""
    by_key = {k: p for k, _label, p in DESCRIBE_STYLES}
    return f"{by_key.get(style, by_key[DEFAULT_STYLE])} {FORMAT_RULE}"


def gguf_problem(model_path: str, mmproj_path: str) -> str:
    """"" when both GGUF files are set and exist, else a plain message naming the gap."""
    for label, path in (("GGUF model file", model_path), ("vision (mmproj) file", mmproj_path)):
        p = (path or "").strip()
        if not p:
            return f"The {label} is not set. Pick it on the Setup tab."
        if not Path(p).is_file():
            return f"The {label} is missing: {p}"
        if Path(p).suffix.lower() != ".gguf":
            return f"The {label} is not a .gguf file: {p}"
    return ""


def find_mmproj(model_path: str) -> str:
    """The vision file sitting next to a GGUF model (mmproj*.gguf), or "".
    Vision files are published beside the model, so this fills the second picker."""
    try:
        folder = Path(model_path).parent
        hits = sorted(folder.glob("mmproj*.gguf"))
    except OSError:
        return ""
    return str(hits[0]) if hits else ""


def llama_server_path() -> Path:
    """Where install.bat puts the llama.cpp server."""
    from core.paths import app_root
    return app_root() / "llama_cpp" / "llama-server.exe"


# The list of a GGUF's tensors sits near its start, after the tokenizer (Qwen 4's is 11 MB in).
_GGUF_HEADER_BYTES = 64 * 1024 * 1024
_WORD_TABLE = "per_layer_token_embd"


def has_word_table(model_path: str) -> bool:
    """True for models with a per-layer word table (Qwen 4): gigabytes that are only
    looked up, never computed with, so they belong in normal memory."""
    with open(model_path, "rb") as f:
        return _WORD_TABLE.encode() in f.read(_GGUF_HEADER_BYTES)


def gguf_server_command(server: str, model: str, mmproj: str, port: int,
                        at_once: int = 1) -> list:
    """The llama-server command for one describe model and its vision file. `at_once` = how
    many questions it answers together, each with the same room."""
    cmd = [server, "-m", model, "--mmproj", mmproj, "-ngl", "99", "-c", str(8192 * at_once),
           "-np", str(at_once),
           "--host", "127.0.0.1", "--port", str(port), "--no-webui"]
    if has_word_table(model):
        # Table in normal memory, read from the file as needed; the rest on the card.
        cmd += ["--override-tensor", f"{_WORD_TABLE}=CPU", "--load-mode", "mmap",
                "--lazy-mode", "on"]
    return cmd


def valid_repo_id(repo_id: str) -> bool:
    """A Hugging Face repo ID is 'org/name' with no whitespace."""
    rid = (repo_id or "").strip()
    return "/" in rid and not any(c.isspace() for c in rid)


def entry_for_repo(repo_id: str):
    """The DESCRIBE_MODELS row for this repo, or None when it's a custom ID."""
    for entry in DESCRIBE_MODELS:
        if entry[1] == repo_id:
            return entry
    return None


def resolve_model_id(index: int, custom_id: str) -> str:
    """Repo ID for a saved (index, custom) pair.

    Falls back to the first curated entry when the index is out of range or the
    custom ID is malformed — a bad saved value must never wedge captioning.
    """
    if index == CUSTOM_INDEX:
        return custom_id.strip() if valid_repo_id(custom_id) else DEFAULT_MODEL_ID
    if 0 <= index < len(DESCRIBE_MODELS):
        return DESCRIBE_MODELS[index][1]
    return DEFAULT_MODEL_ID


# Weight file extensions. A snapshot without one of these is not loadable no
# matter what else it contains.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pth", ".gguf")


def _revision_is_loadable(rev_dir: Path) -> bool:
    """True when a snapshot revision holds a config AND real, non-empty weights.

    "Any file present" is far too weak a test. An aborted download leaves the
    full cache skeleton behind — refs/main pointing at a valid revision whose
    snapshot holds nothing but a stray 195-byte processor_config.json. Treating
    that as "already downloaded" is exactly how a run reaches from_pretrained and
    dies there, which is the "won't initialize" symptom this module exists to fix.
    Symlinks are followed (is_file/stat), so Linux blob-linked caches work too.
    """
    try:
        files = [f for f in rev_dir.rglob("*") if f.is_file()]
    except OSError:
        return False
    if not any(f.name == "config.json" for f in files):
        return False
    for f in files:
        if f.suffix.lower() in _WEIGHT_SUFFIXES:
            try:
                if f.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


def has_model_snapshot(cache_dir, repo_id: str) -> bool:
    """True when `cache_dir` already holds a loadable snapshot for `repo_id`.

    Repo-specific on purpose: a folder holding a DIFFERENT model must not be
    reused, or switching models would silently load the wrong weights.
    """
    snapshots = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return False
    try:
        return any(_revision_is_loadable(rev)
                   for rev in snapshots.iterdir() if rev.is_dir())
    except OSError:
        return False


def resolve_cache_dir(explicit: str, legacy_dir, repo_id: str):
    """Which cache_dir to pass to from_pretrained, or None to let HF decide.

    1. An explicit Setup override wins.
    2. An existing joycaption_model folder in the app folder holding THIS model is reused, so
       upgrading users don't re-download what they already have.
    3. Otherwise None — HF_HOME / HF_HUB_CACHE / ~/.cache/huggingface/hub apply.
    """
    explicit = (explicit or "").strip()
    if explicit:
        return explicit
    if has_model_snapshot(legacy_dir, repo_id):
        return str(legacy_dir)
    return None


def legacy_cache_dir() -> Path:
    """The pre-2.9 app-local model folder."""
    from core.paths import app_root
    return app_root() / "joycaption_model"


def hf_default_cache_dir() -> Path:
    """Where Hugging Face itself would cache, honouring HF_HUB_CACHE / HF_HOME."""
    import os
    hub = os.environ.get("HF_HUB_CACHE")
    if hub:
        return Path(hub)
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def model_is_present(repo_id: str, explicit: str = "") -> bool:
    """True when this model is already downloaded wherever it would be loaded from."""
    if repo_id == GGUF_REPO_ID:
        from core.settings import AppSettings
        s = AppSettings()
        return not gguf_problem(s.get("describe_gguf_model"), s.get("describe_gguf_mmproj"))
    explicit = (explicit or "").strip()
    if explicit:
        return has_model_snapshot(Path(explicit), repo_id)
    return (has_model_snapshot(legacy_cache_dir(), repo_id)
            or has_model_snapshot(hf_default_cache_dir(), repo_id))


def read_describe_defaults(settings=None):
    """(repo_id, cache_dir_or_None, label) from saved settings."""
    from core.settings import AppSettings
    s = settings or AppSettings()
    repo_id = resolve_model_id(
        s.get("describe_model_index"), s.get("describe_model_custom_id"))
    cache_dir = resolve_cache_dir(
        s.get("describe_cache_dir"), legacy_cache_dir(), repo_id)
    entry = entry_for_repo(repo_id)
    label = entry[0] if entry else repo_id
    if repo_id == GGUF_REPO_ID:
        model = (s.get("describe_gguf_model") or "").strip()
        label = f"{Path(model).stem} (GGUF) — llama.cpp" if model else label
    return repo_id, cache_dir, label
