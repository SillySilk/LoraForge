"""Thin client for Forge / AUTOMATIC1111 's REST API (deliver a LoRA, test-render it).

Stdlib only (urllib + shutil). Forge must be started with `--api`. The QThread worker that
drives test-render lives in core/forge_worker.py; these are the pure pieces.
"""
import base64
import hashlib
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_NEGATIVE = "lowres, worst quality, low quality, jpeg artifacts, watermark, signature"


def _get(api_url: str, path: str, timeout: float = 5.0):
    req = urllib.request.Request(api_url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(api_url: str, path: str, body: dict, timeout: float = 300.0):
    req = urllib.request.Request(
        api_url.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ping(api_url: str, timeout: float = 5.0) -> bool:
    """True if Forge's API is reachable (and --api is enabled)."""
    try:
        data = _get(api_url, "/sdapi/v1/sd-models", timeout=timeout)
        return isinstance(data, list)
    except (urllib.error.URLError, ValueError, OSError):
        return False


def deliver_lora(src_safetensors: str, dest_dir: str, api_url: str = None,
                 dest_name: str = None) -> str:
    """Copy the trained LoRA into Forge's models/Lora dir; refresh Forge if api_url given.

    `dest_name` renames the copy (used to suffix the trigger word so end users can
    read it off the filename). Returns the destination path. Raises on copy failure.
    """
    src = Path(src_safetensors)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / (dest_name or src.name)
    shutil.copy2(src, out)
    if api_url:
        try:
            _post(api_url, "/sdapi/v1/refresh-loras", {}, timeout=30.0)
        except (urllib.error.URLError, ValueError, OSError):
            pass  # file is delivered; refresh is best-effort
    return str(out)


def build_test_payload(lora_name: str, trigger: str, prompt: str, weight: float = 1.0,
                       steps: int = 24, cfg_scale: float = 5.0, width: int = 1024,
                       height: int = 1024, sampler_name: str = "Euler a",
                       negative_prompt: str = DEFAULT_NEGATIVE) -> dict:
    """A txt2img payload that leads with the trigger and references the LoRA."""
    trig = (trigger or "").strip()
    base = prompt.strip()
    if trig and not base.lower().startswith(trig.lower()):
        base = f"{trig}, {base}" if base else trig
    full = f"{base} <lora:{lora_name}:{weight}>".strip()
    return {
        "prompt": full,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "width": width,
        "height": height,
        "sampler_name": sampler_name,
        "batch_size": 1,
        "n_iter": 1,
    }


def txt2img(api_url: str, payload: dict, timeout: float = 300.0):
    """Run a txt2img call; return a list of decoded PNG bytes."""
    data = _post(api_url, "/sdapi/v1/txt2img", payload, timeout=timeout)
    return [base64.b64decode(b.split(",", 1)[-1]) for b in data.get("images", [])]


def _http_detail(e) -> str:
    try:
        return json.loads(e.read().decode("utf-8")).get("detail") or str(e)
    except Exception:
        return str(e)


MAX_SCENE_NAME = 120  # the MOSS Layout extension refuses a longer name


def scene_file_name(stem: str) -> str:
    """A picture's name as the extension will accept it: no trailing dot, 120 characters at
    most. A shortened name ends in a short code, so two long names can't share one scene."""
    name = stem.strip().rstrip(". ")
    if len(name) <= MAX_SCENE_NAME:
        return name
    code = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
    return f"{name[:MAX_SCENE_NAME - 9].rstrip('. ')}_{code}"


def scene_path(stem: str, set_name: str = "") -> str:
    """Where a picture's layout is saved in the extension. A set has its own folder, since
    two sets can hold pictures of one name."""
    return "/".join(["LoRA Forge", *([scene_file_name(set_name)] if set_name else []),
                     scene_file_name(stem)])


def read_layout(api_url: str, path: str):
    """(the layout saved at a scene_path, "") or (None, a message for the user)."""
    import urllib.parse
    try:
        data = _get(api_url, "/moss_layout/scenes/file?path=" + urllib.parse.quote(path))
        return json.loads(data["content"]), ""
    except urllib.error.HTTPError as e:
        if e.code == 404 and "exist" in _http_detail(e):
            return None, "This picture hasn't been sent to MOSS Layout yet, so there is nothing to bring back."
        return None, _cast_error(api_url, e)
    except (urllib.error.URLError, OSError):
        return None, f"Forge isn't reachable at {api_url}. Start Forge, then try again."
    except (ValueError, KeyError, TypeError):
        return None, "The layout saved in Forge can't be read."


def send_layout(api_url: str, draft: dict, scene_name: str, image_data_url: str = "",
                keep_lora: bool = False, keep_characters: bool = False,
                set_name: str = "") -> str:
    """Put a MOSS Layout draft into the MOSS Layout tab of a running Forge.

    Saves it under JSONscenes/LoRA Forge/ through the extension's scene route, then
    asks the open tab to load it (the extension's inbox). "" on success, else a
    message for the user. Never starts Forge.

    keep_lora / keep_characters leave what the tab already has loaded in place. An older
    extension would ignore them and replace everything, so it is asked first."""
    try:
        if keep_lora or keep_characters:
            _get(api_url, "/moss_layout/inbox/options")
        saved = _post(api_url, "/moss_layout/scenes/save",
                      {"path": scene_path(scene_name, set_name),
                       "content": json.dumps(draft, indent=2, ensure_ascii=False),
                       "overwrite": True}, timeout=30.0)
        _post(api_url, "/moss_layout/inbox",
              {"scene": saved["path"], "image": image_data_url,
               "keep_lora": keep_lora, "keep_characters": keep_characters}, timeout=30.0)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ("Forge's MOSS Layout extension is missing or out of date. "
                    "Update it, then restart Forge.")
        return f"Forge refused the layout: {_http_detail(e)}"
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return f"Forge isn't reachable at {api_url}. Start Forge, then Send again."
    return ""


def _cast_error(api_url: str, e) -> str:
    if isinstance(e, urllib.error.HTTPError):
        if e.code == 404:
            return ("Forge's MOSS Layout extension is missing or out of date. "
                    "Update it, then restart Forge.")
        return f"Forge refused: {_http_detail(e)}"
    return f"Forge isn't reachable at {api_url}. Start Forge to pick characters."


def list_cast_files(api_url: str):
    """(the MOSS Layout extension's cast file names, "") or ([], a message for the user)."""
    try:
        return [str(n) for n in _get(api_url, "/moss_layout/characters/files")["files"]], ""
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
        return [], _cast_error(api_url, e)


def read_cast_file(api_url: str, name: str):
    """(the characters of one cast file as abbr/name/description, "") or ([], a message).
    Characters without initials or a name are skipped: a layout can't refer to them."""
    import urllib.parse
    try:
        data = _get(api_url, "/moss_layout/characters/file?name=" + urllib.parse.quote(name))
        chars = data["characters"]
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
        return [], _cast_error(api_url, e)
    return [{"abbr": str(c["abbr"]).strip(), "name": str(c["name"]).strip(),
             "description": str(c.get("description") or "").strip()}
            for c in chars if isinstance(c, dict) and str(c.get("abbr") or "").strip()
            and str(c.get("name") or "").strip()], ""
