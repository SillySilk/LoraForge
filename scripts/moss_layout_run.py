"""Turn one image into a MOSS Layout draft and write it as JSON.

Launched by core/moss_layout_process.py in the app's venv. Exit 0 with the file
written, or 1 with the reason logged and no file. Flags match core/joycaption.py.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = str(_HERE.parent)


def _backend_module():
    spec = importlib.util.spec_from_file_location("_describe_backend", _HERE / "describe_backend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Stopped(Exception):
    """The user stopped the layout at Who's who."""


def _who_is_who(out: str):
    """The layout's pick callback: hand the found characters to the app and wait for its
    answer on stdin (core.moss_cast.WHO_IS_WHO), so the model stays loaded meanwhile."""
    from core.moss_cast import STOP, WHO_IS_WHO

    def pick(found):
        path = Path(out + ".cast.json")
        path.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
        print(WHO_IS_WHO + str(path), flush=True)
        raw = sys.stdin.readline()
        line = raw.strip()
        if not raw or line == STOP:     # no input at all: the app is gone
            raise _Stopped()
        try:
            picks = json.loads(line) if line else {}
        except ValueError:
            print("[Layout] could not read the Who's who answer; everyone is Unknown.", flush=True)
            picks = {}
        return {int(n): p for n, p in picks.items()} if isinstance(picks, dict) else {}
    return pick


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--out", required=True)
    p.add_argument("--omit", default="", help="comma-separated leave-out options (core.moss_layout.OMIT_KEYS)")
    p.add_argument("--model_id", default="")
    p.add_argument("--cache_dir", default="")
    p.add_argument("--gguf_model", default="")
    p.add_argument("--gguf_mmproj", default="")
    p.add_argument("--llama_server", default="")
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--think_find", action="store_true", help="have the model note what is there before placing boxes")
    p.add_argument("--recheck", default="", help="a layout JSON whose text is found and read again")
    p.add_argument("--canvas", default="auto", choices=("auto", "single", "multi_panel", "collage"),
                   help="what kind of picture; auto asks the model first")
    p.add_argument("--max_time", type=float, default=300.0)  # per answer; quality over speed
    args = p.parse_args()

    if ROOT not in sys.path:
        sys.path.append(ROOT)
    from core.moss_layout import layout_for, recheck_text
    from PIL import Image

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"[Layout] ERROR: image not found: {image_path}", flush=True)
        return 1
    if not (args.model_id or args.gguf_model):
        print("[Layout] ERROR: no describe model set. Pick one in Setup.", flush=True)
        return 1
    image = Image.open(image_path).convert("RGB")

    be = _backend_module()
    try:
        backend = be.open_backend(args)
    except be.BackendError as e:
        print(f"[Layout] ERROR: {e}", flush=True)
        return 1
    try:
        omit = {k for k in args.omit.split(",") if k.strip()}
        log = lambda m: print(m, flush=True)
        if args.recheck:
            current = json.loads(Path(args.recheck).read_text(encoding="utf-8"))
            draft = recheck_text(image, current, backend.ask, omit=omit, log=log)
        else:
            draft = layout_for(image, backend.ask, canvas=args.canvas, omit=omit, log=log,
                               think_find=args.think_find, pick=_who_is_who(args.out),
                               at_once=backend.at_once)
    except be.BackendError as e:
        print(f"[Layout] ERROR: {e}", flush=True)
        return 1
    except _Stopped:
        print("[Layout] stopped at Who's who.", flush=True)
        return 1
    finally:
        backend.close()
    if draft is None:
        return 1
    Path(args.out).write_text(json.dumps(draft, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[Layout] Done. {len(draft['items'])} box(es), canvas "
          f"{draft['width']}x{draft['height']}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
