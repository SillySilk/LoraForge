"""Look at pictures again for nothing but who is who ("Rerun names", "Check the names").

Launched by core/moss_layout_process.MossNamesProcess with {"jobs": [core.whos_who.names_job],
"out": file}. After each picture the out file holds [{"image", "found": {name: box index}}] so
far, so a stopped run keeps what it did. Exit 1 only when the model could not be used.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_boxes_run", Path(__file__).resolve().parent / "moss_layout_set_run.py")
boxes_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(boxes_run)


def look(job: dict, ask) -> dict:
    from PIL import Image
    from core.looks_match import look_hard
    with Image.open(job["image"]) as im:
        image = im.convert("RGB")
    return look_hard(image, {int(i): b for i, b in job["boxes"].items()}, job["solos"], ask,
                     boxes_run._say)


def run(jobs: list, out: Path, ask) -> None:
    done = []
    for n, job in enumerate(jobs, 1):
        found = {}
        try:
            found = look(job, ask)
        except OSError as e:           # one unreadable picture must not end the check
            boxes_run._say(f"[Names] {e}")
        done.append({"image": job["image"], "found": found})
        part = out.with_suffix(".part")
        part.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        part.replace(out)
        boxes_run._say(f"[Names] ({n}/{len(jobs)}) {Path(job['image']).name}: "
                       f"{len(found)} of {len(job['solos'])} found")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--model_id", default="")
    p.add_argument("--cache_dir", default="")
    p.add_argument("--gguf_model", default="")
    p.add_argument("--gguf_mmproj", default="")
    p.add_argument("--llama_server", default="")
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--max_time", type=float, default=120.0)   # per answer
    args = p.parse_args()
    if boxes_run.ROOT not in sys.path:
        sys.path.append(boxes_run.ROOT)
    if not (args.model_id or args.gguf_model):
        boxes_run._say("[Names] ERROR: no describe model set. Pick one in Setup.")
        return 1
    todo = json.loads(Path(args.job).read_text(encoding="utf-8"))
    be = boxes_run._backend_module()
    try:
        backend = be.open_backend(args)
        try:
            run(todo["jobs"], Path(todo["out"]), backend.ask)
        finally:
            backend.close()
    except be.BackendError as e:
        boxes_run._say(f"[Names] ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
