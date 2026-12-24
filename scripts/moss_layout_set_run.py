"""Box captions for a whole photo set, with the model loaded once.

Launched by core/moss_layout_process.MossLayoutSetProcess with a jobs file: a JSON list
of {"image", "out", "people", "mark"} from core.whos_who.layout_jobs. Never waits for
anyone, so it can run overnight. Each finished picture is saved at once; a rerun does
only what is left. A layout that has no box for a person the user named is not kept:
it would teach their picture under no name.

A picture the model answered about, twice, without usable boxes is reported on a line of
its own (core.moss_cast.NO_BOXES). Exit 1 only when the model could not be used at all;
core.caption_runner judges the set as a whole, so one stuck picture is never a failure.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = str(_HERE.parent)
READ_PROMPT = ("Read the lettering in this crop. Reply with only the exact words you can "
               "clearly make out, or NONE if there are no legible letters. Do not guess.")
MAX_RESTARTS = 5       # model reloads in one run before giving up


def _backend_module():
    spec = importlib.util.spec_from_file_location("_describe_backend", _HERE / "describe_backend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _say(line: str):
    print(line, flush=True)


class Unplaced(Exception):
    """A named person has no box in this layout."""


def picker(people: list, size, strangers=(), others: int = 0):
    """The layout's pick callback, answered from the faces already named."""
    from core.moss_layout import canvas_size
    from core.whos_who import place_people

    def pick(found):
        picks, missing = place_people(found, people, size, canvas_size(*size), strangers,
                                      others)
        if missing:
            raise Unplaced(", ".join(missing))
        return picks
    return pick


def real_text(image, draft: dict, ask) -> dict:
    """Drop text boxes that a second look, not told what to expect, can't read. On small
    photos the find pass reads words that aren't there ("KIMBERLY" on a blank page), and a
    training caption must not claim them. Text that is there always keeps its box."""
    from difflib import SequenceMatcher
    from core.moss_layout import _crop
    plain = lambda t: "".join(c for c in t.lower() if c.isalnum())
    kept = []
    for item in draft["items"]:
        if item["label"] == "text":
            crop = _crop(image, item["bbox"], draft["width"], draft["height"], 0.25)
            said, words = plain(ask(crop, READ_PROMPT, 200)), plain(item["text"])
            same = SequenceMatcher(None, said, words).ratio() >= 0.5 or (
                len(said) >= 3 and (said in words or words in said))
            if not same:
                _say(f"[Layout] left out text a second look couldn't read: {item['text']}")
                continue
        kept.append(item)
    return {**draft, "items": kept}


def draft_for(job: dict, ask):
    """The picture's layout, or None. A second, more careful try follows a failed one."""
    from PIL import Image
    from core.moss_layout import layout_for
    with Image.open(job["image"]) as im:
        image = im.convert("RGB")
    for careful in (False, True):
        try:
            draft = layout_for(image, ask, log=_say, think_find=careful,
                               pick=picker(job["people"], image.size, job.get("strangers", ()),
                                           job.get("others", 0))
                               if job["people"] else None)
        except Unplaced as e:
            _say(f"[Layout] no box found for {e}.")
            draft = None
        if draft is not None and job["people"]:
            said = json.dumps(draft, ensure_ascii=False).lower()
            absent = [p["name"] for p in job["people"] if p["name"].lower() not in said]
            if absent:
                _say(f"[Layout] the layout never names {', '.join(absent)}.")
                draft = None
        if draft is not None:
            draft = real_text(image, draft, ask)
            if draft["items"]:
                return draft
        if not careful:
            _say("[Layout] trying once more, looking it over first…")
    return None


def run(jobs: list, open_backend, failure) -> int:
    """Do every job. `open_backend()` loads the model; `failure` is what it raises."""
    from core.moss_cast import NO_BOXES
    made, restarts, backend = 0, 0, open_backend()
    try:
        for n, job in enumerate(jobs, 1):
            name = Path(job["image"]).name
            draft, answered = None, False
            while True:
                try:
                    draft = draft_for(job, backend.ask)
                    answered = True
                except failure as e:
                    restarts += 1
                    _say(f"[Layout] {e}")
                    if restarts > MAX_RESTARTS:
                        _say("[Boxes] ERROR: the model keeps stopping; giving up.")
                        return made
                    backend.close()
                    _say("[Layout] loading the model again…")
                    backend = open_backend()
                    if restarts % 2:       # the same picture once more, then move on
                        continue
                except Exception as e:     # one unreadable picture must not end the night
                    _say(f"[Layout] {type(e).__name__}: {e}")
                break
            if draft is not None:
                out = Path(job["out"])
                out.parent.mkdir(parents=True, exist_ok=True)
                part = out.with_suffix(".part")
                part.write_text(json.dumps({"image": name, "people": job["mark"],
                                            "draft": draft}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
                part.replace(out)
                made += 1
            _say(f"[Boxes] ({n}/{len(jobs)}) {name}: "
                 + (f"{len(draft['items'])} box(es)" if draft else
                    "no boxes"))
            if draft is None and answered:
                _say(NO_BOXES + job["image"])
    finally:
        backend.close()
    return made


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("--model_id", default="")
    p.add_argument("--cache_dir", default="")
    p.add_argument("--gguf_model", default="")
    p.add_argument("--gguf_mmproj", default="")
    p.add_argument("--llama_server", default="")
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--max_time", type=float, default=300.0)   # per answer
    args = p.parse_args()
    if ROOT not in sys.path:
        sys.path.append(ROOT)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    if not (args.model_id or args.gguf_model):
        _say("[Boxes] ERROR: no describe model set. Pick one in Setup.")
        return 1
    be = _backend_module()
    try:
        made = run(jobs, lambda: be.open_backend(args), be.BackendError)
    except be.BackendError as e:
        _say(f"[Boxes] ERROR: {e}")
        return 1
    _say(f"[Boxes] Done: {made} of {len(jobs)} picture(s) have box captions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
