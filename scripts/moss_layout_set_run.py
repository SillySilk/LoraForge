"""Box captions for a whole photo set, with the model loaded once.

Launched by core/moss_layout_process.MossLayoutSetProcess with a jobs file: a JSON list
of {"image", "out", "people", "mark"} from core.whos_who.layout_jobs. Never waits for
anyone, so it can run overnight. Each finished picture is saved at once; a rerun does
only what is left. A layout that has no box for a person the user named is not kept:
it would teach their picture under no name.

A picture the model answered about, three times, without usable boxes is reported on a line of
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


class Doubtful(Exception):
    """The boxes look like they missed or merged someone; args[0] lists how."""


class Picker:
    """The layout's pick callback, answered from the faces already named. It stops a try
    early when a named person has no box, or with more doubts than `allow` (None = any)."""

    def __init__(self, job: dict, size, allow=None, match=None):
        """`match(boxes, names) -> {name: box number}` tells people apart by their looks."""
        from core.moss_layout import canvas_size
        self.job, self.size, self.allow, self.match = job, size, allow, match
        self.canvas, self.found, self.placed = canvas_size(*size), [], None

    def __call__(self, found):
        from core import whos_who
        others = self.job.get("others", 0)
        self.found = found
        self.placed = whos_who.place(found, self.job["people"], self.size, self.canvas,
                                     self.job.get("strangers", ()), others,
                                     self.job.get("kinds", ()), self.job.get("faceless", ()))
        if self.match and self.placed.missing():
            boxes = whos_who.open_boxes(found, self.placed, self.job.get("ruled_out", ()),
                                        self.size, self.canvas)
            seen = {p["name"] for p in self.job["people"] if p["face"]}
            self.placed = whos_who.claim(self.placed, self.match(
                boxes, [n for n in self.placed.missing() if n not in seen]))
            self.placed = whos_who.last_one(found, self.placed, others)
        if self.placed.missing():
            raise Unplaced(", ".join(self.placed.missing()))
        doubts = whos_who.box_doubts(found, self.placed, self.canvas, others)
        if self.allow is not None and len(doubts) > self.allow:
            raise Doubtful(doubts)
        return self.placed.picks()

    def who(self, draft: dict) -> list:
        from core.whos_who import who_list
        return who_list(self.found, self.placed, self.canvas, draft) if self.placed else []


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
    """(the picture's layout, who is where), or (None, the people boxed, none of them
    named, when who is who is what it failed on). A try that loses a named person
    is never kept, and gets two more. One that seems to have missed or merged somebody gets a second try, and
    the first way is only used after all when the second does no better."""
    from PIL import Image
    from core.moss_layout import layout_for
    from core.whos_who import face_hint
    with Image.open(job["image"]) as im:
        image = im.convert("RGB")
    seen = []          # the people boxed by the last try that couldn't tell who is who

    def by_looks(boxes, names):
        from core.looks_match import look_hard, match
        people = {n: job.get("solos", {}).get(n, []) for n in names}
        got = match(image, boxes, people, ask, _say)
        if len(boxes) < 2 or not any(people[n] for n in names if n not in got):
            return got
        return look_hard(image, boxes, people, ask, _say)     # slower, so only when it's needed

    def attempt(wrong, allow, think=True):
        """(draft, who, what went wrong, whether it was only a doubt)"""
        pick = Picker(job, image.size, allow, by_looks)
        try:
            draft = layout_for(image, ask, log=_say, think_find=think, pick=pick,
                               hint=face_hint(job["people"], job.get("strangers", ()),
                                              image.size, wrong))
        except Unplaced as e:
            seen[:] = unnamed(pick) or seen
            _say(f"[Layout] no box found for {e}.")
            return None, [], [f"no box was found for one of the people ({e})"], False
        except Doubtful as e:
            _say(f"[Layout] these boxes look wrong: {'; '.join(e.args[0])}.")
            return None, [], e.args[0], True
        if draft is not None:
            said = json.dumps(draft, ensure_ascii=False).lower()
            absent = [p["name"] for p in job["people"] if p["name"].lower() not in said]
            if absent:
                _say(f"[Layout] the layout never names {', '.join(absent)}.")
                draft = None
        if draft is not None:
            draft = real_text(image, draft, ask)
        if not draft or not draft["items"]:
            return None, [], [], False
        return draft, pick.who(draft), [], False

    draft, who, wrong, doubt = attempt((), 0)
    if draft is None:
        _say("[Layout] trying once more…")
        draft, who, _wrong, _doubt = attempt(wrong, len(wrong) if doubt else None)
    if draft is None and doubt:
        _say("[Layout] that was no better; keeping the first way.")
        draft, who, _wrong, _doubt = attempt((), None)
    elif draft is None:
        # The look-over's own notes can lead the model astray; ask for the boxes directly.
        _say("[Layout] trying a last time, without looking it over first…")
        draft, who, _wrong, _doubt = attempt((), None, think=False)
    return draft, who if draft is not None else list(seen)


def unnamed(pick: Picker) -> list:
    """The people a failed try boxed, for Who's who to ask about; [] when it boxed fewer
    than are known to be there."""
    from core.whos_who import who_list
    if len(pick.found) < len(pick.job["people"]):
        return []
    return who_list(pick.found, pick.placed, pick.canvas, {"summary": {"caption": ""}})


def run(jobs: list, open_backend, failure) -> int:
    """Do every job. `open_backend()` loads the model; `failure` is what it raises."""
    from core.moss_cast import NO_BOXES
    made, restarts, backend = 0, 0, open_backend()
    try:
        for n, job in enumerate(jobs, 1):
            name = Path(job["image"]).name
            draft, who, answered = None, [], False
            while True:
                try:
                    draft, who = draft_for(job, backend.ask)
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
            out = Path(job["out"])
            # Boxes nobody could name are kept for Who's who to ask about, but never in place
            # of a whole layout made earlier.
            if draft is not None or (who and not out.is_file()):
                out.parent.mkdir(parents=True, exist_ok=True)
                part = out.with_suffix(".part")
                part.write_text(json.dumps({"image": name, "people": job["mark"], "who": who,
                                            "draft": draft}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
                part.replace(out)
                made += draft is not None
            _say(f"[Boxes] ({n}/{len(jobs)}) {name}: "
                 + (f"{len(draft['items'])} box(es)" if draft else
                    f"no boxes; {len(who)} people to name in Who's who" if who else "no boxes"))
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
