"""Descriptions that know who is where (no Qt).

For a set with box captions the boxes are made first (core/whos_who.py), and each one's
file says who stands where. The describe model is told that, so its prose can use the
right names with several people in the picture; told only the names, it pinned them on the
wrong people. What it wrote is then checked for missing, extra and made-up names.

`<dataset>/.loraforge/described.json` keeps, per picture id, who the description was
written for. When that changes in Who's who the description is redone, unless its caption
was edited by hand since.
"""
import hashlib
import json
import re
from pathlib import Path

from core import whos_who

FILE = Path(".loraforge") / "described.json"
_LABEL = re.compile(r"\b(?:Man|Woman|Boy|Girl|Person|Character|Child)\s?\d+\b")
_NOTES = re.compile(r"\[\s*\d+\s*,\s*\d+\s*,")


def who_for(image) -> list:
    """The people boxed in a picture (whos_who.who_list), [] when it has no boxes."""
    saved = whos_who.read_layout(str(Path(image).parent), whos_who.picture_id(image))
    return (saved or {}).get("who") or []


def names_of(who: list) -> list:
    return list(dict.fromkeys(p["name"] for p in who if p["name"]))


def _about(p: dict) -> str:
    where = p["where"].rstrip(".")
    if p["box"]:
        where = f"{where} {p['box']}".strip()
    looks = p["looks"]
    if p["label"]:
        looks = re.sub(rf"\b{re.escape(p['label'])}\b", "this person", looks)
    who = p["name"] or (p["label"] if p.get("unknown") else "someone unnamed")
    return f"- {who}: {'. '.join(x for x in (where, looks) if x)}"


def prompt(base: str, who: list, wrong: str = "") -> str:
    """The describe prompt with the picture's people in it."""
    names = names_of(who)
    text = (f"{base.strip()}\n\nThe people in this image have been identified, left to "
            "right. Numbers are [left, top, right, bottom], from 0 to 1000 of the image:\n"
            + "\n".join(_about(p) for p in who) + "\n")
    if names:
        text += (f"Refer to {'this person' if len(names) == 1 else 'these people'} by name: "
                 f"{', '.join(names)}. Mention every one of them, and use the positions to "
                 "tell who is who. ")
    unknown = [p["label"] for p in who if p.get("unknown")]
    if unknown:
        text += (f"Nobody knows who {', '.join(unknown)} is: call them that, as in \"an "
                 f"{whos_who.UNKNOWN_MAN}\", and describe them by their appearance. ")
    if any(not p["name"] and not p.get("unknown") for p in who):
        text += ("Describe anyone unnamed by their appearance, and never give them a name, "
                 "a number or a label. ")
    text += ("Use no other names. Where these notes differ from the image, trust the image. "
             "Never mention the notes or the numbers.")
    return f"{text}\nAn earlier try was wrong: {wrong}. Put that right." if wrong else text


def problems(caption: str, who: list, everyone=()) -> list:
    """What is wrong with the names in a description; [] when nothing is. `everyone` is
    every name in the set."""
    said = lambda n: re.search(rf"(?<!\w){re.escape(n)}(?!\w)", caption)
    names = names_of(who)
    out = [f"it never names {n}" for n in names if not said(n)]
    # "Jack" inside "Jack Tripper" is not a second person.
    out += [f"it names {n}, who is not there" for n in everyone
            if n not in names and said(n) and not any(n in m for m in names)]
    if _LABEL.search(caption) and not any(_LABEL.search(n) for n in names):
        out.append("it calls someone by a number")
    if _NOTES.search(caption):
        out.append("it repeats the position numbers")
    return out


def describe(ask, base: str, who: list, everyone=()):
    """(caption, what is still wrong with it). `ask(prompt) -> str`. A reply with the wrong
    names gets one more try, and the better of the two is kept."""
    first = ask(prompt(base, who))
    wrong = problems(first, who, everyone)
    if first and not wrong:
        return first, []
    second = ask(prompt(base, who, "; ".join(wrong)))
    still = problems(second, who, everyone)
    if second and (not first or len(still) < len(wrong)):
        return second, still
    return first, wrong


# ---- what each description was written for -----------------------------------

def load(folder) -> dict:
    p = Path(folder) / FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _save(folder, data: dict) -> None:
    p = Path(folder) / FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(p)


def record(image, who: list, wrong=()) -> None:
    """Note who a picture's new description was written for; [] = nobody was told."""
    folder, pid = str(Path(image).parent), whos_who.picture_id(image)
    data = load(folder)
    if who:
        saved = whos_who.read_layout(folder, pid)
        data[pid] = {"people": saved["people"], "names": names_of(who), "check": list(wrong)}
    elif pid not in data:
        return
    else:
        del data[pid]
    _save(folder, data)


def _hash(image) -> str:
    try:
        return hashlib.sha1(Path(image).with_suffix(".txt").read_bytes()).hexdigest()
    except OSError:
        return ""


def note_captions(folder, images) -> None:
    """Remember the captions just built, so a later edit by hand can be told apart."""
    data = load(folder)
    ours = [(i, whos_who.picture_id(i)) for i in images] if data else []
    ours = [(i, pid) for i, pid in ours if pid in data]
    for image, pid in ours:
        data[pid]["txt"] = _hash(image)
    if ours:
        _save(folder, data)


def forget(folder, pid: str) -> None:
    """Have a picture's description written again on the next run."""
    data = load(folder)
    if pid in data:
        data[pid]["people"] = ""
        _save(folder, data)


def names_told(folder, image, data=None) -> list:
    """The people a picture's description was told about."""
    data = load(folder) if data is None else data
    return data.get(whos_who.picture_id(image), {}).get("names", []) if data else []


def edited_by_hand(image) -> bool:
    """A caption that no longer holds the description it was built from."""
    try:
        said, txt = (" ".join(Path(image).with_suffix(ext).read_text(encoding="utf-8").split())
                     for ext in (".nl", ".txt"))
    except OSError:
        return Path(image).with_suffix(".txt").is_file()
    return bool(txt) and said not in txt


def _nameless(image, subject: str) -> bool:
    """A description written before anyone was boxed, that leaves out somebody who now is.
    One whose caption no longer holds it was edited by hand, and is left alone."""
    from core.characters import name_kind
    if name_kind(Path(image).name, subject) != "Character":
        return False                     # its description is never told who is there
    names = names_of(who_for(image))
    if not names:
        return False
    try:
        said = Path(image).with_suffix(".nl").read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return bool(said) and not edited_by_hand(image) and any(p.startswith("it never names")
                                              for p in problems(said, [{"name": n} for n in names]))


def outdated(folder, subject: str = "character") -> list:
    """Pictures whose people changed since their description was written, or were only boxed
    and named after it."""
    if not folder or not (Path(folder) / whos_who.LAYOUTS).is_dir():
        return []
    data = load(folder)
    marks, out = whos_who.marks(folder), []
    for image in whos_who.pictures(folder):
        entry = data.get(whos_who.picture_id(image))
        if entry is None:
            if _nameless(image, subject):
                out.append(image)
        elif entry["people"] != marks[image] and entry.get("txt") in (None, _hash(image)):
            out.append(image)
    return out


def to_check(folder) -> list:
    """[(picture's file name, what is wrong)] for descriptions whose names need a look."""
    data = load(folder) if folder else {}
    if not data:
        return []
    found = ((i, data.get(whos_who.picture_id(i), {}).get("check"))
             for i in whos_who.pictures(folder))
    return [(Path(i).name, "; ".join(c)) for i, c in found if c]


def work_left(folder) -> bool:
    """Boxes to make, or descriptions to redo because their people changed."""
    return bool(whos_who.layout_jobs(folder) or outdated(folder))
