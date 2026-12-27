"""Who is who in a whole photo set, and the box captions made from it (no Qt).

The user names each person in a few photos; core.face_match compares every other face
with those. `<dataset>/.loraforge/whos_who.json` keeps the people, the faces found and
the user's answers. `<dataset>/.loraforge/layouts/<picture id>.json` keeps one MOSS
layout draft per picture. Both go by a picture id taken from the file's bytes, so
renaming pictures or copying them to another folder loses nothing.

File names in the app's own pattern (Jack-Janet_001_Character.png) count as the user's word
for who is in a picture: solo pictures teach the faces, and a group picture's faces are
matched against the people its name lists first. A strong likeness to somebody the name
leaves out still counts: file names miss people in the background.

A face nobody named and no likeness settles stays unnamed: never guessed. Someone the file
name lists whose face can't be read (a drawing, a turned head) is looked for among the boxes
by how they look in their solo pictures (core.looks_match).
"""
import base64
import functools
import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from core.dataset_manager import SUPPORTED_EXTENSIONS

FILE = Path(".loraforge") / "whos_who.json"
LAYOUTS = Path(".loraforge") / "layouts"
NOBODY = ""            # the user says: not one of the named people
UNKNOWN_MAN, UNKNOWN_WOMAN = "unknown man", "unknown woman"
UNKNOWNS = (UNKNOWN_MAN, UNKNOWN_WOMAN)     # the same, and captions call them this
_MORE = ("", "another ", "a third ", "a fourth ", "a fifth ")

# Measured 2026-12-24 on two real photo sets: different people never passed 0.21, the
# same person sits around 0.5.
SAME = 0.32            # at least this alike to be named without asking
STRANGER = 0.22        # under this for everyone named: someone else
MARGIN = 0.10          # and ahead of the next most alike person by this much
_BEST_REFS = 3         # likeness = mean of the closest few named photos of that person

SAME_BOX = 0.5         # two boxes sharing this much are the same person's
SWALLOWED = 0.6        # a box holding this much of someone else's is too big

_SOLOS = 4             # solo pictures offered per person for a comparison by looks
_SEEDS_TO_JUDGE = 3    # a solo picture's face is checked against this many others or more

YOU, FROM_FILE, MATCHED, UNSURE, STRANGE = "you", "file", "matched", "unsure", "stranger"


@functools.lru_cache(maxsize=8192)
def _id_of(path: str, size: int, mtime: int) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:20]


def picture_id(path) -> str:
    st = Path(path).stat()
    return _id_of(str(path), st.st_size, st.st_mtime_ns)


def pictures(folder: str) -> list:
    d = Path(folder) if folder else None
    if d is None or not d.is_dir():
        return []
    return sorted(str(p) for p in d.iterdir()
                  if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def names_in_file(path) -> dict:
    """{"people": [...], "others": how many the name calls unknown}, or None when the file
    name doesn't say (core.naming)."""
    from core.naming import parse_name
    parsed = parse_name(Path(path).stem)
    if not parsed or parsed["category"] != "Character":
        return None
    people = [n for n in parsed["subjects"] if not n.lower().startswith("unknown")]
    return {"people": people, "others": len(parsed["subjects"]) - len(people)}


def unknown_names() -> list:
    """Everything number_unknowns can call somebody, the longest first."""
    return [more + kind for more in ("one more ", *reversed(_MORE)) for kind in UNKNOWNS]


def number_unknowns(kinds: list) -> list:
    """What each unknown goes by, so two in one picture never share a name:
    "unknown man", "another unknown man", ... "" stays ""."""
    seen, out = {}, []
    for kind in kinds:
        n = seen[kind] = seen.get(kind, -1) + 1
        out.append("" if not kind else
                   (_MORE[n] if n < len(_MORE) else "one more ") + kind)
    return out


# ---- the saved answers -------------------------------------------------------

def load(folder: str) -> dict:
    empty = {"version": 1, "people": [], "pictures": {}}
    p = Path(folder) / FILE if folder else None
    if p is None or not p.is_file():
        return empty
    return {**empty, **json.loads(p.read_text(encoding="utf-8"))}


def save(folder: str, data: dict) -> None:
    if not folder:
        return
    p = Path(folder) / FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    part.replace(p)


def pack_signature(sig) -> str:
    return base64.b64encode(sig.astype("<f4").tobytes()).decode("ascii")


def _signature(text: str):
    import numpy as np
    return np.frombuffer(base64.b64decode(text), dtype="<f4")


def scan(folder: str, finder, tick=None, stop=lambda: False) -> dict:
    """Find the faces in every picture not looked at yet, forget pictures that are gone,
    add the people the file names list, and save. `tick(done, total, path)` follows along.
    Stopped early, what was found so far is kept."""
    from PIL import Image
    data, seen = load(folder), {}
    images = pictures(folder)
    for n, image in enumerate(images, 1):
        if stop():
            save(folder, data)
            return data
        pid = picture_id(image)
        if pid not in data["pictures"]:
            with Image.open(image) as im:
                data["pictures"][pid] = picture_entry(im.size, finder.faces(im))
        entry = data["pictures"][pid]
        entry["file"] = names_in_file(image)
        seen[pid] = entry
        if tick:
            tick(n, len(images), image)
    data["pictures"] = seen
    add_people_from_files(folder, data)
    add_unseen(folder, data)
    save(folder, data)
    return data


def add_unseen(folder: str, data: dict) -> None:
    """Offer the people the box step found that no face was seen for (turned away, cut off
    by the edge) for naming. Answers already given are kept."""
    for pid, pic in data["pictures"].items():
        kept = [u for u in pic.get("unseen", ()) if u["name"] is not None]
        w, h = pic["size"]
        for p in who_found(folder, pid):
            if p["name"] or p["face"] or not p["box"]:
                continue
            box = [round(v * s / 1000, 1) for v, s in zip(p["box"], (w, h, w, h))]
            if all(box_overlap(box, u["box"]) < SAME_BOX for u in kept):
                kept.append({"box": box, "name": None})
        pic["unseen"] = kept


def add_people_from_files(folder: str, data: dict) -> None:
    from core import characters
    about = {c.token: c.description for c in characters.load(folder).roster}
    known = set(person_names(data)) | set(data.get("removed", ())) | set(UNKNOWNS)
    for pic in data["pictures"].values():
        for name in (pic.get("file") or {}).get("people", ()):
            if name not in known:
                known.add(name)
                data["people"].append({"name": name, "description": about.get(name, "")})


def picture_entry(size, faces) -> dict:
    """A scanned picture's record. `name` None = not answered; `whole` names the one
    person in a picture with no usable face."""
    return {"size": list(size), "whole": None, "faces": [
        {"box": [round(v, 1) for v in f.box], "sig": pack_signature(f.signature), "name": None}
        for f in faces]}


def person_names(data: dict) -> list:
    return [p["name"] for p in data["people"]]


def rename_person(data: dict, old: str, new: str) -> None:
    for p in data["people"]:
        if p["name"] == old:
            p["name"] = new
    for pic in data["pictures"].values():
        if pic.get("file"):
            pic["file"]["people"] = [new if n == old else n for n in pic["file"]["people"]]
        if pic.get("whole") == old:
            pic["whole"] = new
        for f in pic["faces"] + pic.get("unseen", []):
            if f["name"] == old:
                f["name"] = new


def remove_person(data: dict, name: str) -> None:
    """Forget someone; faces that were named as them go back to unanswered."""
    data["people"] = [p for p in data["people"] if p["name"] != name]
    data.setdefault("removed", []).append(name)      # its file name must not bring it back
    for pic in data["pictures"].values():
        if pic.get("whole") == name:
            pic["whole"] = None
        for f in pic["faces"] + pic.get("unseen", []):
            if f["name"] == name:
                f["name"] = None


# ---- matching ----------------------------------------------------------------

@dataclass(frozen=True)
class Answer:
    name: str      # "" = nobody named
    how: str       # YOU | MATCHED | UNSURE | STRANGE
    kind: str = ""     # one of UNKNOWNS, when that is what the user called them


def _listed(pic: dict, known: set):
    """The named people a picture's file name lists, or None when it doesn't say."""
    said = pic.get("file")
    return [n for n in said["people"] if n in known] if said else None


def _named_faces(data: dict, known: set) -> dict:
    """{name: [signatures]} to compare against: faces the user named, and the one face in
    pictures whose file names one person. A solo face unlike that person's others is left
    out (a mislabelled file, or somebody in the background)."""
    import numpy as np
    sure, seeds = {}, {}
    for pic in data["pictures"].values():
        listed = _listed(pic, known)
        for f in pic["faces"]:
            if f["name"] in known:
                sure.setdefault(f["name"], []).append(_signature(f["sig"]))
            elif (f["name"] is None and listed and len(listed) == 1
                  and not pic["file"]["others"] and len(pic["faces"]) == 1):
                seeds.setdefault(listed[0], []).append(_signature(f["sig"]))
    out = {}
    for name in set(sure) | set(seeds):
        group = np.stack(sure.get(name, []) + seeds.get(name, []))
        keep = np.ones(len(group), bool)
        if len(group) > _SEEDS_TO_JUDGE:
            alike = group @ group.T
            np.fill_diagonal(alike, np.nan)
            keep = np.nanmedian(alike, axis=1) >= STRANGER
            keep[:len(sure.get(name, []))] = True       # the user's word stands
        if keep.any():
            out[name] = group[keep]
    return out


def resolve(data: dict) -> dict:
    """{picture id: [Answer for each face]}. The user's answers stand; every other face
    is compared with the named ones."""
    import itertools
    import numpy as np
    known = set(person_names(data))
    refs = _named_faces(data, known)
    like = lambda name, sig: float(np.sort(refs[name] @ sig)[-_BEST_REFS:].mean())
    out = {}
    for pid, pic in data["pictures"].items():
        faces, listed = pic["faces"], _listed(pic, known)
        answers = [Answer("", UNSURE) if f["name"] is None else
                   Answer(f["name"] if f["name"] in known else "", YOU,
                          f["name"] if f["name"] in UNKNOWNS else "") for f in faces]
        taken = {a.name for a in answers if a.name}
        open_ = [i for i, f in enumerate(faces) if f["name"] is None]
        names = [n for n in (refs if listed is None else listed) if n in refs and n not in taken]
        table = {(i, n): like(n, _signature(faces[i]["sig"])) for i in open_ for n in refs}
        # First the people listed, where a weaker likeness is enough (the name says they
        # are there), then anybody.
        for pool, enough in ((names, SAME if listed is None else STRANGER), (list(refs), SAME)):
            for i, n in sorted(((i, n) for i in open_ for n in pool), key=table.get,
                               reverse=True):
                if answers[i].how != UNSURE or n in taken or table[i, n] < enough:
                    continue
                rivals = [table[i, m] for m in pool if m != n]
                if not rivals or table[i, n] - max(rivals) >= MARGIN:
                    taken.add(n)
                    solo = listed == [n] and len(faces) == 1
                    answers[i] = Answer(n, FROM_FILE if solo else MATCHED)
        absent = [n for n in listed or () if n not in taken]
        spare = [i for i in open_ if answers[i].how == UNSURE]
        if len(absent) == 1 and len(spare) == 1 and not pic["file"]["others"] \
                and len(faces) == len(listed) and len(listed) > 1:
            # Everyone the file name lists but one is placed, and one face is left.
            answers[spare[0]] = Answer(absent[0], MATCHED)
            taken.add(absent[0])
        # Faces the file name doesn't account for are asked about: it may just be short a name.
        extra = listed is not None and sum(answers[i].how == UNSURE for i in open_) \
            > pic["file"]["others"]
        for i in open_:
            if answers[i].how != UNSURE:
                continue
            best = max((v for (j, _n), v in table.items() if j == i), default=0.0)
            if listed is not None and set(listed) <= taken and not extra:
                answers[i] = Answer("", STRANGE)      # everyone listed is accounted for
            elif listed is None and refs and set(refs) == known and best < STRANGER and len(faces) > 1:
                # A lone face in someone's own set is asked about, not written off.
                answers[i] = Answer("", STRANGE)
        out[pid] = answers
    return out


def people_in(data: dict, pid: str, answers: dict) -> list:
    """[{"name", "description", "face"}] for the named people in one picture; `face` is
    None when only a word (the user's, or the file name's) says they are there. Someone the
    user named without a face also has a "spot", the box they were found in."""
    pic = data["pictures"].get(pid)
    if not pic:
        return []
    about = {p["name"]: p.get("description", "") for p in data["people"]}
    out = [{"name": a.name, "description": about.get(a.name, ""), "face": f["box"]}
           for f, a in zip(pic["faces"], answers.get(pid, ())) if a.name]
    for u in pic.get("unseen", ()):
        if u["name"] in about and u["name"] not in {p["name"] for p in out}:
            out.append({"name": u["name"], "description": about[u["name"]], "face": None,
                        "spot": u["box"]})
    unseen = [pic["whole"]] if pic.get("whole") else (_listed(pic, set(about)) or []) \
        if pic.get("whole") is None else []
    have = {p["name"] for p in out}
    return out + [{"name": n, "description": about[n], "face": None}
                  for n in unseen if n in about and n not in have]


def strangers_in(data: dict, pid: str, answers: dict) -> list:
    """[{"box", "face", "kind", "said"}] for the people in a picture nobody named: `kind` is
    one of UNKNOWNS or "", `said` whether the user ruled out everyone named."""
    pic = data["pictures"].get(pid) or {}
    return [{"box": f["box"], "face": True, "kind": a.kind, "said": a.how == YOU}
            for f, a in zip(pic.get("faces", ()), answers.get(pid, ())) if not a.name] + [
        {"box": u["box"], "face": False, "kind": u["name"] if u["name"] in UNKNOWNS else "",
         "said": True} for u in pic.get("unseen", ())
        if u["name"] == NOBODY or u["name"] in UNKNOWNS] + [
        {"box": [0, 0, *pic["size"]], "face": False, "kind": pic["whole"], "said": True}
        for _ in (1,) if pic.get("whole") in UNKNOWNS]


def picture_mark(people: list, strangers: list) -> str:
    """Changes whenever a picture's boxes and description would call somebody else something
    else. Pictures without a man or woman picked as unknown keep the mark they always had."""
    kinds = [{"box": s["box"], "kind": s["kind"]} for s in strangers if s["kind"]]
    return fingerprint(people + kinds)


def solo_pictures(folder: str, data: dict) -> dict:
    """{name: [paths]} of pictures that show one named person and nobody else, spread over
    the set, to compare a boxed person with."""
    known, out = set(person_names(data)), {}
    for image in pictures(folder):
        pid = picture_id(image)
        pic = data["pictures"].get(pid)
        if not pic or len(pic["faces"]) > 1 or len(who_found(folder, pid)) > 1:
            continue
        said = pic["faces"][0]["name"] if pic["faces"] else pic.get("whole")
        listed = _listed(pic, known) or []
        if said is None and len(listed) == 1 and not pic["file"]["others"]:
            said = listed[0]
        if said in known:
            out.setdefault(said, []).append(image)
    return {n: found[::max(1, len(found) // _SOLOS)][:_SOLOS] for n, found in out.items()}


def needs_user(data: dict, pid: str, answers: dict) -> bool:
    """True when nothing settles a face, or a picture has no face and nobody listed."""
    pic = data["pictures"][pid]
    if pic["faces"]:
        return any(a.how == UNSURE for a in answers[pid])
    return pic.get("whole") is None and not (pic.get("file") or {}).get("people")


# ---- which character box is whose --------------------------------------------

def _share(inner, outer) -> float:
    """How much of `inner` lies within `outer`, 0 to 1."""
    w = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return w * h / area if area > 0 else 0.0


def box_overlap(a, b) -> float:
    """The shared part of two boxes over all they cover together, 0 to 1."""
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    both = _share(a, b) * area(a)
    return both / (area(a) + area(b) - both) if both else 0.0


def _holds(box, face) -> bool:
    x, y = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


@dataclass(frozen=True)
class Placed:
    """Whose box is whose. People are counted first, then the strangers' faces."""
    owner: dict        # index -> the number of their box
    faces: list        # each one's face in canvas pixels, None when none was seen
    people: list
    kinds: tuple = ()          # what each stranger was called, "" when nothing
    looks: frozenset = frozenset()     # people matched by how they look, not by face

    def picks(self) -> dict:
        out = {n: _pick(self.people[i]) for i, n in self.owner.items() if i < len(self.people)}
        for (i, n), name in zip(self._called(), number_unknowns(
                [self.kinds[i - len(self.people)] for i, _n in self._called()])):
            out[n] = {"abbr": "", "name": name, "description": "", "unknown": True}
        return out

    def _called(self) -> list:
        first = len(self.people)
        return [(i, n) for i, n in sorted(self.owner.items())
                if i >= first and i - first < len(self.kinds) and self.kinds[i - first]]

    def missing(self) -> list:
        return [p["name"] for i, p in enumerate(self.people) if i not in self.owner]


def place(found: list, people: list, size, canvas, strangers=(), others: int = 0,
          kinds=(), faceless=()) -> Placed:
    """Match faces to the layout's character boxes. `found` is moss_cast.found_list
    (boxes in canvas pixels), `size` the picture's own size, `strangers` the face boxes of
    people nobody named, `others` how many unnamed people the file name mentions. `kinds`
    says what the user called each stranger; `faceless` is [{"box", "kind"}] for the ones
    the user ruled out without a face."""
    sx, sy = canvas[0] / size[0], canvas[1] / size[1]
    scaled = lambda b: None if b is None else [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
    faces = [scaled(f) for f in [p["face"] for p in people] + list(strangers)]
    pairs, spots = [], []
    for f in found:
        box = f.get("bbox")
        if not box:
            continue
        w, h = box[2] - box[0], box[3] - box[1]
        for i, face in enumerate(faces):
            if face is not None and _holds(box, face):
                # Overlapping boxes: the owner's face sits near the middle of the top.
                cx, cy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
                pairs.append((abs((cx - box[0]) / w - 0.5) + (cy - box[1]) / h, i, f["n"]))
        for i, p in enumerate(people):
            alike = box_overlap(scaled(p["spot"]), box) if p.get("spot") else 0
            if alike >= SAME_BOX:
                spots.append((-alike, i, f["n"]))
    owner = {}
    for _cost, i, n in sorted(pairs) + sorted(spots):
        if i not in owner and n not in owner.values():
            owner[i] = n
    placed = called(found, Placed(owner, faces, people, tuple(kinds)), faceless, size, canvas)
    return last_one(found, placed, others)


def last_one(found: list, placed: Placed, others: int) -> Placed:
    """One person without a face and one box without a face: they are each other's (a turned
    head, a panel), unless it could be a stranger the file name mentions."""
    strangers = len(placed.faces) - len(placed.people)
    left = [i for i in range(len(placed.people)) if i not in placed.owner]
    free = [f for f in found if f["n"] not in placed.owner.values()]
    if len(left) == 1 and len(free) == 1 and others <= strangers and (
            placed.faces[left[0]] is None or not free[0].get("bbox")):
        return replace(placed, owner={**placed.owner, left[0]: free[0]["n"]})
    return placed


def called(found: list, placed: Placed, spots: list, size, canvas) -> Placed:
    """`placed`, with the people the user ruled out without a face given the boxes they were
    found in. `spots` is [{"box", "kind"}]."""
    sx, sy = canvas[0] / size[0], canvas[1] / size[1]
    owner, faces, kinds = dict(placed.owner), list(placed.faces), list(placed.kinds)
    kinds += [""] * (len(faces) - len(placed.people) - len(kinds))
    for s in spots:
        b = s["box"]
        box = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        near = sorted((-box_overlap(box, f["bbox"]), f["n"]) for f in found
                      if f.get("bbox") and f["n"] not in owner.values())
        if near and -near[0][0] >= SAME_BOX:
            owner[len(faces)] = near[0][1]
            faces.append(None)
            kinds.append(s["kind"])
    return replace(placed, owner=owner, faces=faces, kinds=tuple(kinds))


def open_boxes(found: list, placed: Placed, ruled_out, size, canvas) -> dict:
    """{box number: box in the picture's own pixels} a missing person could still be in: not
    a named person's, nor one the user said is somebody else (`ruled_out`, their face or
    body boxes)."""
    fx, fy = size[0] / canvas[0], size[1] / canvas[1]
    named = {n for i, n in placed.owner.items() if i < len(placed.people)}
    out = {}
    for f in found:
        if not f.get("bbox") or f["n"] in named:
            continue
        x1, y1, x2, y2 = f["bbox"]
        box = [x1 * fx, y1 * fy, x2 * fx, y2 * fy]
        faces = [r["box"] for r in ruled_out if r["face"]]
        bodies = [r["box"] for r in ruled_out if not r["face"]]
        if any(_holds(box, r) for r in faces) or any(box_overlap(box, r) >= SAME_BOX for r in bodies):
            continue
        out[f["n"]] = box
    return out


def claim(placed: Placed, claims: dict) -> Placed:
    """`placed` with {name: box number} settled by looks. A face in such a box that nothing
    had put a name to is that person's, so it stops counting as a stranger's."""
    first = len(placed.people)
    owner, faces = dict(placed.owner), list(placed.faces)
    kinds, gone, matched = list(placed.kinds), set(), set(placed.looks)
    kinds += [""] * (len(faces) - first - len(kinds))
    for i, p in enumerate(placed.people):
        n = claims.get(p["name"])
        if n is None or i in owner:
            continue
        for j in [j for j, m in owner.items() if m == n and j >= first]:
            faces[i] = faces[j]
            gone.add(j)
            del owner[j]
        owner[i] = n
        matched.add(p["name"])
    keep = [j for j in range(len(faces)) if j not in gone]
    return replace(placed, owner={k: owner[j] for k, j in enumerate(keep) if j in owner},
                   faces=[faces[j] for j in keep], looks=frozenset(matched),
                   kinds=tuple(kinds[j - first] for j in keep if j >= first))


def place_people(found: list, people: list, size, canvas, strangers=(), others: int = 0):
    """({n: pick}, [names with no box]); see place()."""
    placed = place(found, people, size, canvas, strangers, others)
    return placed.picks(), placed.missing()


def box_doubts(found: list, placed: Placed, canvas, others: int = 0) -> list:
    """Signs that the boxes missed or merged someone, in words for another try. None of
    them is proof (a face may be a photo on the wall), so none may fail a picture."""
    boxes = {f["n"]: f["bbox"] for f in found if f.get("bbox")}
    if len(boxes) < len(found):
        return []            # panels and collages carry no plain boxes to judge
    out = []
    spot = lambda b: str([round(v * 1000 / s) for v, s in zip(b, tuple(canvas) * 2)])
    for i in range(len(placed.people), len(placed.faces)):
        if i not in placed.owner:
            out.append(f"the person whose face is at {spot(placed.faces[i])} has no box of "
                       f"their own")
    for i, n in placed.owner.items():
        for m, box in boxes.items():
            if m != n and placed.faces[i] and _holds(box, placed.faces[i]) \
                    and _share(boxes[n], box) >= SWALLOWED:
                out.append(f"the box {spot(box)} also takes in most of another person, whose "
                           f"face is at {spot(placed.faces[i])}: box only the one it is for")
    strangers = len(placed.faces) - len(placed.people)
    known = len(placed.people) + max(others, strangers)
    if len(found) < known and not out:
        out.append(f"only {len(found)} of at least {known} people were boxed")
    return out


def face_hint(people: list, strangers, size, wrong=()) -> str:
    """Where faces were detected, for the prompts that look for people."""
    w, h = size
    faces = sorted([p["face"] for p in people if p["face"]] + list(strangers))
    lines = []
    if faces:
        at = "; ".join(str([round(v * 1000 / s) for v, s in zip(f, (w, h, w, h))]) for f in faces)
        lines.append(f"Faces were detected at {at} ([x1, y1, x2, y2], 0 to 1000). Each belongs "
                     "to a character who needs their own box around their whole visible body, "
                     "unless it is only a picture or a statue.")
    lines.append("Call each person by one plain word plus a number, such as Woman1 or Man1, "
                 "never by a name.")
    lines.append("Also box every person whose face can't be seen: turned away, blurred in the "
                 "background, or cut off by the edge. No box may take in most of a second person.")
    if wrong:
        lines.append(f"An earlier try was wrong: {'; '.join(wrong)}. Put that right.")
    return "\n".join(lines)


def who_list(found: list, placed: Placed, canvas, draft: dict) -> list:
    """Everyone boxed, left to right, as the layout's file keeps them for the describe step:
    {"name" ("" = nobody named), "label" (what the boxes call them), "face" (one was seen),
    "box" (0 to 1000), "where", "looks"}."""
    from core.moss_layout import placement
    picks, seen = placed.picks(), {n for i, n in placed.owner.items() if placed.faces[i]}
    unknown = {n for n, p in picks.items() if p.get("unknown")}
    lines = draft["summary"]["caption"].split("\n")[1:]
    out = []
    for f in sorted(found, key=lambda f: (f["bbox"][0] + f["bbox"][2]) if f.get("bbox") else 0):
        name, box = picks[f["n"]]["name"] if f["n"] in picks else "", f.get("bbox")
        called = name or f["name"]
        if f["n"] in unknown:
            name = ""
        looks = next((l for l in lines
                      if re.match(rf"(?:an? |the )?{re.escape(called)}(?!\w)", l, re.I)), "")
        if name:
            looks = looks[len(name):].lstrip(" ,:")
        out.append({"name": name, "label": "" if name else called, "face": f["n"] in seen,
                    "unknown": f["n"] in unknown, "looks_match": name in placed.looks,
                    "box": [round(v * 1000 / s) for v, s in zip(box, canvas * 2)] if box else None,
                    "where": placement(box, *canvas) if box else "", "looks": looks})
    return out


def _pick(person: dict) -> dict:
    # No initials: in training captions a person goes by the name the LoRA learns.
    return {"abbr": "", "name": person["name"], "description": person["description"]}


# ---- layouts on disk ---------------------------------------------------------

def fingerprint(people: list) -> str:
    return hashlib.sha1(json.dumps(people, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def layout_path(folder: str, pid: str) -> Path:
    return Path(folder) / LAYOUTS / f"{pid}.json"


def read_layout(folder: str, pid: str):
    """{"draft", "people", "who"} or None."""
    try:
        d = json.loads(layout_path(folder, pid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and isinstance(d.get("draft"), dict) else None


def raw_layout(folder: str, pid: str) -> dict:
    try:
        d = json.loads(layout_path(folder, pid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def who_found(folder: str, pid: str) -> list:
    """The people boxed in a picture, also when its layout was given up on because nobody
    could tell who was who: the user can."""
    return raw_layout(folder, pid).get("who") or []


def who_or_draft(folder: str, pid: str) -> bool:
    """Is there anything to look at for this picture?"""
    d = raw_layout(folder, pid)
    return bool(d.get("who") or d.get("draft"))


def is_checked(folder: str, pid: str) -> bool:
    return bool(raw_layout(folder, pid).get("checked"))


def set_checked(folder: str, pid: str, yes: bool) -> None:
    """Remember that the user looked at a picture's boxes. New boxes start unchecked."""
    d = raw_layout(folder, pid)
    if d:
        d["checked"] = yes
        write_layout(folder, pid, d)


def redo_boxes(folder: str, pid: str) -> None:
    """Have the next run make a picture's boxes again."""
    d = raw_layout(folder, pid)
    if d:
        d.update(people="", checked=False, edited=False)
        write_layout(folder, pid, d)


def write_layout(folder: str, pid: str, d: dict) -> None:
    out = layout_path(folder, pid)
    part = out.with_suffix(".part")
    part.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(out)


def name_box(data: dict, pid: str, box: list, name) -> None:
    """The user says who is in a box (0 to 1000). Their face is named when the box has one of
    its own, else the box itself is. A name moves here from wherever else it was."""
    pic = data["pictures"][pid]
    w, h = pic["size"]
    mine = [round(v * s / 1000, 1) for v, s in zip(box, (w, h, w, h))]
    if name and name not in UNKNOWNS:
        for f in pic["faces"] + pic.get("unseen", []):
            if f["name"] == name:
                f["name"] = None
    pic["unseen"] = [u for u in pic.get("unseen", ()) if box_overlap(u["box"], mine) < SAME_BOX]
    face = _face_in(pic, mine)
    if face:
        face["name"] = name
    else:
        pic["unseen"].append({"box": mine, "name": name})


def _face_in(pic: dict, box):
    """The face a box belongs to: the one nearest its top middle, None when it holds none."""
    held = [f for f in pic["faces"] if _holds(box, f["box"])]
    return min(held, default=None, key=lambda f: abs(
        (f["box"][0] + f["box"][2] - box[0] - box[2]) / 2) / (box[2] - box[0])
        + (f["box"][1] - box[1]) / (box[3] - box[1]))


def box_answers(data: dict, pid: str, who: list) -> list:
    """Who each boxed person is now, None when nobody knows: the user's answer, else the
    name their box was made with, unless the user has since put that name elsewhere."""
    pic = data["pictures"][pid]
    w, h = pic["size"]
    said = []
    for p in who:
        name = None
        if p["box"]:
            mine = [v * s / 1000 for v, s in zip(p["box"], (w, h, w, h))]
            face = _face_in(pic, mine)
            name = face["name"] if face else next(
                (u["name"] for u in pic.get("unseen", ()) if box_overlap(u["box"], mine) >= SAME_BOX),
                None)
        said.append(name)
    return [s if s is not None else p["name"] if p["name"] and p["name"] not in said else None
            for s, p in zip(said, who)]


def box_state(folder: str, data: dict, answers: dict, pid: str) -> str:
    """How a picture's box caption stands: "none", "asked" (boxed, but nobody could tell who
    is who), "old" (the next run makes it again), "edited" (the user's own), "renamed" (the
    user's own, but Who's who has changed since) or "ok"."""
    raw = raw_layout(folder, pid)
    if not isinstance(raw.get("draft"), dict):
        return "asked" if raw.get("who") else "none"
    mark = picture_mark(people_in(data, pid, answers), strangers_in(data, pid, answers))
    if raw.get("edited"):
        return "edited" if raw.get("made_for") == mark else "renamed"
    return "ok" if raw.get("people") == mark and "who" in raw else "old"


def marks(folder: str) -> dict:
    """{picture: fingerprint of the people known to be in it now}. Boxes the user edited say
    for themselves who is there."""
    data = load(folder)
    answers = resolve(data)
    own = {}
    for i in pictures(folder):
        raw = raw_layout(folder, picture_id(i))
        if raw.get("edited"):
            own[i] = raw["people"]
    return {i: own[i] if i in own else picture_mark(
        people_in(data, picture_id(i), answers),
        strangers_in(data, picture_id(i), answers)) for i in pictures(folder)}


def layout_jobs(folder: str, redo: bool = False, only=None) -> list:
    """What the box step still has to do: pictures with no layout, one made before
    its people were (re)named, or one that doesn't say who is where. `redo` = every picture.
    Boxes the user edited are never on the list. `only` = just these pictures."""
    data = load(folder)
    answers = resolve(data)
    jobs, solos = [], None
    for image in pictures(folder):
        pid = picture_id(image)
        if raw_layout(folder, pid).get("edited") or (only is not None and image not in only):
            continue
        people = people_in(data, pid, answers)
        strangers = strangers_in(data, pid, answers)
        mark = picture_mark(people, strangers)
        done = None if redo else read_layout(folder, pid)
        if done is None or done.get("people") != mark or "who" not in done:
            unseen = [p["name"] for p in people if not p["face"]]
            if unseen and solos is None:
                solos = solo_pictures(folder, data)
            jobs.append({"image": image, "out": str(layout_path(folder, pid)),
                         "people": people, "mark": mark,
                         "strangers": [s["box"] for s in strangers if s["face"]],
                         "kinds": [s["kind"] for s in strangers if s["face"]],
                         "faceless": [s for s in strangers if not s["face"]],
                         "ruled_out": [s for s in strangers if s["said"]],
                         "solos": {n: [i for i in solos.get(n, ()) if i != image]
                                   for n in unseen},
                         "others": (data["pictures"].get(pid, {}).get("file") or {})
                         .get("others", 0)})
    return jobs


def names_job(folder: str, image: str) -> dict:
    """What "Rerun names" has to settle in one boxed picture: {"boxes": {index in its `who`:
    box in pixels}, "solos": {name: [paths]}}. A name that came from a face or from the user
    is settled; one that was only matched by looks is looked at again."""
    data = load(folder)
    return _names_job(folder, data, resolve(data), solo_pictures(folder, data), image)


def names_jobs(folder: str) -> list:
    """names_job for every picture of the set with something to settle."""
    data = load(folder)
    answers, solos = resolve(data), solo_pictures(folder, data)
    jobs = (_names_job(folder, data, answers, solos, i) for i in pictures(folder))
    return [j for j in jobs if j["boxes"] and any(j["solos"].values())]


def _names_job(folder: str, data: dict, answers: dict, solos: dict, image: str) -> dict:
    pid = picture_id(image)
    raw, pic = raw_layout(folder, pid), data["pictures"].get(pid)
    who = [p for p in raw.get("who") or [] if p["box"]]
    if not pic or raw.get("edited"):
        return {"boxes": {}, "solos": {}}
    said = box_answers(data, pid, [{**p, "name": ""} for p in who])
    held = [s if s is not None else p["name"] if p["name"] and not p.get("looks_match")
            and p["name"] not in said else None for s, p in zip(said, who)]
    w, h = pic["size"]
    boxes = {i: [v * s / 1000 for v, s in zip(p["box"], (w, h, w, h))]
             for i, p in enumerate(who) if held[i] is None}
    left = [p["name"] for p in people_in(data, pid, answers) if p["name"] not in held]
    return {"image": image, "boxes": boxes if left else {},
            "solos": {n: [i for i in solos.get(n, ()) if i != image] for n in left}}


def names_found(folder: str, found: dict) -> dict:
    """{picture: {box index: name}} of what "Check the names" found, less what the set
    already says."""
    data, out = load(folder), {}
    for image, names in found.items():
        pid = picture_id(image)
        now = box_answers(data, pid, [p for p in who_found(folder, pid) if p["box"]])
        new = {i: n for i, n in names.items() if now[i] != n}
        if new:
            out[image] = new
    return out


def keep_names(folder: str, found: dict) -> None:
    """Take names_found's names as the user's own."""
    data = load(folder)
    for image, names in found.items():
        pid = picture_id(image)
        who = [p for p in who_found(folder, pid) if p["box"]]
        for i, name in names.items():
            name_box(data, pid, who[i]["box"], name)
    save(folder, data)


def summary(data: dict, answers: dict = None) -> dict:
    """Counts for the screens: pictures looked at, people named, and what needs the user."""
    answers = resolve(data) if answers is None else answers
    return {"pictures": len(data["pictures"]),
            "named": sum(len(people_in(data, pid, answers)) for pid in data["pictures"]),
            "unsure": sum(needs_user(data, pid, answers) for pid in data["pictures"])}


def problem(folder: str, subject: str = "character") -> str:
    """Why box captions can't run on this set yet, or ""."""
    if (subject or "character").lower() not in ("character", "person", "face"):
        return ""
    data = load(folder)
    new = sum(picture_id(p) not in data["pictures"] for p in pictures(folder))
    if data["pictures"] and new:
        return (f"{new} picture(s) are new since Who's who last looked. Open Who's who on "
                f"Home so it can check them.")
    if not summary(data)["named"]:
        return ("Box captions are on, but nobody is named yet. Open Who's who on Home and "
                "name each person in a few photos, or switch box captions off there.")
    return ""
