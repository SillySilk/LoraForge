"""Box captions the user changed in Forge's MOSS Layout editor, brought back (no Qt).

LoRA Forge sends a picture's layout to the extension, which saves it as a scene; the user
edits it there and presses Save JSON. What comes back replaces the picture's draft and is
marked as the user's own: the box step leaves it alone from then on, until its boxes are
asked for again (whos_who.redo_boxes).
"""
import hashlib
import json
import re

from core import whos_who as ww
from core.moss_layout import placement, validate_draft

_SAME_THING = 0.3      # two boxes of one kind sharing this much are one box, moved
_SHAPE_SLACK = 0.02    # the canvas may differ from the picture's shape by this much


def tidy(draft: dict) -> dict:
    """The draft as the extension would write it, so saving it unchanged is no change."""
    s = draft["summary"]
    summary = {"caption": s["caption"].strip()}
    if s.get("meta"):
        summary["meta"] = [m.strip() for m in s["meta"] if m.strip()]
    summary["canvas"] = s.get("canvas", "single")
    items = []
    for item in draft["items"]:
        out = {"label": item["label"], "caption": item["caption"].strip(),
               "bbox": [round(v) for v in item["bbox"]]}
        if item.get("text"):
            out["text"] = item["text"]
        if item.get("tags"):
            out["tags"] = list(item["tags"])
        items.append(out)
    return {**draft, "summary": summary, "items": items}


def problem(new: dict, old: dict) -> str:
    """Why a layout that came back can't be used for this picture, or ""."""
    why = validate_draft(new)
    if why:
        return why
    was, now = old["width"] / old["height"], new["width"] / new["height"]
    if abs(now / was - 1) > _SHAPE_SLACK:
        return (f"its canvas is {new['width']}x{new['height']}, which isn't this picture's "
                f"shape ({old['width']}x{old['height']})")
    return ""


def title(item: dict) -> str:
    """A few words that say which box this is."""
    said = item.get("text") or item["caption"]
    return said if len(said) <= 40 else said[:39].rstrip() + "…"


def _shares(item: dict, draft: dict) -> list:
    x1, y1, x2, y2 = item["bbox"]
    return [x1 / draft["width"], y1 / draft["height"], x2 / draft["width"], y2 / draft["height"]]


def _pairs(old: dict, new: dict) -> list:
    """[(old index, new index)] of the boxes that are the same thing in both."""
    scored = []
    for i, a in enumerate(old["items"]):
        for j, b in enumerate(new["items"]):
            if a["label"] == b["label"]:
                same = ww.box_overlap(_shares(a, old), _shares(b, new))
                alike = (a["caption"] == b["caption"]) + (a.get("text") == b.get("text") is not None)
                if alike or same >= _SAME_THING:
                    scored.append((-(alike + same), i, j))
    out, left, right = [], set(), set()
    for _score, i, j in sorted(scored):
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            out.append((i, j))
    return out


def changes(old: dict, new: dict) -> list:
    """What differs between two layouts, a line each; [] when nothing does."""
    old, new = tidy(old), tidy(new)
    out = []
    for key, name in (("caption", "Main caption"), ("meta", "Style words"),
                      ("canvas", "Kind of picture")):
        if old["summary"].get(key) != new["summary"].get(key):
            out.append(f"{name} changed")
    pairs = _pairs(old, new)
    for i, j in sorted(pairs):
        a, b = old["items"][i], new["items"][j]
        what = []
        if any(abs(x - y) > 0.002 for x, y in zip(_shares(a, old), _shares(b, new))):
            what.append("moved")
        what += [word for key, word in (("caption", "new caption"), ("text", "new words"),
                                        ("tags", "new keywords")) if a.get(key) != b.get(key)]
        if what:
            out.append(f"{title(b)}: {', '.join(what)}")
    gone, added = {i for i, _ in pairs}, {j for _, j in pairs}
    out += [f"Removed: {title(a)}" for i, a in enumerate(old["items"]) if i not in gone]
    out += [f"Added: {title(b)}" for j, b in enumerate(new["items"]) if j not in added]
    return out


def who_from(draft: dict, names: list, before: list) -> list:
    """Who is where in an edited layout. A box whose caption opens with a name the set knows
    is that person's; the rest keep what `before` said about the box they overlap. Panels and
    collages carry no character boxes, so their people stay as they were."""
    boxes = [i for i in draft["items"] if i["label"] == "character"]
    if not boxes and draft["summary"].get("canvas", "single") != "single":
        return before
    lines = draft["summary"]["caption"].split("\n")[1:]
    starts = lambda text, name: re.match(rf"(?:an? |the )?{re.escape(name)}(?!\w)", text, re.I)
    known = sorted(names, key=len, reverse=True)
    out = []
    for item in sorted(boxes, key=lambda i: i["bbox"][0] + i["bbox"][2]):
        box = [round(v * 1000) for v in _shares(item, draft)]
        old = max((p for p in before if p["box"]), default=None,
                  key=lambda p: ww.box_overlap(p["box"], box))
        if old and ww.box_overlap(old["box"], box) < _SAME_THING:
            old = None
        name = next((n for n in known if starts(item["caption"], n)), "")
        label, unknown = "", False
        if not name:
            stranger = next((k for k in ww.unknown_names() if starts(item["caption"], k)), "")
            label = stranger or (old["label"] if old else "") or "Person"
            unknown = bool(stranger)
        called = name or label
        looks = next((l for l in lines if starts(l, called)), "")
        if name:
            looks = looks[len(name):].lstrip(" ,:")
        out.append({"name": name, "label": label, "face": bool(old and old["face"]),
                    "unknown": unknown, "looks_match": False, "box": box,
                    "where": placement(item["bbox"], draft["width"], draft["height"]),
                    "looks": looks})
    return out


def save(folder: str, pid: str, new: dict, names: list, made_for: str) -> bool:
    """Keep an edited layout. True when who is where changed, so the picture's description
    is due again. `made_for` is the picture's mark in Who's who now, to notice later that a
    name was changed there afterwards."""
    layout = ww.raw_layout(folder, pid)
    before = layout.get("who") or []
    who = who_from(new, names, before)
    place = lambda people: [(p["name"] or p["label"], p["box"]) for p in people]
    moved = place(who) != place(before)
    if moved:
        # A mark of its own: named_captions sees that the description was written for others.
        code = json.dumps(place(who), ensure_ascii=False)
        layout["people"] = "edited-" + hashlib.sha1(code.encode("utf-8")).hexdigest()[:12]
    layout.update(draft=tidy(new), who=who, edited=True, checked=True, made_for=made_for)
    ww.write_layout(folder, pid, layout)
    return moved
