"""MOSS Layout drafts for multi-panel comic pages and collages (pure; no Qt).

Shaped like the extension's own templates (JSONscenes/Templates): one box per panel or
vignette, captioned "Panel 1, the left third of the page: ...", text boxes on top, and a
main caption that lays out the page, the setting and one line per character (maintainer
decision 2026-12-20). Position words are written here, never by the model, so they
always read the same way.
"""

_NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
            9: "nine"}
FULL = 0.85     # a panel this share of the page's height (width) is a column (row)
HALF = 0.4      # a column (row) at least this wide (tall) is a half, else a third
LARGE = 1.5     # a box this many times larger than every other is "the large" one


def number_word(n: int) -> str:
    return _NUMBERS.get(n, str(n))


def _overlap(a, b) -> float:
    return max(0, min(a[3], b[3]) - max(a[1], b[1]))


def reading_order(boxes: list) -> list:
    """Indices of `boxes` in reading order: rows top to bottom, left to right in a row. A
    box shares a row with the row's first box when they overlap by half the smaller height."""
    rows = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0])):
        b = boxes[i]
        if rows:
            first = boxes[rows[-1][0]]
            if _overlap(b, first) >= 0.5 * min(b[3] - b[1], first[3] - first[1]):
                rows[-1].append(i)
                continue
        rows.append([i])
    return [i for row in rows for i in sorted(row, key=lambda i: (boxes[i][0], boxes[i][1]))]


def _area(b) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _is_large(box, boxes) -> bool:
    others = [b for b in boxes if b is not box]
    return bool(others) and all(_area(box) >= LARGE * _area(b) for b in others)


def _side(share: float, low: str, mid: str, high: str) -> str:
    return low if share < 0.4 else high if share > 0.6 else mid


def place_phrase(box, boxes, width: int, height: int, kind: str) -> str:
    """Where a panel (kind "multi_panel") or vignette ("collage") sits, in the templates' words."""
    w, h = (box[2] - box[0]) / width, (box[3] - box[1]) / height
    cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
    large = _is_large(box, boxes)
    if kind == "collage":
        if large:
            dist = {"left": cx, "right": 1 - cx, "top": cy, "bottom": 1 - cy}
            return f"the large vignette on the {min(dist, key=dist.get)}"
        v, x = _side(cy, "upper", "", "lower"), _side(cx, "left", "", "right")
        return "the " + (" ".join(p for p in (v, x) if p) or "centre")
    if h >= FULL:
        part = "half" if w >= HALF else "third"
        where = f"the {_side(cx, 'left', 'middle', 'right')} {part} of the page"
        return where.replace("the ", "the large panel filling the ", 1) if large else where
    if w >= FULL:
        if h >= HALF:
            where = f"the {_side(cy, 'top', 'middle', 'bottom')} half of the page"
        else:
            where = f"the {_side(cy, 'top', 'middle', 'bottom')} row of the page"
        return where.replace("the ", "the wide panel across the ", 1) if large else where
    v, x = _side(cy, "top", "", "bottom"), _side(cx, "left", "", "right")
    return "the " + (" ".join(p for p in (v, x) if p) or "centre") + " of the page"


# ---- prompts and parsers ----------------------------------------------------

import json

from core.moss_layout import (FRANK, LayoutError, _box_rules, _json_sources, _json_values,
                              _strip_thinking)

_WORDS = {"multi_panel": ("Panel", "comic page", "panel"),
          "collage": ("Vignette", "collage", "vignette")}


def label_word(kind: str) -> str:
    """"Panel" or "Vignette"."""
    return _WORDS[kind][0]


def panel_find_prompt(kind: str) -> str:
    _, page, one = _WORDS[kind]
    edge = ("Each panel is framed by its border or the gutters around it; box the whole "
            "panel up to its border." if kind == "multi_panel" else
            "Vignettes have soft or blended edges; box each one around the scene it shows.")
    return (f'Box every {one} on this {page}, and nothing else. {edge} Do not box characters, '
            'speech bubbles or text on their own.\n'
            'Reply with JSON only: {"panels": [{"bbox_2d": [x1, y1, x2, y2]}]}. Coordinates are '
            '0 to 1000 relative to the full image, from the top-left.')


def _first(text: str, test):
    for src in _json_sources(text):
        for v in _json_values(src):
            if test(v):
                return v
    return None


def _scaled(box) -> bool:
    if not (isinstance(box, list) and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
        return False
    if any(v > 1000 for v in box):
        raise LayoutError("boxes are not on the 0–1000 scale")
    return True


def parse_panel_reply(text: str) -> list:
    """The panel boxes (0-1000) a panel-find reply holds."""
    data = _first(text, lambda v: isinstance(v, dict) and isinstance(v.get("panels"), list)
                  or isinstance(v, list))
    if data is None:
        raise LayoutError("the panel reply holds no list of panels")
    entries = data["panels"] if isinstance(data, dict) else data
    return [list(e["bbox_2d"]) for e in entries
            if isinstance(e, dict) and _scaled(e.get("bbox_2d"))]


CAST_PROMPT = (
    'List every character on this page once, even when they appear in several panels or '
    'vignettes. For each give "name": their own name if you recognise them, otherwise one plain '
    'word for what they are plus a number, such as Woman1, Woman2, Man1 or Dog1, never a '
    'description of how they look; "bbox_2d": [x1, y1, x2, y2] around the one appearance where '
    'they are shown most clearly; and "same_outfit": true if they wear the same clothes '
    'everywhere they appear, false if their outfit changes.\n'
    'Reply with JSON only: {"cast": [{"name": ..., "bbox_2d": [...], "same_outfit": true}]}, '
    'listing characters in the order they first appear. Coordinates are 0 to 1000 relative to '
    'the full image, from the top-left. If there are no characters, reply {"cast": []}.')


def parse_cast_reply(text: str) -> list:
    """The cast: name, bbox_2d (0-1000) and same_outfit (true unless said otherwise)."""
    data = _first(text, lambda v: isinstance(v, dict) and isinstance(v.get("cast"), list))
    if data is None:
        raise LayoutError("the cast reply holds no list of characters")
    out = []
    for e in data["cast"]:
        if isinstance(e, dict) and str(e.get("name") or "").strip() and _scaled(e.get("bbox_2d")):
            out.append({"name": str(e["name"]).strip(), "bbox_2d": list(e["bbox_2d"]),
                        "same_outfit": e.get("same_outfit") is not False})
    return out


def panel_caption_prompt(kind: str, n: int, where: str, cast_names, changing,
                         omit=frozenset()) -> str:
    label, page, one = _WORDS[kind]
    who = (f" The characters on the {page} are " + ", ".join(cast_names) + "; call them only "
           "by these names." if cast_names else "")
    dress = ("Say what " + ", ".join(changing) + " wear" + ("s" if len(changing) == 1 else "")
             + f" in this {one}; do not describe anyone else's clothing."
             if changing else "Do not describe what anyone wears.")
    setting = ("" if "background" in omit else
               f', "setting": a short phrase for where this {one} is set, such as "a warehouse"')
    return (f'This is {label} {n} ({where}) of a larger {page}. In one to three sentences, say '
            f'who is in this {one} and what each of them is doing: their pose, action and '
            f'expression, and anything they hold. Do not describe their hair, skin, eyes, face, '
            f'build or age; the main caption covers those.{who}' + FRANK + _box_rules(omit)
            + ' Reply with JSON only: {"caption": the sentences' + setting + '}. ' + dress)


def parse_panel_caption(text: str) -> dict:
    """{"caption", "setting"} from a panel-caption reply; plain prose is the caption."""
    from core.caption_clean import clean_caption
    data = _first(text, lambda v: isinstance(v, dict) and "caption" in v)
    if data is None:
        return {"caption": clean_caption(_strip_thinking(text)), "setting": ""}
    return {"caption": clean_caption(str(data.get("caption") or "")),
            "setting": str(data.get("setting") or "").strip()}
