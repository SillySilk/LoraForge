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
            f'facial expression, what or whom they are looking at, and anything they hold. Do not describe their hair, skin, eyes, face, '
            f'build or age; their description is added after your sentences.{who}' + FRANK + _box_rules(omit)
            + ' Reply with JSON only: {"caption": the sentences' + setting + '}. ' + dress)


def parse_panel_caption(text: str) -> dict:
    """{"caption", "setting"} from a panel-caption reply; plain prose is the caption."""
    from core.caption_clean import clean_caption
    data = _first(text, lambda v: isinstance(v, dict) and "caption" in v)
    if data is None:
        return {"caption": clean_caption(_strip_thinking(text)), "setting": ""}
    return {"caption": clean_caption(str(data.get("caption") or "")),
            "setting": str(data.get("setting") or "").strip()}


# ---- the panel layout -------------------------------------------------------

import re

from core.moss_cast import bracketed, known_line, known_tag, outfit_prompt, picks_for
from core.moss_layout import (BOX_TOKENS, FIND_TOKENS, SUMMARY_TOKENS, _crop, _inside_share,
                              _read_text, _rules, _text_caption, build_draft, canvas_size,
                              _place_colours, character_looks_prompt, drop_quoting, lasting_looks, merge_text,
                              place_only, quoted,
                              to_canvas_box, validate_draft, with_name)


def panel_where(box, panels, phrases, names_in, kind: str, numbers=None) -> str:
    """For a text box's caption: which panel it is in (the one holding most of it), who is
    there, and what to say about its placement."""
    label = label_word(kind)
    shares = [_inside_share(box, p) for p in panels]
    if not shares or max(shares) == 0:
        return (f"It is not inside any one {label.lower()}; say exactly where on the page it is "
                f"and which {label.lower()}s it sits between.")
    i = shares.index(max(shares))
    who = names_in[i] if i < len(names_in) else []
    there = (f", where {' and '.join(who) if len(who) < 3 else ', '.join(who[:-1]) + ' and ' + who[-1]}"
             f" {'is' if len(who) == 1 else 'are'}" if who else "")
    number = numbers[i] if numbers else i + 1
    return (f"It is in {label} {number} ({phrases[i]}){there}. Say where in that "
            f"{label.lower()} it is and, if it is a speech bubble or thought bubble, whose it is.")


def panel_summary_prompt(kind: str, settings, omit=frozenset(), characters=()) -> str:
    """The whole-page pass: frame, setting, caption and meta, as JSON."""
    label, page, one = _WORDS[kind]
    frame = ("the panels' border and gutter style" if kind == "multi_panel" else
             "how the vignettes blend into each other and into the space around them "
             "(for example drifting mist, soft light or flowing patterns)")
    parts = ["overall theme"]
    if "lighting" not in omit:
        parts.append("lighting")
    if "color" not in omit:
        parts.append("colours")
    covering = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1]
    setting = ""
    if "background" not in omit:
        seen = "; ".join(f"{label} {n}: {s}" for n, s in settings if s) or "not noted"
        setting = (f', "setting": where the {one}s are set. Seen one by one they are: {seen}. If '
                   f'they are all the same place, one sentence such as "The scene is set in a '
                   f'warehouse.", with a short description of it; otherwise one sentence per '
                   f'{one}, such as "{label} 1 is in a warehouse, … {label} 2 is outside, …", '
                   f'each with a short description of that place')
    meta = "" if "style" in omit else (', "meta": a list of two to four words for the medium, art '
                                         'style and genre (for example bright comic, oil '
                                         'painting, anime)')
    who = ""
    if characters:
        who = (" The characters (" + ", ".join(characters) + ") are described separately, so "
               "write the caption as if they had all stepped out of the picture: do not mention "
               "them, how any character looks or what they wear, or what they are doing, "
               "holding or feeling, and give the theme as a genre or mood, not as a story." + _place_colours(omit))
    if "style" not in omit:
        who += (' Do not mention the medium or art style outside "meta".')
    return (f'Describe this whole {page} for an image generator. Reply with JSON only: '
            f'{{"frame": one sentence on {frame}' + setting +
            ', "caption": one short paragraph covering ' + covering + meta + '}.' + who + FRANK
            + _rules(omit))


def parse_panel_summary(text: str) -> dict:
    data = _first(text, lambda v: isinstance(v, dict) and ("caption" in v or "frame" in v))
    if data is None:
        raise LayoutError("the summary reply is not a JSON object")
    raw = data.get("meta") or []
    if isinstance(raw, str):
        raw = re.split(r"[,;\n]", raw)
    elif not isinstance(raw, list):
        raw = [raw]
    return {k: str(data.get(k) or "").strip() for k in ("frame", "setting", "caption")} | {
        "meta": [str(m).strip() for m in raw if str(m).strip()]}


def _unique(names: list) -> list:
    out, seen = [], {}
    for n in names:
        key = n.lower()
        seen[key] = seen.get(key, 0) + 1
        out.append(n if seen[key] == 1 else f"{n}{seen[key]}")
    return out


def _page_words(kind: str, phrases: list, frame: str) -> str:
    label, n = label_word(kind), len(phrases)
    where = " ".join(f"{label} {i} is {p}." for i, p in enumerate(phrases, 1))
    if kind == "collage":
        head = f"A collage of {number_word(n)} vignettes on one canvas."
        tail = ""
    else:
        head = f"A comic page with {number_word(n)} panels."
        tail = f" The panels are read in order from panel 1 to panel {n}."
    return " ".join(p for p in (head, frame, where) if p) + tail


def _sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?\"'" else text + "."


def _head_count(n: int, page: str) -> str:
    """How many characters the page holds, without naming or describing them."""
    if n == 0:
        return ""
    return (f"Exactly {number_word(n)} character{'s' if n > 1 else ''} appear{'' if n > 1 else 's'}"
            f" on this {page}.")


def make_panel_layout(image, ask, kind: str, omit=frozenset(), log=print, pick=None,
                      think_find: bool = False, hint: str = ""):
    """A multi_panel or collage layout: panel boxes in reading order, then text boxes, and a
    main caption with the page layout, the setting and a head count. Each character's
    description sits in the caption of every panel they are in. Fewer than
    two panels found: the single-picture layout instead. None, with the reason logged, when
    a pass fails."""
    from core.caption_clean import clean_caption
    from core.moss_layout import find_text, make_layout

    omit = frozenset(omit)
    label, page, one = _WORDS[kind]
    iw, ih = image.size
    width, height = canvas_size(iw, ih)

    try:
        found = parse_panel_reply(ask(image, panel_find_prompt(kind), FIND_TOKENS))
    except LayoutError as e:
        log(f"[Layout] the {one} find failed: {e}")
        found = []
    panels = [b for b in (to_canvas_box(f, width, height) for f in found) if b]
    if len(panels) < 2:
        log(f"[Layout] found fewer than two {one}s; making a single layout.")
        return make_layout(image, ask, omit, log, think_find=think_find, pick=pick, hint=hint)
    panels = [panels[i] for i in reading_order(panels)]
    phrases = [place_phrase(b, panels, width, height, kind) for b in panels]
    log(f"[Layout] {len(panels)} {one}s: " + "; ".join(phrases))

    try:
        cast = parse_cast_reply(ask(image, CAST_PROMPT, FIND_TOKENS))
    except LayoutError as e:
        log(f"[Layout] the cast pass failed, so no character lines: {e}")
        cast = []
    names = _unique([c["name"] for c in cast])
    if "characters" in omit:
        names = [f"Character {n}" for n in range(1, len(cast) + 1)]
    boxes = [to_canvas_box(c["bbox_2d"], width, height) for c in cast]
    known = picks_for(pick, list(zip(names, boxes)))
    for i, p in known.items():
        names[i] = known_tag(p)
    known = {i: p for i, p in known.items() if not p.get("unknown")}
    changing = [n for n, c in zip(names, cast) if not c["same_outfit"]]

    texts = []
    if "text" not in omit:
        found_text = find_text(image, ask, width, height, log)
        if found_text is None:
            log("[Layout] the text search failed, so this layout has no text boxes; use "
                "Recheck text to look again.")
        texts = merge_text(found_text or [])
    words = [e["text"] for e, _ in texts]
    said = omit | {"text"} if words else omit

    # Each character's description goes into every panel they are in, word for word, and
    # never into the main caption: a cast list there leaks characters into panels they are
    # not in (research, 2026-12-21).
    lines = {}
    for i, (name, box, c) in enumerate(zip(names, boxes, cast)):
        if i in known:
            outfit = ""
            if c["same_outfit"] and box is not None:
                outfit = lasting_looks(drop_quoting(clean_caption(ask(
                    _crop(image, box, width, height), outfit_prompt(name), BOX_TOKENS)), words), name)
            lines[name] = known_line(known[i], outfit)
            continue
        if box is None:
            log(f"[Layout] {name}'s box was too small to describe how they look.")
            continue
        if "characters" in omit and not c["same_outfit"]:
            continue        # no features and no outfit: nothing for their line to say
        crop = _crop(image, box, width, height)
        looks = lasting_looks(drop_quoting(clean_caption(ask(crop, character_looks_prompt(
            name, said, clothing=c["same_outfit"]), BOX_TOKENS)), words), name)
        if looks:
            lines[name] = with_name(looks, name)
        else:
            log(f"[Layout] no description of how {name} looks.")

    items, settings, names_in = [], [], []
    for n, (box, phrase) in enumerate(zip(panels, phrases), 1):
        crop = _crop(image, box, width, height, margin=0.02)
        reply = parse_panel_caption(ask(crop, panel_caption_prompt(
            kind, n, phrase, names, changing, said), BOX_TOKENS))
        caption = bracketed(drop_quoting(reply["caption"], words), names)
        if not caption:
            log(f"[Layout] no caption for {label} {n}.")
        settings.append((n, reply["setting"]))
        present = [m for m in names if re.search(rf"(?<!\w){re.escape(m)}(?!\w)", caption)]
        names_in.append(present)
        looks = " ".join(_sentence(lines[m]) for m in present if m in lines)
        body = " ".join(p for p in (_sentence(caption) if caption else "", looks) if p)
        items.append({"label": "object", "bbox": box,
                      "caption": f"{label} {n}, {phrase}: {body}" if body
                      else f"{label} {n}, {phrase}."})
        log(f"[Layout] ({n}/{len(panels)}) {label.lower()}: {caption[:60]}")

    for entry, box in sorted(texts, key=lambda eb: (eb[1][1], eb[1][0])):
        crop = _crop(image, box, width, height)
        read = _read_text(ask, crop, entry["text"])
        if not read:
            log(f"[Layout] no writing there after all: {quoted(entry['text'])}")
            continue
        where = panel_where(box, panels, phrases, names_in, kind)
        caption = _text_caption(ask, image, box, width, height, read, omit, log, where=where)
        items.append({"label": "text", "caption": caption, "bbox": box, "text": quoted(read)})
        log(f"[Layout] text: {quoted(read)}")

    try:
        summary = parse_panel_summary(ask(image, panel_summary_prompt(
            kind, settings, said, names), SUMMARY_TOKENS))
    except LayoutError as e:
        log(f"[Layout] the summary pass failed: {e}")
        return None
    body = " ".join(drop_quoting(p, words) or p for p in (
        _page_words(kind, phrases, summary["frame"]), place_only(summary["setting"], names),
        place_only(summary["caption"], names)) if p)
    count = _head_count(len(cast), page)
    out = {"caption": " ".join(p for p in (body, count) if p), "canvas": kind}
    if summary["meta"] and "style" not in omit:
        out["meta"] = summary["meta"]
    draft = build_draft(width, height, out, items)
    problem = validate_draft(draft)
    if problem:
        log(f"[Layout] the layout failed its check: {problem}")
        return None
    return draft
