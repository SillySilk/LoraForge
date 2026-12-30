"""MOSS Layout drafts from a picture (pure; no Qt).

A draft is the editable layout the Forge extension MOSS Layout loads: canvas size,
a summary (style, medium, theme) and one box per character, object or piece of
text, in pixels from the top-left ("abs" / "xyxy"). The describe model gives boxes
on a 0-1000 scale; the conversion to pixels happens here, never in the model.
validate_draft mirrors the extension's compile.js, so a file it accepts loads there.
"""
import json
import math
import re
from collections import Counter
from functools import partial

from core.moss_cast import bracketed, known_line, known_tag, outfit_prompt, picks_for

MIN_SIDE = 1280   # the canvas's shorter side, in pixels (maintainer decision 2026-12-14)
MIN_BOX_PX = 24          # a box narrower or shorter than this on the canvas is dropped
MAX_ITEMS = 24
MAX_LINE_SHAPE = 3.0     # a line's height over its width per letter (tight lines run 1 to 2.5)
# Quality over speed (maintainer decision 2026-12-16): small crops are enlarged so the
# model can see faces and clothing, and replies get room to finish.
CROP_MIN_SIDE = 768
FIND_TOKENS, BOX_TOKENS, SUMMARY_TOKENS = 2048, 512, 1024
NOTES_TOKENS = 768        # the look-over before placing boxes ("Think" switch)
LABELS = ("character", "object", "text")
CANVASES = ("single", "multi_panel", "collage")
ROOT_KEYS = ("width", "height", "bbox_coord_space", "bbox_format", "summary", "items")
ITEM_KEYS = ("label", "caption", "bbox", "text", "tags")
SUMMARY_KEYS = ("caption", "meta", "canvas")

# Object boxes are for the few large things the picture is about (maintainer decision
# 2026-12-13): props, worn or held items and clutter go in the character and main
# captions instead, so the layout isn't crowded with small object boxes.
MAX_OBJECTS = 3
MIN_OBJECT_SHARE = 0.04   # an object box under this share of the canvas is not boxed
INSIDE_CHARACTER = 0.6    # an object this much inside a character box belongs to them

# The reply starts with the words it can read, so the model has to ask itself about text
# before it draws any box; asked only for boxes, it often skipped text (2026-12-19).
FIND_PROMPT = (
    'Find every character and every piece of visible text in this image, and only the few '
    f'large objects that are central to the picture (at most {MAX_OBJECTS}).\n'
    'First ask yourself: is there any writing in this image? Check signs, speech bubbles, '
    'captions, titles, logos, labels, screens, book covers, clothing, tattoos, sound '
    'effects, signatures and watermarks, including the edges and corners. List what you '
    'can read in "visible_text", or leave it empty if there is no writing; never guess or '
    'make up words.\n'
    'Then list the boxes in "items". Every entry in "visible_text" must have a text item '
    'boxed exactly where it appears, with no exceptions, '
    'even when it is small, in the background, or on something a character wears or holds. '
    'Text that sits close together (the lines of one sign, a title block, one speech '
    'bubble) is one text item with one box around all of it; separate signs or bubbles are '
    'separate items. Apart from their text, do not list small props, anything a character '
    'wears or holds, furniture or background clutter, and skip the background itself.\n'
    'Reply with JSON only: {"visible_text": [the exact words of each piece of text], '
    '"items": [{"label": "character" | "object" | "text", '
    '"name": the character\'s own name if you recognise them, otherwise one plain word '
    'for what they are plus a number, such as Woman1, Woman2, Man1 or Dog1, never a '
    'description of how they look, "bbox_2d": [x1, y1, x2, y2], "text": exact words (text items '
    'only)}]}. Coordinates are 0 to 1000 relative to the full image, from the top-left. '
    'Copy visible text exactly, keeping its case.')
# The "Think" switch. The model's own open-ended thinking was tried first and dropped
# (2026-12-18): on a busy picture it argued with the find prompt's rules until its budget
# ran out, and the longer it went the worse its boxes got. A fixed checklist always ends.
# Objects are left out of it: noting them made the find pass box furniture.
NOTES_PROMPT = (
    'Look over this image and take short notes for someone who will draw boxes on it. '
    'One line per item, nothing else:\n'
    'CHARACTER: their own name if you recognise them, otherwise one plain word such as '
    'Woman or Dog; where they are; how much of the body shows; who or what overlaps them.\n'
    'TEXT: the exact words, and where they are, including small writing on signs, clothing, '
    'screens, and in the corners.\n'
    'List every character, left to right, even small, partly hidden or cut-off ones, then '
    'every piece of text. Each item once. No coordinates.')


# "Recheck text": the model looks for writing and nothing else, then reads each piece from
# its own enlarged crop. Asked for people and boxes as well, it skips or misreads text.
TILE_SHARE = 0.6          # each of the four close-up tiles, as a share of the picture's sides
TEXT_FIND_PROMPT = (
    'Find every piece of writing in this image, and nothing else. Look slowly over the whole '
    'image, including the edges and corners: signs, speech bubbles, captions, titles, logos, '
    'labels, screens, book covers, clothing, tattoos, sound effects, signatures and '
    'watermarks, however small. Never guess or make up words.\n'
    'Text that sits close together (the lines of one sign, a title block, one speech bubble) '
    'is one item with one box around all of it; separate signs or bubbles are separate items.\n'
    'Reply with JSON only: {"items": [{"label": "text", "name": what it is on, "bbox_2d": '
    '[x1, y1, x2, y2], "text": the exact words}]}. Coordinates are 0 to 1000 relative to the '
    'full image, from the top-left. If there is no writing, reply {"items": []}.')


# Every piece of text the model reads must end up in a box (maintainer rule 2026-12-20).
# Words it listed but did not box are looked for by name with this.
UNPLACED = "could not find where this text is"     # the Caption tab shows log lines with this


def text_locate_prompt(missing) -> str:
    return ('Find where this writing appears in the image: '
            + json.dumps(list(missing), ensure_ascii=False) + '. Box each piece tightly, exactly '
            'where it appears, however small. Leave out any that is not in this image.\n'
            'Reply with JSON only: {"items": [{"label": "text", "name": what it is on, "bbox_2d": '
            '[x1, y1, x2, y2], "text": the exact words}]}. Coordinates are 0 to 1000 relative to '
            'the full image, from the top-left.')


def text_read_prompt(words: str) -> str:
    return ('Read the writing in this close crop, letter by letter. An earlier look read it as '
            f'{json.dumps(unquoted(words), ensure_ascii=False)}, which may be wrong or incomplete. '
            'Copy exactly what is written: keep the spelling (even when it is misspelled), the '
            'case and the punctuation, on one line with a space where a line breaks. Ignore other '
            'writing cut off at the '
            'edges of the crop, and never guess words you cannot see. Reply with JSON only: '
            '{"text": "the exact words"}, or {"text": ""} if there is no writing.')


def find_prompt(notes: str = "", hint: str = "") -> str:
    """The find prompt, with the notes from the look-over when there are any, and what is
    known about the picture already (core.whos_who.face_hint)."""
    base = f"{FIND_PROMPT}\n\n{hint}" if hint else FIND_PROMPT
    if not notes:
        return base
    return (base + "\n\nNotes from a first look at the image, to help you miss "
            "nothing; trust the image where they differ:\n" + notes)


# What the Caption tab's "Leave out" boxes can drop (maintainer decision 2026-12-13):
# a restyle keeps every element but none of the style, colour, lighting or setting
# words. "characters" keeps what a character does and wears but not how they look
# physically, so a preset's own description (its initials) fills that in unopposed.
OMIT_KEYS = ("style", "color", "lighting", "background", "text", "characters")
_RULES = {
    "style": "Do not mention the medium or art style (for example photo, watercolor, anime or 3D render).",
    "color": "Do not mention any colors or palette words (for example red, monochrome, vibrant or pastel).",
    "lighting": "Do not mention lighting, shadows or time of day.",
    "background": "Do not describe the setting or background.",
    "text": "Do not mention or quote any visible writing.",
    "characters": ("Do not describe any character's physical features (hair, skin, eyes, face, "
                   "build or age); refer to them only as Character 1, Character 2 and so on, "
                   "numbered from left to right. Their clothing may be described."),
}
_BOX_RULES = ("style", "color", "lighting", "text")


def _box_rules(omit) -> str:
    # The medium and art style are the summary's meta words only (maintainer decision
    # 2026-12-16), so no box ever mentions them.
    return _rules(set(omit) | {"style"}, _BOX_RULES)


# The crop hides where it was cut from, so any position the model gives would be wrong.
_NO_PLACE = " Do not say where in the picture or crop {} is; that is added afterwards."


def _rules(omit, keys=OMIT_KEYS) -> str:
    return "".join(" " + _RULES[k] for k in keys if k in omit)


# Who a character is and how they look go in the main caption, one line each, as
# "Name: looks"; their box says only what they are doing (maintainer decision
# 2026-12-16). Saying both in both places makes the generator draw them twice.
# Adult pictures are captioned as they are (maintainer decision 2026-12-16): models,
# uncensored ones too, soften or skip nudity and sex unless told not to.
FRANK = (" Describe nudity, anatomy and sexual acts plainly and accurately, in direct "
         "words; never skip, hide or soften them.")


def character_box_prompt(name: str, omit=frozenset(), others=()) -> str:
    return (f'This is a close crop of one character ({name}) from a larger picture. In one '
            f'or two sentences starting with "{name}", say only what they are doing: their '
            f'pose and action, and anything they hold or carry. Leave out their expression and '
            f'where they are looking; those are added separately. Do not describe '
            f'how they look or what they wear (no hair, skin, eyes, face, build, age or '
            f'clothing) and do not describe the setting; the main caption covers those.'
            + _NO_PLACE.format("the character") + _with_whom(name, others) + FRANK + _box_rules(omit))


# Another character may be named in someone's box (who they touch, face or look at) but
# never described there: two sets of looks in one box get mixed up (maintainer decision
# 2026-12-29).
def _with_whom(name: str, others) -> str:
    if not others:
        return ""
    return (" The others in the picture are " + ", ".join(others) + f". When {name} touches, "
            f"faces, looks at or is next to one of them, say so with that one's name and nothing "
            f"more: no words for how anyone but {name} looks, what they wear or what they are "
            f"doing, because each of them is described separately.")


_GARMENT = (r"(?:sweater|shirt|t-shirt|blouse|top|jacket|coat|hoodie|cardigan|vest|suit|dress|gown|robe|"
            r"skirt|jeans|trousers|pants|shorts|uniform|apron|outfit|costume|armou?r|cloak|cape|hat|cap|"
            r"scarf|swimsuit|bikini|lingerie|stockings|boots|shoes|glasses)s?")


def only_named(text: str, others) -> str:
    """A character's box text with the others in it named but not described. The prompt asks
    for this too, but the model still adds "Woman2, who is wearing..." (2026-12-29). What
    follows their name goes, up to where the sentence comes back to this character."""
    if not others:
        return text
    who = r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(others, key=len, reverse=True))) + r")(?!\w)"
    about = re.compile(r"(" + who + r")(?:,?\s+(?:who|whose|whom|wearing|dressed|clad)\b|"
                       r",?\s+in\s+(?:an?|the|his|her|their|its)\s+(?=[^,.;]*\b" + _GARMENT + r"\b))"
                       r"[^.;!?]*?(?=,\s*(?:while|as|and\s+(?:he|she|they)\b)|[.;!?]|$)", re.I)
    theirs = re.compile(r"(?:Another (?:person|character), )?" + who
                        + r"(?:'s?\b|,?\s+(?:is|are|has|wears|stands|sits|lies|kneels|holds|looks)\b)", re.I)
    kept = []
    for n, s in enumerate(re.split(r"(?<=[.!?])\s+", text.strip())):
        if n and theirs.match(s):       # a sentence about someone else altogether
            continue
        kept.append(about.sub(r"\1", s))
    return " ".join(kept)


# The face gets a question of its own, feature by feature: asked along with the action, the
# model gives it one word (maintainer decision 2026-12-29).
def character_face_prompt(name: str, omit=frozenset()) -> str:
    return (f'Look only at the face of {name} in this crop from a larger picture. Reply with JSON '
            f'only: {{"seen": "front", "side" or "hidden" (hidden when they are turned so far away '
            f'that the eyes and mouth do not show, or the face is covered or cut off), "brows": how they are set, "eyes": how '
            f'open they are, "mouth": what it is doing, "feeling": the one feeling these add up '
            f'to}}. Each value is a few words. Use "" for anything you cannot actually see; never '
            f'guess. Do not mention hair, skin, eye shape or colour, build, age, clothing or where '
            f'they are looking.' + _box_rules(omit))


# Where everyone looks is asked about the whole picture: a close crop cuts off whoever they
# are looking at, and the model then says "the viewer" (2026-12-29).
def gaze_prompt(who: list, omit=frozenset()) -> str:
    """`who`: [(name, where they are in the picture)]."""
    return ('Work out where each of these characters is looking: '
            + "; ".join(f"{name} ({where.rstrip('.').lower()})" for name, where in who)
            + '.\nFor each one, first see which way the head is turned and which way the pupils '
            'point, then follow that line across the picture to what it reaches. Someone busy with '
            'something, such as writing or cooking, is usually looking at that, even when '
            'another character is near. Say "the viewer" '
            'only when both the face and the pupils point straight out of the picture.\n'
            'Reply with JSON only: {"gaze": [{"name": ..., "head": which way it is turned, '
            '"pupils": which way they point, "looking_at": the name of another character from '
            'the list, or a few plain words for a thing, "the viewer", or a direction such as '
            '"down" or "off to the left"}]}. Use "" for "looking_at" when their eyes are closed or you cannot tell. Use only '
            'a name for a character, never a description.' + _box_rules(omit))


_UNSEEN = re.compile(r"(?:none|n/?a|null|unknown|unclear|hidden|not visible|(?:the |their )?face (?:is )?"
                     r"(?:hidden|not visible|turned away))\b.*", re.I)
_VAGUE = re.compile(r"(?:at )?(?:an?|the|some|another|one)?\s*(?:other )?(?:character|person|direction|"
                    r"someone|something|thing)s?", re.I)


def _short(value) -> str:
    s = re.sub(r"\s+", " ", value if isinstance(value, str) else "").strip().rstrip(".")
    return "" if _UNSEEN.fullmatch(s) else s


def face_line(reply: str) -> str:
    """"Expression: ..." from a face reply; "" when the face can't be seen."""
    try:
        data = extract_json(reply)
    except LayoutError:
        return ""
    if not isinstance(data, dict) or "hidden" in str(data.get("seen")).lower():
        return ""
    seen = []
    for key, own in (("brows", "brows?|eyebrows?"), ("eyes", "eyes?|eyelids?"),
                     ("mouth", "mouth|lips|jaw|teeth|smile|grin|frown")):
        said = _short(data.get(key)).lower()
        if said:       # "raised" -> "brows raised"; "a wide grin" already says which
            seen.append(said if re.search(rf"\b(?:{own})\b", said.split(",")[0]) else f"{key} {said}")
    if not seen:       # a feeling with no features behind it is a guess
        return ""
    feeling = re.split(r"\s+or\s+|,\s*", _short(data.get("feeling")).lower())[0]
    return "Expression: " + ", ".join(([feeling] if feeling else []) + seen) + "."


def gaze_lines(reply: str, names: list) -> dict:
    """name -> "Looking at ..." for the characters whose gaze the reply could tell."""
    try:
        data = extract_json(reply)
    except LayoutError:
        return {}
    entries = data.get("gaze") if isinstance(data, dict) else data
    out = {}
    for e in entries if isinstance(entries, list) else []:
        name = next((n for n in names if isinstance(e, dict)
                     and n.strip("()").lower() == str(e.get("name")).strip(" ()").lower()), None)
        if name is None:
            continue
        at = only_named(bracketed(_short(e.get("looking_at")), names), [n for n in names if n != name])
        at = re.sub(r"^(?:looking|gazing|staring)\s+", "", at, flags=re.I)
        if not at or _VAGUE.fullmatch(at) or re.fullmatch(r"(?:at )?" + re.escape(name), at, re.I):
            continue
        if at in names or not re.match(r"(?:at|to|toward|towards|up|upward|upwards|down|downward|downwards|away|off|out|"
                        r"into|over|straight|ahead|forward|directly|sideways|left|right|back)\b", at, re.I):
            at = "at " + at
        out[name] = f"Looking {at}."
    return out


# The looks are repeated wherever the character is, so anything of the moment in them
# (a grin, hands in pockets) fights the box that says what they are doing there
# (maintainer decision 2026-12-28).
ONLY_LASTING = (" Say only what stays the same from one picture to the next; never "
                "mention a smile or other expression, their gaze, a gesture, their hands, or "
                "anything they hold or carry. Stop after two sentences.")

LOOKS_SENTENCES = 3     # asked for two; a model that rambles repeats itself until cut off
_MOMENT = (r"(?:hold(?:s|ing)|carr(?:ies|ying)|grip(?:s|ping)|clutch(?:es|ing)|smil(?:es|ing)|"
           r"grin(?:s|ning)|frown(?:s|ing)|laugh(?:s|ing)|scowl(?:s|ing)|"
           r"look(?:s|ing) (?:at|toward|towards|directly|forward|up|down|away))\b")
_WHO_IS = r"(?:(?:he|she|they|it)\s+)?(?:(?:is|are)\s+)?"
_MOMENT_CLAUSE = re.compile(r"(?:,\s*(?:and\s+|while\s+)?|\s+(?:and|while)\s+)" + _WHO_IS + _MOMENT
                            + r"[^,.;]*", re.I)
_IN_HAND = re.compile(r",?\s+(?:with|and)\s+(?:an?|the|his|her|their|its)\s+[^,.;]*?"
                      r"\b(?:held|gripped|clutched|in (?:his|her|their|its|one|both) (?:\w+ )?hands?)\b[^,.;]*"
                      r"|,?\s+(?:and|with|while|leaving)\s+(?:his|her|their|its)\s+(?:hands?|arms|face)\s+"
                      r"[^,.;]*\b(?:empty|sides?|neutral|blank|relaxed)\b[^,.;]*", re.I)
_MOMENT_FACE = re.compile(r"(?:,?\s+and|,)?\s+(?:with|and)\s+(?:an?|his|her|their|its)\s+(?:[\w-]+,?\s+){0,4}?"
                          r"(?:smile|grin|frown|scowl|expression)\b(?:\s+on\s+\w+\s+face)?", re.I)


def lasting_looks(text: str, name: str = "") -> str:
    """How a character looks without what they are doing just now. The prompt asks for this
    too, but the model still adds a held umbrella or a smile now and then (2026-12-28)."""
    subject = r"(?:he|she|they|it" + (r"|" + re.escape(name) if name else "") + r")"
    doing = re.compile(subject + r":?\s+(?:(?:is|are)\s+)?" + _MOMENT, re.I)
    kept = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        s = _MOMENT_FACE.sub("", _IN_HAND.sub("", _MOMENT_CLAUSE.sub("", s))).strip()
        if s and not doing.match(s):
            kept.append(s if s[-1] in ".!?" else s + ".")
    return " ".join(kept[:LOOKS_SENTENCES])


def character_looks_prompt(name: str, omit=frozenset(), clothing: bool = True) -> str:
    """How one character looks, from their own crop, for their line in the main caption
    (maintainer decision 2026-12-16): every boxed character is described there by name,
    so boxes can be moved and re-posed and the main caption still says who is who."""
    if not clothing:        # their outfit changes, so each panel says what they wear
        looks = "their build, skin, hair and face; do not describe their clothing"
    elif "characters" in omit:
        looks = ("only what they wear, or how undressed they are; do not describe their "
                 "physical features (hair, skin, eyes, face, build or age)")
    else:
        looks = "their build, skin, hair, face and clothing, or how undressed they are"
    return (f'Here is {name}, cropped from a larger picture. In one or two sentences starting '
            f'with "{name}", describe how {name} looks: {looks}. Do not say what they are '
            f'doing, their pose or expression, or where they are, and do not describe the '
            f'setting. If anyone else is partly in the crop, describe only {name}.'
            + ONLY_LASTING + FRANK + _box_rules(omit))


def with_name(caption: str, name: str) -> str:
    """The caption led by the character's name, added when the model left it off."""
    said = re.sub(r"^(?:an?|the)\s+", "", caption, flags=re.I)
    return caption if name.lower() in (caption[:len(name)].lower(), said[:len(name)].lower()) \
        else f"{name}: {caption}"


_PLAIN = re.compile(r"[A-Za-z]+\s?\d+|man|woman|boy|girl|child|baby|person|dog|cat", re.I)


def plain_name(name: str) -> str:
    """The name if it is a plain word ("Woman1"), else "Person": in a photo set the user says
    who is who, and the model's own idea of a face is a guess at a real person."""
    return name if _PLAIN.fullmatch(name.strip()) else "Person"


def character_names(boxed: list, omit=frozenset()) -> dict:
    """id(entry-box pair) -> the name a character goes by in both the main caption and
    their box: Character 1, 2... left to right with "characters" left out, else the find
    pass's name (its own, or a plain one like Woman1). Where two share a name, or the
    same plain word with different numbers, they are renumbered left to right."""
    chars = sorted((eb for eb in boxed if eb[0]["label"] == "character"),
                   key=lambda eb: eb[1][0] + eb[1][2])
    if "characters" in omit:
        return {id(eb): f"Character {n}" for n, eb in enumerate(chars, 1)}
    base = lambda eb: re.sub(r"\s*\d+$", "", eb[0]["name"].strip()) or "Character"
    names = [eb[0]["name"].strip() for eb in chars]
    counts, seen, out = {}, {}, {}
    for eb in chars:
        counts[base(eb).lower()] = counts.get(base(eb).lower(), 0) + 1
    clash = len(set(n.lower() for n in names)) < len(names)
    for eb in chars:
        name, key = eb[0]["name"].strip(), base(eb).lower()
        if counts[key] > 1 and (clash or name.lower() == key):
            seen[key] = seen.get(key, 0) + 1
            name = f"{base(eb)}{seen[key]}"
        out[id(eb)] = name
    return out


def box_prompt(label: str, name: str, omit=frozenset(), others=()) -> str:
    if label == "character":
        return character_box_prompt(name, omit, others)
    looks = "its appearance and pose" if "color" in omit else "its appearance, colours and pose"
    return (f"This is a close crop of one {label} ({name}) from a larger picture. Describe it "
            f"in one to three sentences: what it is, {looks} or position. Plain prose, no "
            f"lists." + _NO_PLACE.format("it") + FRANK + _box_rules(omit))


def text_box_prompt(text: str, omit=frozenset(), where: str = "") -> str:
    # The words go in the item's own text field; the caption is only how they look.
    looks = "font or lettering style, size" if "color" in omit else "font or lettering style, size, colour"
    return (f'This crop shows the words {quoted(text)}. In one or two sentences, describe how that '
            f'lettering looks ({looks}) and exactly where it is placed: what it is written on, '
            f'which part of that thing it is on, and whether it is straight, tilted, curved, '
            f'vertical or stacked in lines. Do not quote or repeat the words themselves.'
            + _box_rules(omit) + (" " + where if where else ""))


def unquoted(text: str) -> str:
    s = (text or "").strip()
    while len(s) >= 2 and s[0] in "\"'“" and s[-1] in "\"'”":
        s = s[1:-1].strip()
    return s


def one_line(text: str) -> str:
    """The words as one line: a space where a line broke, and a word hyphenated across a
    break kept whole. MOSS fills the box and wraps the words itself; line breaks in the
    text field made it jam the words either side of a break together (maintainer,
    2026-12-21)."""
    s = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", text or "")
    return re.sub(r"\s+", " ", s).strip()


def quoted(text: str) -> str:
    """The words on one line, wrapped in double quotes, as MOSS text fields are written."""
    return f'"{one_line(unquoted(text))}"'


def strip_words(caption: str, text: str) -> str:
    """The caption with the text item's own words (and their quotes) taken out."""
    out = caption
    for line in sorted({unquoted(text)} | set(unquoted(text).splitlines()), key=len, reverse=True):
        line = line.strip()
        if line:
            # exact case only, so ordinary prose ("the shop is open") survives
            out = re.sub(r"[\"'“”‘’]?(?<![\w-])" + re.escape(line) + r"(?![\w-])[\"'“”‘’]?",
                         "", out)
    out = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()
    return re.sub(r"^[,.;:\s]+", "", out)


def drop_quoting(caption: str, texts) -> str:
    """The caption without the sentences that quote any boxed words. The prompts ask for
    this too, but on a poster the model quotes them anyway (2026-12-18)."""
    out = caption
    for text in sorted(texts, key=len, reverse=True):
        words = r"\s+".join(re.escape(w) for w in unquoted(text).split())
        out = re.sub(r"[\"'“‘]" + words + r"[.,!?]?[\"'”’]", "\0", out, flags=re.I)
    if "\0" not in out:
        return caption
    kept = [p for p in re.split(r"(?<=[.!?\0])\s+(?=[A-Z])", out) if "\0" not in p]
    if kept:
        return " ".join(kept)
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", out.replace("\0", ""))).strip()


def _one_line(entry, box) -> bool:
    """Whether a text box fits one line of its words. A speech bubble or a whole block is
    far taller than its letters are wide, so it is already complete."""
    words = unquoted(entry["text"])
    return "\n" not in words and (box[3] - box[1]) * len(words) <= MAX_LINE_SHAPE * (box[2] - box[0])


def _near(a, b) -> bool:
    """Two single lines close enough to read as one block (gap under half a line)."""
    gap = 0.5 * min(a[3] - a[1], b[3] - b[1])
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


def merge_text(boxed: list) -> list:
    """Single lines of text that sit close together merged into one, words joined in
    reading order (top to bottom, then left to right), one box around them all. Whole
    blocks stay apart: two speech bubbles side by side are two boxes."""
    texts = [eb for eb in boxed if eb[0]["label"] == "text"]
    groups = [[eb] for eb in texts]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if any(_one_line(*a) and _one_line(*b) and _near(a[1], b[1])
                       for a in groups[i] for b in groups[j]):
                    groups[i] += groups.pop(j)
                    merged = True
                    break
            if merged:
                break
    out = [eb for eb in boxed if eb[0]["label"] != "text"]
    for g in groups:
        g.sort(key=lambda eb: (eb[1][1], eb[1][0]))
        box = [min(b[0] for _, b in g), min(b[1] for _, b in g),
               max(b[2] for _, b in g), max(b[3] for _, b in g)]
        words = "\n".join(unquoted(e["text"]) for e, _ in g)
        out.append(({"label": "text", "name": g[0][0]["name"], "text": words,
                     "bbox_2d": g[0][0]["bbox_2d"]}, box))
    return out


_CUT_FROM = re.compile(r"\s*[,;\u2013\u2014]\s*(?=(?:and|with|while|as|where|\w+ed|\w+ing)\b)", re.I)


def place_only(text: str, names=()) -> str:
    """The scene without what it says about the boxed characters. The prompts ask for this
    too, but on a comic page the model still lists the colours of their hair and clothes
    (2026-12-28). A sentence is cut back to the clause before the character comes up, or
    dropped when there is none."""
    if not names:
        return text
    about = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r"|characters?|protagonists?|"
                       r"figures?|hair|clothes|clothing|outfits?|attire)(?!\w)", re.I)
    kept = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        found = about.search(s)
        if found:
            cuts = [m.start() for m in _CUT_FROM.finditer(s, 0, found.start())]
            s = s[:cuts[-1]] + "." if cuts else ""
        if s:
            kept.append(s)
    return " ".join(kept)


def _place_colours(omit) -> str:
    # Asked for the colours, the model listed the characters' hair and clothes (2026-12-28).
    return "" if "color" in omit else (" Name only the colours of the place itself, never those "
                                       "of anyone's hair, skin, clothes or belongings.")


def summary_prompt(omit=frozenset(), mention=(), characters=()) -> str:
    parts = []
    parts.append("overall theme" if "background" in omit else "overall theme and setting")
    if "lighting" not in omit:
        parts.append("lighting")
    if "color" not in omit:
        parts.append("colours")
    covering = ", ".join(parts[:-1]) + ", and " + parts[-1]
    meta = "" if "style" in omit else (', "meta": a list of two to four words for the medium, art '
                                         'style and genre (for example bright comic, oil '
                                         'painting, anime)')
    also = (" Mention these in the caption too: " + ", ".join(mention) + ".") if mention else ""
    who = ""
    if characters:
        who = (" The characters (" + ", ".join(characters) + ") are described separately, "
               "so the caption is only about the place around them. Write it as if they had "
               "all stepped out of the picture: no people or creatures from that list, not how "
               "any character looks or what they wear, not what they are doing or holding, "
               "not their pose or expression, and nothing about figures, interaction or "
               "action." + _place_colours(omit))
    if "style" not in omit:
        who += (' The caption must not mention the medium or art style (for example comic, '
                'painting, photo or 3D render); those words go only in "meta".')
    return ('Describe this whole picture for an image generator. Reply with JSON only: '
            '{"caption": one paragraph covering ' + covering + meta +
            ', "canvas": "single" | "multi_panel" | "collage"}.' + who + also + FRANK
            + _rules(omit))


def _area(b) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inside_share(inner, outer) -> float:
    """How much of `inner` lies within `outer`, 0 to 1."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    a = _area(inner)
    return (ix * iy) / a if a else 0.0


def thin_objects(boxed: list, width: int, height: int):
    """Keep only large, central object boxes: drop ones mostly inside a character box,
    ones too small, and all but the MAX_OBJECTS largest. Returns (kept, dropped names)."""
    chars = [b for e, b in boxed if e["label"] == "character"]
    objects, dropped = [], []
    for eb in boxed:
        entry, box = eb
        if entry["label"] != "object":
            continue
        if any(_inside_share(box, c) >= INSIDE_CHARACTER for c in chars) \
                or _area(box) < MIN_OBJECT_SHARE * width * height:
            dropped.append(eb)
        else:
            objects.append(eb)
    objects.sort(key=lambda eb: _area(eb[1]), reverse=True)
    dropped += objects[MAX_OBJECTS:]
    gone = set(id(eb) for eb in dropped)
    # "Picture1, Picture2" are the find pass's own labels; the caption should say "Picture".
    names = list(dict.fromkeys(re.sub(r"(?<=[^\W\d])\d+$", "", eb[0]["name"].strip())
                               for eb in dropped))
    return [eb for eb in boxed if id(eb) not in gone], names


SUMMARY_PROMPT = summary_prompt()


class LayoutError(Exception):
    """A reply or draft that can't become a valid layout; the message says why."""


def _round16(v: float) -> int:
    return max(16, int(round(v / 16.0)) * 16)


def canvas_size(w: int, h: int) -> tuple:
    """The image's size scaled so its shorter side is MIN_SIDE, aspect kept, sides
    multiples of 16 (MIN_SIDE is one, so the shorter side lands on it exactly)."""
    scale = MIN_SIDE / float(min(w, h))
    return _round16(w * scale), _round16(h * scale)


def to_canvas_box(b, width: int, height: int):
    """A 0-1000 [x1,y1,x2,y2] box in canvas pixels, clamped; None when too small or reversed."""
    try:
        x1, y1, x2, y2 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None
    px = [round(x1 / 1000 * width), round(y1 / 1000 * height),
          round(x2 / 1000 * width), round(y2 / 1000 * height)]
    px = [min(max(px[0], 0), width), min(max(px[1], 0), height),
          min(max(px[2], 0), width), min(max(px[3], 0), height)]
    if px[2] - px[0] < MIN_BOX_PX or px[3] - px[1] < MIN_BOX_PX:
        return None
    return px


def text_canvas_box(b, width: int, height: int) -> list:
    """Like to_canvas_box for text, which is never dropped: a box too small to use is
    grown around its centre instead."""
    out = [0, 0, 0, 0]
    for axis, size in ((0, width), (1, height)):
        lo, hi = sorted(min(max(round(v / 1000 * size), 0), size) for v in (b[axis], b[axis + 2]))
        if hi - lo < MIN_BOX_PX:
            lo = min(max((lo + hi - MIN_BOX_PX) // 2, 0), size - MIN_BOX_PX)
            hi = lo + MIN_BOX_PX
        out[axis], out[axis + 2] = lo, hi
    return out


def _strip_thinking(text: str) -> str:
    """The reply after any thinking: up to a closing </think> (the template may hold
    the opening tag), and an unclosed <think> to the end (cut off by the budget)."""
    s = text or ""
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    return re.sub(r"<think>.*", "", s, flags=re.S)


def _json_sources(text: str) -> list:
    """Fenced code blocks first, then the whole reply with fences removed."""
    s = _strip_thinking(text)
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", s, flags=re.S)
    return fenced + [re.sub(r"```(?:json)?", "", s)]


def _json_values(src: str) -> list:
    """Every JSON object or list in `src`, left to right, none nested in another."""
    decoder = json.JSONDecoder()
    out, i = [], 0
    while i < len(src):
        if src[i] in "[{":
            try:
                value, end = decoder.raw_decode(src, i)
                out.append(value)
                i = end
                continue
            except ValueError:
                pass
        i += 1
    return out


def extract_json(text: str):
    """The first JSON object or list in a model reply (thinking and code fences ignored)."""
    for src in _json_sources(text):
        values = _json_values(src)
        if values:
            return values[0]
    raise LayoutError("the model's reply holds no JSON")


def _box_list(values: list):
    """The list of box entries among a reply's JSON values, or None."""
    for v in values:
        if isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
            return v
        if isinstance(v, dict) and "bbox_2d" in v:      # one object, or JSON Lines
            return [d for d in values if isinstance(d, dict) and "bbox_2d" in d]
        if isinstance(v, dict):
            inner = next((x for x in v.values() if isinstance(x, list) and x
                          and all(isinstance(e, dict) for e in x)), None)
            if inner is not None:
                return inner
            if v.get("items") == []:
                return []
    if any(isinstance(v, list) and not v for v in values):
        return []
    return None


def parse_find_reply(text: str) -> list:
    """The find pass's items: label, name, bbox_2d (0-1000) and text for text items."""
    data = None
    for src in _json_sources(text):
        data = _box_list(_json_values(src))
        if data is not None:
            break
    if data is None:
        raise LayoutError("the find reply holds no list of boxes")
    out = []
    for entry in data:
        if not isinstance(entry, dict) or entry.get("label") not in LABELS:
            continue
        box = entry.get("bbox_2d")
        if not (isinstance(box, list) and len(box) == 4
                and all(isinstance(v, (int, float)) for v in box)):
            continue
        if any(v > 1000 for v in box):
            raise LayoutError("boxes are not on the 0–1000 scale")
        item = {"label": entry["label"], "name": str(entry.get("name") or entry["label"]),
                "bbox_2d": list(box)}
        if entry["label"] == "text":
            words = str(entry.get("text") or "").strip()
            if not words:
                continue
            item["text"] = words
        out.append(item)
    return out


def listed_text(reply: str) -> list:
    """The words a find reply says it can read ("visible_text"), boxed or not."""
    for src in _json_sources(reply):
        for v in _json_values(src):
            if isinstance(v, dict) and isinstance(v.get("visible_text"), list):
                return [w.strip() for w in v["visible_text"] if isinstance(w, str) and w.strip()]
    return []


def _words(text: str) -> list:
    return re.findall(r"\w+", text.casefold()) or [text.strip()]


def unboxed_text(listed: list, entries: list) -> list:
    """The listed text no text entry holds. Words are used up as they match, so a word
    listed twice needs boxing twice; lines may be split or joined differently."""
    have = Counter(w for e in entries if e["label"] == "text" for w in _words(e["text"]))
    out = []
    for text in listed:
        need = Counter(_words(text))
        if need - have:
            out.append(text)
        else:
            have -= need
    return out


def parse_summary_reply(text: str) -> dict:
    data = None
    for src in _json_sources(text):
        data = next((v for v in _json_values(src) if isinstance(v, dict)), None)
        if data is not None:
            break
    if not isinstance(data, dict):
        raise LayoutError("the summary reply is not a JSON object")
    caption = str(data.get("caption") or "").strip()
    if not caption:
        raise LayoutError("the summary reply has no caption")
    raw = data.get("meta") or []
    if isinstance(raw, str):          # "bright comic, anime": a string, not a list
        raw = re.split(r"[,;\n]", raw)
    elif not isinstance(raw, list):
        raw = [raw]
    meta = [str(m).strip() for m in raw if str(m).strip()]
    canvas = data.get("canvas") if data.get("canvas") in CANVASES else "single"
    return {"caption": caption, "meta": meta, "canvas": canvas}


def build_draft(width: int, height: int, summary: dict, items: list) -> dict:
    return {"width": width, "height": height, "bbox_coord_space": "abs",
            "bbox_format": "xyxy", "summary": summary, "items": items}


def _text_ok(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def validate_draft(d) -> str:
    """"" when the extension's compile.js would accept the draft, else the first problem."""
    if not isinstance(d, dict):
        return "Draft must be a JSON object"
    unknown = sorted(set(d) - set(ROOT_KEYS))
    missing = sorted(set(ROOT_KEYS) - set(d))
    if unknown:
        return f"Layout draft: unknown fields {unknown}"
    if missing:
        return f"Layout draft: missing fields {missing}"
    w, h = d["width"], d["height"]
    for name, v in (("width", w), ("height", h)):
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0 and v % 16 == 0):
            return f"{name} must be a positive integer multiple of 16"
    if d["bbox_coord_space"] != "abs":
        return "Draft bbox_coord_space must be abs"
    if d["bbox_format"] != "xyxy":
        return "Draft bbox_format must be xyxy"
    s = d["summary"]
    if not isinstance(s, dict):
        return "summary must be an object"
    if sorted(set(s) - set(SUMMARY_KEYS)):
        return f"summary: unknown fields {sorted(set(s) - set(SUMMARY_KEYS))}"
    if not _text_ok(s.get("caption")):
        return "summary.caption must be nonempty text"
    if "canvas" in s and s["canvas"] not in CANVASES:
        return "summary.canvas must be single, multi_panel or collage"
    if "meta" in s and not (isinstance(s["meta"], list) and all(_text_ok(m) for m in s["meta"])):
        return "summary.meta must be a list of nonempty text"
    items = d["items"]
    if not (isinstance(items, list) and items):
        return "items must be a nonempty flat array"
    for i, item in enumerate(items):
        loc = f"items[{i}]"
        if not isinstance(item, dict):
            return f"{loc} must be an object"
        if sorted(set(item) - set(ITEM_KEYS)):
            return f"{loc}: unknown fields {sorted(set(item) - set(ITEM_KEYS))}"
        if item.get("label") not in LABELS:
            return f"{loc}.label must be object, character or text"
        if not _text_ok(item.get("caption")):
            return f"{loc}.caption must be nonempty text"
        if item["label"] == "text" and "text" not in item:
            return f"{loc}: text items require literal text"
        if "text" in item and not _text_ok(item["text"]):
            return f"{loc}.text must be nonempty text"
        if "tags" in item and not (isinstance(item["tags"], list)
                                   and all(_text_ok(t) for t in item["tags"])):
            return f"{loc}.tags must be a list of nonempty text"
        box = item.get("bbox")
        if not (isinstance(box, list) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
            return f"{loc}.bbox must be [x1,y1,x2,y2]"
        x1, y1, x2, y2 = box
        if not (x1 < x2 and y1 < y2):
            return f"{loc}.bbox must have positive width and height"
        if not (0 <= x1 and x2 <= w and 0 <= y1 and y2 <= h):
            return f"{loc}.bbox must lie inside the canvas ({w}x{h})"
    return ""


SPAN = 0.85     # a box this share of the canvas's width (height) runs right across (down) it


def placement(box, width: int, height: int) -> str:
    """Where a box sits, in words, for the end of its caption: MOSS treats the coordinates
    as a suggestion and follows words better (maintainer, 2026-12-22). Worked out from the
    box, never by the model, so the two always agree."""
    x, y = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
    wide, tall = (box[2] - box[0]) / width >= SPAN, (box[3] - box[1]) / height >= SPAN
    row = "top" if y < 0.36 else "bottom" if y > 0.64 else ""
    side = ("far left" if x < 0.15 else "left" if x < 0.4 else "just left of center" if x < 0.47
            else "far right" if x > 0.85 else "right" if x > 0.6
            else "just right of center" if x > 0.53 else "center")
    if wide and tall:
        return "Fills the whole image."
    if wide:
        return f"Across the {row or 'middle'} of the image, from left to right."
    if tall:
        row = ""
    if side.startswith("just"):
        where = f"{row.capitalize()} of the image, {side}" if row else f"{side.capitalize()} of the image"
    elif row:
        where = (f"{row.capitalize()} {side} of the image" if not side.startswith("far") else
                 f"{row.capitalize()} {side[4:]} of the image, near the {side[4:]} edge")
    else:
        where = f"{side.capitalize()}{'' if side == 'center' else ' side'} of the image"
    return where + (", from top to bottom." if tall else ".")


def with_placement(caption: str, box, width: int, height: int) -> str:
    """The caption with its box's placement as the last sentence."""
    caption = caption.strip()
    end = "" if re.search(r"[.!?][\"'”’)]*$", caption) else "."
    return f"{caption}{end} {placement(box, width, height)}"


def crop_rect(box, width: int, height: int, margin: float = 0.10) -> list:
    """The box widened by `margin` of its own size on each side, clamped to the canvas."""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return [max(0, int(x1 - mx)), max(0, int(y1 - my)),
            min(width, int(math.ceil(x2 + mx))), min(height, int(math.ceil(y2 + my)))]


def readable(crop):
    """The crop enlarged, aspect kept, so its shorter side is at least CROP_MIN_SIDE."""
    from PIL import Image
    w, h = crop.size
    if min(w, h) >= CROP_MIN_SIDE:
        return crop
    k = CROP_MIN_SIDE / float(min(w, h))
    return crop.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)


def _crop(image, box, width: int, height: int, margin: float = 0.10):
    """What is inside a canvas box, with a margin, cut from the picture and made readable."""
    sx, sy = image.size[0] / width, image.size[1] / height
    x1, y1, x2, y2 = crop_rect(box, width, height, margin)
    return readable(image.crop((int(x1 * sx), int(y1 * sy),
                                max(int(x1 * sx) + 1, int(round(x2 * sx))),
                                max(int(y1 * sy) + 1, int(round(y2 * sy))))))


def _text_views(image):
    """(picture, its [x1,y1,x2,y2] as shares of the whole): the full picture, then four
    overlapping close-ups, where small writing is big enough to notice."""
    iw, ih = image.size
    yield image, (0.0, 0.0, 1.0, 1.0)
    for y in (0.0, 1 - TILE_SHARE):
        for x in (0.0, 1 - TILE_SHARE):
            v = (x, y, x + TILE_SHARE, y + TILE_SHARE)
            yield readable(image.crop((int(v[0] * iw), int(v[1] * ih),
                                       int(round(v[2] * iw)), int(round(v[3] * ih))))), v


def _from_view(b, view):
    """A 0-1000 box in a view as a 0-1000 box in the whole picture; None when it touches a
    side the view was cut at, where the writing may carry on past the cut."""
    for n in range(4):
        cut = view[n] > 0.001 if n < 2 else view[n] < 0.999
        if cut and (b[n] <= 10 if n < 2 else b[n] >= 990):
            return None
    w, h = view[2] - view[0], view[3] - view[1]
    return [view[0] * 1000 + b[0] * w, view[1] * 1000 + b[1] * h,
            view[0] * 1000 + b[2] * w, view[1] * 1000 + b[3] * h]


def _add_unseen(boxed: list, extra: list) -> list:
    """`boxed` plus the text in `extra` it doesn't cover yet. An extra box that is mostly
    uncovered replaces the smaller ones inside it."""
    for eb in extra:
        if sum(_inside_share(eb[1], b) for _, b in boxed) < 0.5:
            boxed = [o for o in boxed if _inside_share(o[1], eb[1]) < 0.5] + [eb]
    return boxed


def _seen_text(found: list, view, width: int, height: int) -> list:
    """The text among a view's find entries, as entry-box pairs on the canvas."""
    out = []
    for entry in found:
        whole = _from_view(entry["bbox_2d"], view) if entry["label"] == "text" else None
        if whole:
            out.append((entry, text_canvas_box(whole, width, height)))
    return out


def _place_text(image, ask, listed: list, boxed: list, width: int, height: int, log) -> list:
    """`boxed` with a box added for every piece of listed text that has none: looked for by
    name in the whole picture, then in close-ups. What can't be found is logged, since a
    box in a made-up place would be wrong."""
    missing = unboxed_text(listed, [e for e, _ in boxed])
    texts = [eb for eb in boxed if eb[0]["label"] == "text"]
    for view, where in _text_views(image):
        if not missing:
            break
        log(f"[Layout] finding where this text is: {', '.join(missing)}")
        try:
            found = parse_find_reply(ask(view, text_locate_prompt(missing), FIND_TOKENS))
        except LayoutError as e:
            log(f"[Layout] that look gave no usable answer: {e}")
            continue
        seen = _seen_text(found, where, width, height)
        texts = _add_unseen(texts, seen)
        placed = {w for e, _ in seen for w in _words(e["text"])}
        missing = [m for m in missing if not set(_words(m)) <= placed]
    for text in missing:
        log(f"[Layout] {UNPLACED}: {quoted(text)}")
    return [eb for eb in boxed if eb[0]["label"] != "text"] + texts


def _text_caption(ask, image, box, width: int, height: int, words: str, omit, log,
                  where: str = "") -> str:
    """How a piece of text looks and what it sits on, from a crop wide enough to show that.
    Never empty: text always gets its box."""
    from core.caption_clean import clean_caption
    crop = _crop(image, box, width, height, margin=0.5)
    said = clean_caption(ask(crop, text_box_prompt(words, omit, where), BOX_TOKENS))
    caption = strip_words(said, words) or said
    if not caption:
        log(f"[Layout] the model did not describe {quoted(words)}; boxed without a description.")
    return caption or "Visible writing."


def _read_text(ask, crop, words: str) -> str:
    """The words in a crop, read closely; the first reading when the reply is unusable."""
    try:
        data = extract_json(ask(crop, text_read_prompt(words), BOX_TOKENS))
    except LayoutError:
        return unquoted(words)
    if not (isinstance(data, dict) and isinstance(data.get("text"), str)):
        return unquoted(words)
    return unquoted(data["text"])


def find_text(image, ask, width: int, height: int, log=print):
    """Every piece of writing, from a text-only look at the whole picture and four close-ups,
    as entry-box pairs on the canvas (not yet merged). None when no look gave an answer."""
    boxed, replies = [], 0
    for n, (view, where) in enumerate(_text_views(image), 1):
        log(f"[Layout] looking for text ({n}/5)…")
        try:
            found = parse_find_reply(ask(view, TEXT_FIND_PROMPT, FIND_TOKENS))
        except LayoutError as e:
            log(f"[Layout] that look gave no usable answer: {e}")
            continue
        replies += 1
        boxed = _add_unseen(boxed, _seen_text(found, where, width, height))
    return boxed if replies else None


# A panel box's caption, "Panel 2, the top right of the page: ...", or with no description
# "Panel 2, the top right of the page."
_PANEL_ITEM = re.compile(r"^(Panel|Vignette) (\d+), ([^:]*?)(?::|\.?$)")


def _panel_context(draft: dict):
    """box -> where-words for a text caption: on a panel or collage layout, which panel the
    box is in (read back from the panel boxes' own captions); elsewhere ""."""
    kind = draft["summary"].get("canvas")
    panels = []
    for i in draft["items"]:
        m = _PANEL_ITEM.match(i["caption"]) if i["label"] == "object" else None
        if m:
            panels.append((int(m.group(2)), i["bbox"], m.group(3)))
    if kind not in ("multi_panel", "collage") or not panels:
        return lambda box: ""
    from core.moss_panels import panel_where
    panels.sort()
    numbers = [n for n, _, _ in panels]
    boxes, phrases = [b for _, b, _ in panels], [p for _, _, p in panels]
    return lambda box: panel_where(box, boxes, phrases, [], kind, numbers)


def recheck_text(image, draft: dict, ask, omit=frozenset(), log=print):
    """The draft with its text boxes found and read again, and everything else left as it
    is (so hand edits survive). Text boxes already there are read again too: one with no
    writing in it goes, and one whose words were right keeps its caption. None, with the
    reason logged, when the recheck fails."""
    omit = frozenset(omit) - {"text"}     # asking for the text overrides leaving it out
    width, height = draft["width"], draft["height"]
    old = [i for i in draft["items"] if i["label"] == "text"]
    boxed = find_text(image, ask, width, height, log)
    if boxed is None:
        log("[Layout] the text recheck failed; the layout is unchanged.")
        return None
    boxed = _add_unseen(merge_text(boxed), [
        ({"label": "text", "name": "text", "text": i["text"], "bbox_2d": i["bbox"]}, i["bbox"])
        for i in old])
    boxed.sort(key=lambda eb: (eb[1][1], eb[1][0]))

    where = _panel_context(draft)
    texts = []
    for n, (entry, box) in enumerate(boxed, 1):
        crop = _crop(image, box, width, height)
        words = _read_text(ask, crop, entry["text"])
        if not words:
            log(f"[Layout] no writing there after all: {quoted(entry['text'])}")
            continue
        same = next((i for i in old if unquoted(i["text"]) == words
                     and max(_inside_share(i["bbox"], box), _inside_share(box, i["bbox"])) >= 0.5),
                    None)
        if same:
            item = {**same, "bbox": box}
            was = placement(same["bbox"], width, height)
            if same["caption"].endswith(was):     # the box may have moved
                item["caption"] = same["caption"][:-len(was)] + placement(box, width, height)
        else:
            context = where(box)
            caption = _text_caption(ask, image, box, width, height, words, omit, log,
                                    where=context)
            if not context:      # on a panel page the caption places it in its panel
                caption = with_placement(caption, box, width, height)
            item = {"label": "text", "caption": caption, "bbox": box, "text": quoted(words)}
        texts.append(item)
        log(f"[Layout] ({n}/{len(boxed)}) text: {quoted(words)}")

    # Newly boxed words must not also be quoted elsewhere, or they are drawn twice.
    words = [unquoted(i["text"]) for i in texts]
    clean = lambda caption: "\n".join(drop_quoting(line, words) or line
                                      for line in caption.split("\n"))
    items = []
    for i in draft["items"]:
        if i["label"] != "text":
            items.append({**i, "caption": clean(i["caption"])})
    first = next((n for n, i in enumerate(draft["items"]) if i["label"] == "text"), len(items))
    items[first:first] = texts
    out = {**draft, "items": items,
           "summary": {**draft["summary"], "caption": clean(draft["summary"]["caption"])}}
    problem = validate_draft(out)
    if problem:
        log(f"[Layout] the rechecked layout failed its check: {problem}")
        return None
    return out


def all_at_once(asks: list, at_once: int) -> list:
    """Each of `asks` called, their answers in the same order. `at_once` = how many questions
    the model can take together (the backend's own `at_once`)."""
    if at_once < 2:
        return [a() for a in asks]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(lambda a: a(), asks))


def _apply_picks(pick, names: dict, boxes: dict) -> dict:
    """Ask the picker who is who; picked characters' names become their initials in `names`.
    Returns id -> pick for the picked ones. Someone picked as an unknown man or woman only
    gets that name: they have no saved description, so their looks are still read."""
    keys = list(names)
    picks = picks_for(pick, [(names[k], boxes[k]) for k in keys])
    for i, p in picks.items():
        names[keys[i]] = known_tag(p)
    return {keys[i]: p for i, p in picks.items() if not p.get("unknown")}


def make_layout(image, ask, omit=frozenset(), log=print, think_find=False, pick=None,
                hint="", at_once: int = 1):
    """The two passes: find and box things, then describe each box and the whole
    picture. `ask(image, prompt, max_tokens) -> str` is the describe model; `omit` holds
    OMIT_KEYS to leave out. With `think_find` the model first notes who and what is in
    the picture, and places the boxes from those notes. Returns a valid draft, or None
    with the reason logged; boxes are never made up. `hint` goes to the passes that look for
    people; with it the model's own names for people are not used (plain_name)."""
    from core.caption_clean import clean_caption

    omit = frozenset(omit)
    unknown = omit - set(OMIT_KEYS)
    if unknown:
        raise ValueError(f"unknown leave-out option(s) {sorted(unknown)}; expected {OMIT_KEYS}")

    iw, ih = image.size
    width, height = canvas_size(iw, ih)
    try:
        notes = ""
        if think_find:
            log("[Layout] looking the picture over before finding boxes…")
            notes = _strip_thinking(ask(
                image, f"{NOTES_PROMPT}\n\n{hint}" if hint else NOTES_PROMPT, NOTES_TOKENS)).strip()
            log(f"[Layout] noted:\n{notes}" if notes else
                "[Layout] the model gave no notes; finding boxes without them.")
        reply = ask(image, find_prompt(notes, hint), FIND_TOKENS)
        found = parse_find_reply(reply)
    except LayoutError as e:
        log(f"[Layout] the find pass failed: {e}")
        return None
    if "text" in omit:
        found = [e for e in found if e["label"] != "text"]
    boxed = []
    for entry in found:
        place = text_canvas_box if entry["label"] == "text" else to_canvas_box
        box = place(entry["bbox_2d"], width, height)
        if box is None:
            log(f"[Layout] dropped a box too small to use: {entry['name']}")
            continue
        boxed.append((entry, box))
    if "text" not in omit:
        boxed = _place_text(image, ask, listed_text(reply), boxed, width, height, log)
    boxed = merge_text(boxed)
    boxed, folded = thin_objects(boxed, width, height)
    if folded:
        log(f"[Layout] left in the captions, not boxed: {', '.join(folded)}")
    if not boxed:
        log("[Layout] no usable boxes in this image; no layout written.")
        return None
    if len(boxed) > MAX_ITEMS:
        area = lambda eb: (eb[1][2] - eb[1][0]) * (eb[1][3] - eb[1][1])
        texts = [eb for eb in boxed if eb[0]["label"] == "text"]      # always kept
        rest = sorted((eb for eb in boxed if eb[0]["label"] != "text"), key=area, reverse=True)
        keep = set(id(eb) for eb in texts + rest[:max(0, MAX_ITEMS - len(texts))])
        log(f"[Layout] kept all the text and the largest other boxes: {len(keep)} of {len(boxed)}.")
        boxed = [eb for eb in boxed if id(eb) in keep]

    names = character_names(boxed, omit)
    order = {k: n for n, k in enumerate(names)}   # characters listed left to right
    boxed.sort(key=lambda eb: order.get(id(eb), -1))
    if hint:
        names = {k: plain_name(n) for k, n in names.items()}
        again = {}
        for k, n in names.items():       # two people must not share a word
            if n == "Person":
                again[n] = again.get(n, 0) + 1
                names[k] = f"Person{again[n]}"
    known = _apply_picks(pick, names, {id(eb): eb[1] for eb in boxed})

    # Boxed words live in their text box only: repeated in another caption, the generator
    # draws them a second time outside it.
    words = [e["text"] for e, _ in boxed if e["label"] == "text"]
    said = omit | {"text"} if words else omit

    # Every answer below stands on its own, so a model that can take several at once does.
    cast = [names[id(eb)] for eb in boxed if id(eb) in names]
    asks = []
    for eb in boxed:
        entry, box, name = eb[0], eb[1], names.get(id(eb))
        crop = _crop(image, box, width, height)
        if entry["label"] == "text":
            asks.append(partial(_text_caption, ask, image, box, width, height, entry["text"],
                                omit, log))
        else:
            others = [n for n in cast if n != name]
            asks.append(partial(ask, crop, box_prompt(entry["label"], name or entry["name"],
                                                      said, others), BOX_TOKENS))
        if name:
            asks.append(partial(ask, crop, character_face_prompt(name, said), BOX_TOKENS))
            asks.append(partial(ask, crop, outfit_prompt(name) if id(eb) in known else
                                character_looks_prompt(name, said), BOX_TOKENS))
    whole = lambda who: ask(image, summary_prompt(said, folded, who), SUMMARY_TOKENS)
    asks.append(partial(whole, cast))
    if cast:
        asks.append(partial(ask, image, gaze_prompt(
            [(names[id(eb)], placement(eb[1], width, height)) for eb in boxed if id(eb) in names],
            said), SUMMARY_TOKENS))
    log("[Layout] boxes found; writing about each one…")
    answers = all_at_once(asks, at_once)
    gaze = gaze_lines(answers.pop(), cast) if cast else {}
    replies = iter(answers)

    items, captioned, cast_looks = [], [], []
    for eb in boxed:
        (entry, box), name = eb, names.get(id(eb))
        caption = next(replies)
        face = face_line(next(replies)) if name else ""
        if name in gaze and "eyes closed" not in face:
            face = f"{face} {gaze[name]}".strip()
        looks = lasting_looks(drop_quoting(clean_caption(next(replies)), words), name) if name else ""
        if entry["label"] != "text":
            caption = bracketed(drop_quoting(clean_caption(caption), words), cast)
        if not caption:
            log(f"[Layout] no caption for {entry['name']}; box left out.")
            continue
        if name:
            caption = with_name(only_named(caption, [n for n in cast if n != name]), name)
            if face:
                caption += ("" if caption[-1] in ".!?" else ".") + " " + face
            captioned.append(name)
            if id(eb) in known:
                cast_looks.append(known_line(known[id(eb)], looks))
            elif looks:
                cast_looks.append(with_name(looks, name))
            else:
                log(f"[Layout] no description of how {name} looks.")
        item = {"label": entry["label"], "bbox": box,
                "caption": with_placement(caption, box, width, height)}
        if "text" in entry:
            item["text"] = quoted(entry["text"])
        items.append(item)
        log(f"[Layout] ({len(items)}/{len(boxed)}) {entry['label']}: {caption[:60]}")
    if not items:
        log("[Layout] no box got a caption; no layout written.")
        return None
    try:
        reply = next(replies)
        summary = parse_summary_reply(reply if captioned == cast else whole(captioned))
    except LayoutError as e:
        log(f"[Layout] the summary pass failed: {e}")
        return None
    summary["caption"] = drop_quoting(summary["caption"], words) or summary["caption"]
    summary["caption"] = place_only(summary["caption"], captioned) or summary["caption"]
    if cast_looks:   # one line per character, as the extension's Characters list writes them
        summary["caption"] = "\n".join([summary["caption"]] + cast_looks)
    if not summary["meta"] or "style" in omit:
        del summary["meta"]
    draft = build_draft(width, height, summary, items)
    problem = validate_draft(draft)
    if problem:
        log(f"[Layout] the layout failed its check: {problem}")
        return None
    return draft


def reference_data_url(image_path: str, width: int, height: int) -> str:
    """The picture at exactly the layout's canvas size, as a JPEG data URL, so the
    extension can put it under the boxes without resizing its canvas."""
    import base64
    import io
    from PIL import Image
    img = Image.open(image_path).convert("RGB").resize((width, height), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---- what kind of picture, before anything is boxed -------------------------

CANVAS_TOKENS = 256
CANVAS_PROMPT = (
    'Is this picture a single scene, a multi-panel comic page, or a collage? A multi-panel page '
    'is split into separate framed panels with borders or gutters between them, read in order. '
    'A collage puts several separate scenes or vignettes on one canvas, blended together without '
    'hard frames. Anything else, including a single scene with an inset or a border, is single.\n'
    'Reply with JSON only: {"canvas": "single" | "multi_panel" | "collage"}.')


def parse_canvas_reply(text: str) -> str:
    """The canvas a check reply names; "single" when it names none of CANVASES."""
    try:
        data = extract_json(text)
    except LayoutError:
        return "single"
    value = data.get("canvas") if isinstance(data, dict) else None
    return value if value in CANVASES else "single"


def layout_for(image, ask, canvas: str = "auto", omit=frozenset(), log=print,
               think_find: bool = False, pick=None, hint: str = "", at_once: int = 1):
    """The layout for a picture of any kind. With canvas "auto" the model says first whether
    it is a single scene, a multi-panel page or a collage; otherwise that is taken as given.
    Panels and collages go to core.moss_panels."""
    if canvas == "auto":
        canvas = parse_canvas_reply(ask(image, CANVAS_PROMPT, CANVAS_TOKENS))
        log(f"[Layout] this picture is: {canvas}")
    elif canvas not in CANVASES:
        raise ValueError(f"unknown canvas {canvas!r}; expected auto or one of {CANVASES}")
    if canvas in ("multi_panel", "collage"):
        from core.moss_panels import make_panel_layout
        return make_panel_layout(image, ask, canvas, omit=omit, log=log, pick=pick,
                                 think_find=think_find, hint=hint)
    draft = make_layout(image, ask, omit=omit, log=log, think_find=think_find, pick=pick,
                        hint=hint, at_once=at_once)
    if draft is not None:
        draft["summary"]["canvas"] = "single"
    return draft
