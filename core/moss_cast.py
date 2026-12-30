"""Characters picked from a MOSS cast file (.jbcast) for a layout (pure; no Qt).

The "Who's who" screen shows the characters a layout found; the user may name any of
them from a cast file. A picked character goes by their initials, "(MM)", in every box,
and their main-caption line is their saved description, as the extension writes it
("(MM) Mandy McKay, ..."). Anyone not picked is Unknown and described from the picture
(maintainer decision 2026-12-20: never guessed).

`pick(found) -> {n: {"abbr", "name", "description"}}` is the callback a layout calls with
found_list(...); it returns only the picked characters, keyed by their number.
"""
import re


def found_list(names_boxes) -> list:
    """[{"n", "name", "bbox"}] for the picker, numbered from 1 in the order given."""
    return [{"n": n, "name": name, "bbox": box} for n, (name, box) in enumerate(names_boxes, 1)]


def known_tag(p: dict) -> str:
    """"(MM)", or the plain name for someone without initials (a training set's people)."""
    return f"({p['abbr']})" if p["abbr"] else p["name"]


def bracketed(text: str, names) -> str:
    """The text with initials in brackets wherever the model left them off: "WS" -> "(WS)"
    for someone who goes by "(WS)" (maintainer decision 2026-12-29)."""
    for tag in names:
        if tag.startswith("(") and tag.endswith(")"):
            text = re.sub(rf"(?<![\w(]){re.escape(tag[1:-1])}(?![\w)])", lambda m: tag, text)
    return text


def known_line(p: dict, outfit: str = "") -> str:
    """Their main-caption line: the saved description, then what they wear here."""
    who = f"{known_tag(p)} {p['name']}" if p["abbr"] else p["name"]
    about, outfit = p["description"].strip(), outfit.strip()
    line = f"{who}, {about}" if about else f"{who}:" if outfit else who
    return f"{line} {outfit}" if outfit else line


def outfit_prompt(name: str) -> str:
    # Saved descriptions rarely cover clothing, so it is read from the picture.
    return (f'In one sentence, say only what {name} wears in this crop, or how undressed '
            f'they are, starting with "They wear" or "They are". Do not describe their body, '
            f'face, expression, pose, anything they hold or carry, or the setting. If anyone else is partly in the crop, describe only '
            f'{name}. Describe nudity plainly; never skip or soften it.')


def picks_for(pick, names_boxes) -> dict:
    """The picker's answer as {index from 0: pick}; {} without a picker."""
    if pick is None or not names_boxes:
        return {}
    answer = pick(found_list(names_boxes)) or {}
    return {int(n) - 1: p for n, p in answer.items() if 1 <= int(n) <= len(names_boxes)}


# The run script prints this, then the found file's path, and waits for one line on stdin:
# the picks as JSON ({"1": {...}}), or STOP. Kept here, not in the Qt process module,
# because the script runs in the backend's Python, which has no PySide6.
WHO_IS_WHO = "[Layout] WHO_IS_WHO "
STOP = "STOP"
# A set run's line for a picture the model looked at twice and could not box; the
# picture's path follows. core.caption_runner decides what happens to it.
NO_BOXES = "[Boxes] NO_BOXES "
