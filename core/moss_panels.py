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
