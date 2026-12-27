"""Tell a picture's boxed people apart by how they look, when no face settles it (no Qt).

Face matching needs a real, visible face: a drawn character, a turned head or a small
blurred one gives it nothing. Every set has solo pictures of its people though, and the
describe model can compare those with the people it boxed.

Asked "who is this?" the model puts a name on strangers too (measured 2026-12-26 on a real
set: 7 of 9). So it is asked the other way round, "which of these people is Janet?", and
only for people already known to be in the picture. Every question is asked twice with the
choices in opposite order; an answer that changes, or a box two people claim, settles nothing.
"""
import re
from pathlib import Path

ROW = 280              # the height of each row of pictures, in pixels
MAX_REFS = 3           # solo pictures shown for a person
MAX_CHOICES = 6        # more boxes than this in one row are too small to compare


def _row(images, labels):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=28)
    images = [i.resize((max(1, round(i.width * ROW / i.height)), ROW)) for i in images]
    out = Image.new("RGB", (sum(max(i.width, 150) + 14 for i in images), ROW + 40), "white")
    draw, x = ImageDraw.Draw(out), 0
    for image, label in zip(images, labels):
        draw.text((x + 4, 3), label, fill="black", font=font)
        out.paste(image, (x, 40))
        x += max(image.width, 150) + 14
    return out


def sheet(refs: list, choices: list):
    """One picture: the known person's solo pictures above, the numbered choices below."""
    from PIL import Image
    rows = [_row(refs, ["KNOWN PERSON"] + [""] * (len(refs) - 1)),
            _row(choices, [f"NUMBER {n}" for n in range(1, len(choices) + 1)])]
    out = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 16), "white")
    out.paste(rows[0], (0, 0))
    out.paste(rows[1], (0, rows[0].height + 16))
    return out


def question(count: int) -> str:
    numbers = ", ".join(str(n) for n in range(1, count + 1))
    return ("The top row shows one person or character, the same one in every picture. The "
            "bottom row shows numbered people from another picture. Clothes, pose and lighting "
            "change between pictures, so compare sex, age, build, face, hair colour and hair "
            f"style. Which number is the one in the top row? Reply with only the number: "
            f"{numbers}, or NONE if none of them is.")


def _choice(ask, refs, crops, question=question):
    """The index of the crop that shows the person in `refs`, or None."""
    said = re.search(r"\bNONE\b|\d+", ask(sheet(refs, crops), question(len(crops)), 20).upper())
    n = int(said.group()) if said and said.group() != "NONE" else 0
    return n - 1 if 1 <= n <= len(crops) else None


def which(ask, refs: list, crops: list):
    """The same, asked in both orders: None unless the answers agree."""
    first = _choice(ask, refs, crops)
    if first is None:
        return None
    second = _choice(ask, refs, crops[::-1])
    return first if second is not None and len(crops) - 1 - second == first else None


def _open(paths) -> list:
    from PIL import Image
    out = []
    for p in paths:
        if Path(p).is_file():
            with Image.open(p) as im:
                out.append(im.convert("RGB"))
    return out


def match(image, boxes: dict, people: dict, ask, log=print) -> dict:
    """{name: box number} for the people the looks settle. `boxes` is {number: [x1, y1,
    x2, y2]} in the picture's own pixels, `people` {name: [solo picture paths]}."""
    if not 2 <= len(boxes) <= MAX_CHOICES:
        return {}
    numbers = list(boxes)
    crops = [image.crop((int(b[0]), int(b[1]), max(int(b[0]) + 1, round(b[2])),
                         max(int(b[1]) + 1, round(b[3])))) for b in boxes.values()]
    claims = {}
    for name, paths in people.items():
        refs = _open(paths[:MAX_REFS])
        if not refs:
            log(f"[Layout] no solo picture of {name} to compare with.")
            continue
        got = which(ask, refs, crops)
        if got is None:
            log(f"[Layout] couldn't tell by looks which box is {name}.")
        else:
            claims.setdefault(numbers[got], []).append(name)
    out = {}
    for number, names in claims.items():
        if len(names) == 1:
            out[names[0]] = number
            log(f"[Layout] {names[0]} matched by looks, from their solo pictures.")
        else:
            log(f"[Layout] {' and '.join(names)} both look like the same box, so neither "
                f"was named.")
    return out


# ---- "Rerun names": one picture, and nothing else to think about ------------
#
# match() asks one question about each person. This asks one for each of their solo pictures,
# then turns it round and asks of each box which of the known people it is. No answer counts
# alone: the votes settle everyone together, and only a clear winner is named.

CLEAR = 2              # votes by which a person's box must beat every other way


def who_question(count: int) -> str:
    numbers = ", ".join(str(n) for n in range(1, count + 1))
    return ("The top row shows one person or character. The bottom row shows numbered people "
            "or characters whose names are known. Clothes, pose and lighting change between "
            "pictures, so compare sex, age, build, face, hair colour and hair style. Which "
            f"number is the one in the top row? Reply with only the number: {numbers}, or "
            "NONE if none of them is.")


def _ways(names: list, numbers: list):
    """Every way to give each name a box of its own, or none."""
    if not names:
        yield {}
        return
    for rest in _ways(names[1:], numbers):
        yield rest
        for n in numbers:
            if n not in rest.values():
                yield {names[0]: n, **rest}


def settle(votes: dict, sure: dict) -> dict:
    """{name: box} for the people the votes settle. `votes` and `sure` are {(name, box):
    count}; `sure` holds only the answers to "which box is this person?", since the question
    asked the other way round puts a name on strangers too."""
    names, numbers = sorted({n for n, _ in votes}), sorted({b for _, b in votes})
    scored = [(sum(votes.get(pair, 0) for pair in way.items()), way)
              for way in _ways(names, numbers)]
    top, best = max(scored, key=lambda s: s[0])
    return {n: b for n, b in best.items() if sure.get((n, b), 0) >= CLEAR
            and top - max(s for s, way in scored if way.get(n) != b) >= CLEAR}


def look_hard(image, boxes: dict, people: dict, ask, log=print) -> dict:
    """match(), taking its time over one picture. {name: box number}."""
    if not boxes or len(boxes) > MAX_CHOICES or len(people) > MAX_CHOICES:
        log("[Names] too many people in this picture to compare them.")
        return {}
    numbers = list(boxes)
    crops = [image.crop((int(b[0]), int(b[1]), max(int(b[0]) + 1, round(b[2])),
                         max(int(b[1]) + 1, round(b[3])))) for b in boxes.values()]
    refs, votes, sure = {}, {}, {}
    for name, paths in people.items():
        refs[name] = _open(paths)
        if not refs[name]:
            log(f"[Names] no solo picture of {name} to compare with.")
            del refs[name]
            continue
        for ref in refs[name]:
            for order in (numbers, numbers[::-1]):
                got = _choice(ask, [ref], [crops[numbers.index(n)] for n in order])
                if got is not None:
                    pair = (name, order[got])
                    votes[pair] = votes.get(pair, 0) + 1
                    sure[pair] = sure.get(pair, 0) + 1
    if len(refs) > 1:
        names = list(refs)
        for number, crop in zip(numbers, crops):
            for order in (names, names[::-1]):
                got = _choice(ask, [crop], [refs[n][0] for n in order], who_question)
                if got is not None:
                    pair = (order[got], number)
                    votes[pair] = votes.get(pair, 0) + 1
    out = settle(votes, sure) if votes else {}
    for name in refs:
        log(f"[Names] {name}: " + ("found." if name in out else "still can't tell."))
    return out
