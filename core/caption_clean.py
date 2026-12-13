"""Strip chat-model wrapping from a describe caption (pure; no Qt).

General instruction models (Qwen and friends) answer like a chat assistant: a bold
"**Formal Descriptive Caption:**" heading first, a "*Note: ...*" aside after a dash
line at the end, markdown emphasis in between. Every bit of that would be trained
into the LoRA as if it were part of the picture. The describe instruction already
asks for the bare caption; this is the safety net for when a model ignores it.
"""
import re

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
# A line made only of a separator: ---, ***, ___, — or –, possibly repeated.
_SEPARATOR_RE = re.compile(r"^\s*(?:[-*_]{3,}|[—–]+)\s*$")
# A markdown heading line.
_HEADING_RE = re.compile(r"^\s*#{1,6}\s")
# A short label ending in a colon, optionally bold/italic: "**Formal Descriptive
# Caption:**", "Caption:", "Description -". Nothing but the label on the line.
_LABEL_LINE_RE = re.compile(r"^\s*[*_]*\s*[\w][\w '/()-]{0,48}:\s*[*_]*\s*$")
# The same label at the head of a line that carries the caption after it.
_LABEL_PREFIX_RE = re.compile(
    r"^\s*[*_]*\s*(?:[\w' ]{0,30}\s)?(?:caption|description|prompt)\s*:\s*[*_]*\s*", re.I)
# A paragraph that is an aside rather than description.
_NOTE_RE = re.compile(r"^\s*[*_(\[]*\s*(?:note|notes|disclaimer|alternative|alt)\b\s*[:.-]",
                      re.I)
_EMPHASIS_RE = re.compile(r"(\*{1,3}|_{2,3})(?=\S)(.+?)(?<=\S)\1")


def clean_caption(text: str) -> str:
    """The caption as one plain paragraph, with headings, notes and markdown removed."""
    text = _THINK_RE.sub("", text or "")
    text = text.replace("<think>", "").replace("</think>", "")

    # Everything after a separator line is an afterthought, never the caption.
    kept = []
    for line in text.splitlines():
        if _SEPARATOR_RE.match(line) and any(k.strip() for k in kept):
            break
        # Headings and bare labels are their own lines, never part of a sentence.
        if _HEADING_RE.match(line) or _LABEL_LINE_RE.match(line):
            line = ""
        kept.append(line)

    paragraphs, current = [], []
    for line in kept + [""]:
        if line.strip():
            current.append(line.strip())
        elif current:
            paragraphs.append(" ".join(current))
            current = []

    body = []
    for para in paragraphs:
        if _SEPARATOR_RE.match(para) or _HEADING_RE.match(para):
            continue
        if _LABEL_LINE_RE.match(para):
            continue
        if _NOTE_RE.match(para):
            if body:
                break          # a trailing note: drop it and anything after
            continue
        body.append(para)

    out = " ".join(body)
    out = _LABEL_PREFIX_RE.sub("", out, count=1)
    out = _EMPHASIS_RE.sub(r"\2", out)
    out = re.sub(r"\s+", " ", out).strip()
    # A caption wrapped whole in quotes loses them; one that merely starts and ends
    # with quoted text ("OPEN" is painted ... reads "CLOSED") keeps every quote.
    if (len(out) >= 2 and out[0] in "\"“" and out[-1] in "\"”"
            and not any(q in out[1:-1] for q in "\"“”")):
        out = out[1:-1].strip()
    return out
