import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.caption_clean import clean_caption

# Verbatim shape of a real Qwen3.5 9B reply (2026-12-12 test).
QWEN_REPLY = """<think>

</think>

**Formal Descriptive Caption:**

The image presents a minimalist, abstract geometric composition set against a dark background.

Emerging from the central nexus of these circles is a single, straight line segment.

—

*Note: While not explicitly labeled, the form strongly resembles a stylized radar sweep.*"""


def test_real_qwen_reply_loses_heading_note_and_think():
    out = clean_caption(QWEN_REPLY)
    assert out == ("The image presents a minimalist, abstract geometric composition set "
                   "against a dark background. Emerging from the central nexus of these "
                   "circles is a single, straight line segment.")


def test_plain_caption_is_untouched():
    text = "A woman in a red coat stands on a rainy street at night."
    assert clean_caption(text) == text


def test_inline_label_prefix_is_dropped():
    assert clean_caption("Caption: A cat on a sofa.") == "A cat on a sofa."
    assert clean_caption("**Caption:** A cat on a sofa.") == "A cat on a sofa."


def test_markdown_heading_line_is_dropped():
    assert clean_caption("## Description\nA cat on a sofa.") == "A cat on a sofa."


def test_trailing_note_paragraph_is_dropped():
    assert clean_caption("A cat on a sofa.\n\nNote: the image is low resolution.") == \
        "A cat on a sofa."
    assert clean_caption("A cat on a sofa.\n\n(Note: cropped.)") == "A cat on a sofa."


def test_everything_after_a_separator_is_dropped():
    assert clean_caption("A cat on a sofa.\n---\nAlternative: a kitten.") == "A cat on a sofa."


def test_bold_and_italic_markers_are_removed_but_words_kept():
    assert clean_caption("A **red** car and an *old* barn.") == "A red car and an old barn."


def test_wrapping_quotes_are_removed():
    assert clean_caption('"A cat on a sofa."') == "A cat on a sofa."


def test_a_sentence_ending_in_colon_inside_prose_is_kept():
    text = "She holds three things: a cup, a book and a pen."
    assert clean_caption(text) == text


def test_empty_stays_empty():
    assert clean_caption("") == ""
    assert clean_caption("<think>hmm</think>") == ""


def test_quoted_text_at_both_ends_is_kept():
    text = '"OPEN" is painted in red on the door, and the window sign reads "CLOSED"'
    assert clean_caption(text) == text


def test_quoted_text_inside_prose_is_kept():
    text = 'A poster with "NIGHT SHIFT" printed in bold white serif capitals across the top.'
    assert clean_caption(text) == text
