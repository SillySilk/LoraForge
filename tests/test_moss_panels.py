"""Panel and collage layouts (core/moss_panels.py)."""
from core import moss_panels as mp

# boxes copied from the extension's JSONscenes/Templates (1280 x 1280 pages)
THREE_ACROSS = [[24, 24, 427, 1256], [443, 24, 837, 1256], [853, 24, 1256, 1256]]
THREE_ROWS = [[24, 24, 1256, 427], [24, 443, 1256, 837], [24, 853, 1256, 1256]]
GRID = [[24, 24, 632, 632], [648, 24, 1256, 632], [24, 648, 632, 1256], [648, 648, 1256, 1256]]
SIDE_BY_SIDE = [[24, 24, 632, 1256], [648, 24, 1256, 1256]]
BIG_LEFT = [[24, 24, 632, 1256], [648, 24, 1256, 632], [648, 648, 1256, 1256]]
WIDE_TOP = [[24, 24, 1256, 632], [24, 648, 632, 1256], [648, 648, 1256, 1256]]
COLLAGE = [[80, 153, 702, 1127], [758, 80, 1200, 567], [758, 713, 1200, 1200]]


def _phrases(boxes, kind="multi_panel"):
    return [mp.place_phrase(b, boxes, 1280, 1280, kind) for b in boxes]


def test_three_across():
    assert _phrases(THREE_ACROSS) == ["the left third of the page", "the middle third of the page",
                                      "the right third of the page"]


def test_three_rows():
    assert _phrases(THREE_ROWS) == ["the top row of the page", "the middle row of the page",
                                    "the bottom row of the page"]


def test_grid_2x2():
    assert _phrases(GRID) == ["the top left of the page", "the top right of the page",
                              "the bottom left of the page", "the bottom right of the page"]


def test_side_by_side_halves():
    assert _phrases(SIDE_BY_SIDE) == ["the left half of the page", "the right half of the page"]


def test_big_left_two_right():
    assert _phrases(BIG_LEFT) == ["the large panel filling the left half of the page",
                                  "the top right of the page", "the bottom right of the page"]


def test_wide_top_two_below():
    assert _phrases(WIDE_TOP) == ["the wide panel across the top half of the page",
                                  "the bottom left of the page", "the bottom right of the page"]


def test_collage_one_large_two_small():
    assert _phrases(COLLAGE, "collage") == ["the large vignette on the left", "the upper right",
                                            "the lower right"]


def test_reading_order_big_left_two_right():
    left, tr, br = BIG_LEFT
    assert mp.reading_order([tr, br, left]) == [2, 0, 1]


def test_reading_order_grid():
    tl, tr, bl, br = GRID
    assert mp.reading_order([br, tl, bl, tr]) == [1, 3, 2, 0]


def test_number_word():
    assert (mp.number_word(3), mp.number_word(12)) == ("three", "12")


# ---- prompts and parsers ----------------------------------------------------

import pytest
from core.moss_layout import LayoutError


def test_parse_panel_reply_fenced():
    reply = 'Here:\n```json\n{"panels": [{"bbox_2d": [0, 0, 500, 1000]}, {"bbox_2d": [500, 0, 1000, 1000]}]}\n```'
    assert mp.parse_panel_reply(reply) == [[0, 0, 500, 1000], [500, 0, 1000, 1000]]


def test_parse_panel_reply_rejects_pixels():
    with pytest.raises(LayoutError):
        mp.parse_panel_reply('{"panels": [{"bbox_2d": [0, 0, 1280, 1280]}]}')


def test_parse_cast_reply_defaults_same_outfit():
    cast = mp.parse_cast_reply('{"cast": [{"name": "Mandy", "bbox_2d": [0, 0, 300, 900]},'
                               '{"name": "Jack", "bbox_2d": [500, 0, 900, 900], "same_outfit": false}]}')
    assert cast == [{"name": "Mandy", "bbox_2d": [0, 0, 300, 900], "same_outfit": True},
                    {"name": "Jack", "bbox_2d": [500, 0, 900, 900], "same_outfit": False}]


def test_panel_caption_prompt_outfit_only_for_changing():
    p = mp.panel_caption_prompt("multi_panel", 2, "the top right of the page",
                                ["Mandy", "Jack"], ["Mandy"])
    assert p.startswith("This is Panel 2")
    outfit = p[p.index("Say what"):]
    assert "Mandy" in outfit and "Jack" not in outfit


def test_panel_caption_prompt_collage():
    assert mp.panel_caption_prompt("collage", 1, "the upper right", [], []).startswith("This is Vignette 1")


def test_panel_caption_prompt_omit_background_drops_setting():
    assert '"setting"' in mp.panel_caption_prompt("multi_panel", 1, "x", [], [])
    assert '"setting"' not in mp.panel_caption_prompt("multi_panel", 1, "x", [], [],
                                                      omit={"background"})


def test_parse_panel_caption_json_and_plain_text():
    assert mp.parse_panel_caption('{"caption": "Mandy waves.", "setting": "a warehouse"}') == {
        "caption": "Mandy waves.", "setting": "a warehouse"}
    assert mp.parse_panel_caption("Mandy waves at Jack.") == {"caption": "Mandy waves at Jack.",
                                                               "setting": ""}


# ---- make_panel_layout ------------------------------------------------------

import json as _json

from core import moss_layout as ml

THIRDS = '{"panels": [{"bbox_2d": [0,0,330,1000]}, {"bbox_2d": [335,0,665,1000]}, {"bbox_2d": [670,0,1000,1000]}]}'


def _image(w=900, h=900):
    from PIL import Image
    return Image.new("RGB", (w, h), (120, 90, 60))


class _PanelAsk:
    """Replies by prompt kind; records every prompt."""

    def __init__(self, panels=THIRDS, cast=None, text_items=(), canvas_words="multi_panel"):
        self.panels = panels
        self.cast = cast if cast is not None else (
            '{"cast": [{"name": "Mandy", "bbox_2d": [50,100,300,900], "same_outfit": true},'
            '{"name": "Jack", "bbox_2d": [700,100,950,900], "same_outfit": true}]}')
        self.text_items = list(text_items)
        self.prompts = []

    def __call__(self, image, prompt, max_tokens):
        self.prompts.append(prompt)
        if prompt.startswith("Box every"):
            return self.panels
        if prompt.startswith("List every character"):
            return self.cast
        if prompt.startswith("Find every piece of writing"):
            # only the whole-picture look (900 x 900) reports text
            return _json.dumps({"items": self.text_items if image.size == (900, 900) else []})
        if prompt.startswith("Read the writing"):
            return '{"text": "%s"}' % self.text_items[0]["text"] if self.text_items else '{"text": ""}'
        if prompt.startswith("This crop shows"):
            return "Bold black letters in a white speech bubble."
        if prompt.startswith("This is Panel") or prompt.startswith("This is Vignette"):
            return '{"caption": "Mandy waves at Jack.", "setting": "a warehouse"}'
        if prompt.startswith("Here is "):
            return prompt.split('"')[1] + " is tall, in a green apron."
        if prompt.startswith("Describe this whole"):
            return ('{"frame": "Thin black borders and white gutters.", "setting": "The scene is '
                    'set in a warehouse.", "caption": "A tense, moody evening.", "meta": ["comic"]}')
        if prompt.startswith("Find every character"):   # the single pipeline
            return '[{"label":"character","name":"cook","bbox_2d":[100,100,500,900]}]'
        return "A close look."


def _items(d, label):
    return [i for i in d["items"] if i["label"] == label]


def test_three_panel_page():
    d = mp.make_panel_layout(_image(), _PanelAsk(), "multi_panel", log=lambda m: None)
    panels = _items(d, "object")
    assert len(panels) == 3
    assert panels[0]["caption"].startswith("Panel 1, the left third of the page: ")
    assert panels[2]["caption"].startswith("Panel 3, the right third of the page: ")
    s = d["summary"]
    assert s["caption"].startswith("A comic page with three panels.")
    assert "read in order from panel 1 to panel 3" in s["caption"]
    assert "The scene is set in a warehouse." in s["caption"]
    # each character is described in the panels they are in, and never in the main caption
    assert panels[0]["caption"].endswith(": Mandy waves at Jack. Mandy is tall, in a green "
                                         "apron. Jack is tall, in a green apron.")
    assert "green apron" not in s["caption"] and "\n" not in s["caption"]
    assert s["caption"].endswith("Exactly two characters appear on this comic page.")
    assert s["canvas"] == "multi_panel" and s["meta"] == ["comic"]
    assert ml.validate_draft(d) == ""


def test_collage_wording():
    collage = ('{"panels": [{"bbox_2d": [60,120,550,880]}, {"bbox_2d": [590,60,940,440]},'
               '{"bbox_2d": [590,560,940,940]}]}')
    d = mp.make_panel_layout(_image(), _PanelAsk(panels=collage), "collage", log=lambda m: None)
    assert _items(d, "object")[0]["caption"].startswith("Vignette 1, the large vignette on the left: ")
    assert d["summary"]["caption"].startswith("A collage of three vignettes on one canvas.")
    assert "read in order" not in d["summary"]["caption"]
    assert d["summary"]["canvas"] == "collage"


def test_outfit_changes_go_to_panels():
    ask = _PanelAsk(cast='{"cast": [{"name": "Mandy", "bbox_2d": [50,100,300,900], "same_outfit": false}]}')
    mp.make_panel_layout(_image(), ask, "multi_panel", log=lambda m: None)
    looks = next(p for p in ask.prompts if p.startswith("Here is Mandy"))
    assert "do not describe their clothing" in looks
    for p in (p for p in ask.prompts if p.startswith("This is Panel")):
        assert "Say what Mandy wears" in p


def test_text_in_panel_context():
    # straddles panels 1 (330-...) and 2: 60% of it lies in panel 2
    bubble = {"label": "text", "name": "bubble", "bbox_2d": [270, 100, 420, 200], "text": "Hello there"}
    ask = _PanelAsk(text_items=[bubble])
    d = mp.make_panel_layout(_image(), ask, "multi_panel", log=lambda m: None)
    crop_prompt = next(p for p in ask.prompts if p.startswith("This crop shows"))
    assert "It is in Panel 2" in crop_prompt
    texts = _items(d, "text")
    assert [t["text"] for t in texts] == ['"Hello there"']
    assert d["items"][-1]["label"] == "text"        # text boxes sit on top of the panels


def test_too_few_panels_falls_back_to_single():
    logs = []
    d = mp.make_panel_layout(_image(), _PanelAsk(panels='{"panels": [{"bbox_2d": [0,0,1000,1000]}]}'),
                             "multi_panel", log=logs.append)
    assert any("fewer than two panels" in m for m in logs)
    assert _items(d, "character")


def test_no_character_boxes_in_panel_mode():
    d = mp.make_panel_layout(_image(), _PanelAsk(), "multi_panel", log=lambda m: None)
    assert not _items(d, "character")


def test_panel_where_names_panel_and_people():
    panels = [[0, 0, 300, 900], [300, 0, 600, 900]]
    w = mp.panel_where([250, 10, 400, 100], panels, ["the left half", "the right half"],
                       [["Mandy"], ["Mandy", "Jack"]], "multi_panel")
    assert w.startswith("It is in Panel 2 (the right half), where Mandy and Jack are.")


class _NoTextAsk(_PanelAsk):
    def __call__(self, image, prompt, max_tokens):
        if prompt.startswith("Find every piece of writing"):
            self.prompts.append(prompt)
            return "no idea"
        return super().__call__(image, prompt, max_tokens)


def test_failed_text_search_is_reported():
    logs = []
    d = mp.make_panel_layout(_image(), _NoTextAsk(), "multi_panel", log=logs.append)
    assert d is not None
    assert any("the text search failed" in m for m in logs)


class _AbsentAsk(_PanelAsk):
    """Panel 2 shows nobody."""

    def __call__(self, image, prompt, max_tokens):
        if prompt.startswith("This is Panel 2"):
            self.prompts.append(prompt)
            return '{"caption": "An empty doorway.", "setting": "a warehouse"}'
        return super().__call__(image, prompt, max_tokens)


def test_character_described_only_where_present():
    d = mp.make_panel_layout(_image(), _AbsentAsk(), "multi_panel", log=lambda m: None)
    panels = _items(d, "object")
    assert panels[1]["caption"] == "Panel 2, the middle third of the page: An empty doorway."
    assert "Mandy is tall" in panels[0]["caption"] and "Mandy is tall" in panels[2]["caption"]


def test_no_cast_no_head_count():
    d = mp.make_panel_layout(_image(), _PanelAsk(cast='{"cast": []}'), "multi_panel",
                             log=lambda m: None)
    assert "characters appear" not in d["summary"]["caption"]


def test_page_caption_leaves_the_characters_out():
    from core.moss_panels import panel_summary_prompt
    with_cast = panel_summary_prompt("multi_panel", [], characters=["Woman1"])
    assert "stepped out of the picture" in with_cast
    assert "only the colours of the place itself" in with_cast
    assert "stepped out" not in panel_summary_prompt("multi_panel", [])
