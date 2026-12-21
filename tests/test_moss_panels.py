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
