"""Picked cast characters (core/moss_cast.py) and how layouts use them."""
import sys
from pathlib import Path

from core import moss_cast as mc
from core import moss_layout as ml
from core import moss_panels as mpn

sys.path.insert(0, str(Path(__file__).parent))
from test_moss_layout import _FakeAsk, _image          # noqa: E402
from test_moss_panels import _PanelAsk                   # noqa: E402

MANDY = {"abbr": "MM", "name": "Mandy McKay", "description": "A tall woman with a black bob."}
TWO = ('[{"label":"character","name":"Woman1","bbox_2d":[50,100,400,900]},'
       '{"label":"character","name":"Man1","bbox_2d":[600,100,950,900]}]')


class _OutfitAsk(_FakeAsk):
    def __call__(self, image, prompt, max_tokens):
        if prompt.startswith("In one sentence, say only what"):
            self.prompts.append(prompt)
            return "She wears a red coat."
        return super().__call__(image, prompt, max_tokens)


def test_known_line_format():
    assert mc.known_line(MANDY, "She wears a red coat.") == (
        "(MM) Mandy McKay, A tall woman with a black bob. She wears a red coat.")
    assert mc.known_line(MANDY) == "(MM) Mandy McKay, A tall woman with a black bob."


def test_found_list():
    assert mc.found_list([("Woman1", [1, 2, 3, 4]), ("Man1", None)]) == [
        {"n": 1, "name": "Woman1", "bbox": [1, 2, 3, 4]}, {"n": 2, "name": "Man1", "bbox": None}]


def test_single_pick_uses_tag_and_saved_description():
    seen = []
    ask = _OutfitAsk(TWO)
    d = ml.make_layout(_image(), ask, log=lambda m: None,
                       pick=lambda found: seen.append(found) or {1: MANDY})
    assert [f["name"] for f in seen[0]] == ["Woman1", "Man1"]
    char = [i for i in d["items"] if i["label"] == "character"]
    assert char[0]["caption"].startswith("(MM)")
    lines = d["summary"]["caption"].split("\n")
    assert "(MM) Mandy McKay, A tall woman with a black bob. She wears a red coat." in lines
    assert not any(p.startswith("Here is (MM)") for p in ask.prompts)


def test_initials_always_bracketed():
    names = ["(WS)", "(MM)", "Man1"]
    assert mc.bracketed("WS hugs MM's arm; (WS) grins. Man1 reads NEWS.", names) == (
        "(WS) hugs (MM)'s arm; (WS) grins. Man1 reads NEWS.")


class _BareInitials(_OutfitAsk):
    def __call__(self, image, prompt, max_tokens):
        reply = super().__call__(image, prompt, max_tokens)
        if prompt.startswith("This is a close crop of one character (Man1)"):
            return "Man1 leans on MM, who is wearing a red coat."
        if prompt.startswith("Work out where"):
            return '{"gaze": [{"name": "MM", "looking_at": "Man1"}, {"name": "Man1", "looking_at": "MM"}]}'
        return reply


def test_boxes_mention_others_by_bracketed_initials_only():
    d = ml.make_layout(_image(), _BareInitials(TWO), log=lambda m: None, pick=lambda found: {1: MANDY})
    mandy, man = (i["caption"] for i in d["items"])
    assert "Looking at Man1." in mandy
    assert man.startswith("Man1 leans on (MM). Expression: ") and "Looking at (MM)." in man


def test_partial_picks():
    ask = _OutfitAsk(TWO)
    d = ml.make_layout(_image(), ask, log=lambda m: None, pick=lambda found: {1: MANDY})
    assert any(p.startswith("Here is Man1") for p in ask.prompts)
    assert d["summary"]["caption"].split("\n")[-1].startswith("Man1")


def test_empty_picks_same_as_no_picker():
    a = ml.make_layout(_image(), _OutfitAsk(TWO), log=lambda m: None)
    b = ml.make_layout(_image(), _OutfitAsk(TWO), log=lambda m: None, pick=lambda found: {})
    assert a == b


class _PanelOutfitAsk(_PanelAsk):
    def __call__(self, image, prompt, max_tokens):
        if prompt.startswith("In one sentence, say only what"):
            self.prompts.append(prompt)
            return "She wears a red coat."
        if prompt.startswith("This is Panel"):
            self.prompts.append(prompt)
            return '{"caption": "(MM) waves at (JB).", "setting": "a warehouse"}'
        return super().__call__(image, prompt, max_tokens)


def test_panel_pick_outfit_only_when_same():
    cast = ('{"cast": [{"name": "Woman1", "bbox_2d": [50,100,300,900], "same_outfit": true},'
            '{"name": "Man1", "bbox_2d": [700,100,950,900], "same_outfit": false}]}')
    jack = {"abbr": "JB", "name": "Jack Black", "description": "A broad man."}
    ask = _PanelOutfitAsk(cast=cast)
    d = mpn.make_panel_layout(_image(), ask, "multi_panel", log=lambda m: None,
                              pick=lambda found: {1: MANDY, 2: jack})
    first = next(i for i in d["items"] if i["label"] == "object")["caption"]
    assert first.endswith(": (MM) waves at (JB). (MM) Mandy McKay, A tall woman with a black "
                          "bob. She wears a red coat. (JB) Jack Black, A broad man.")
    assert "Mandy McKay" not in d["summary"]["caption"]
    panel = next(p for p in ask.prompts if p.startswith("This is Panel"))
    assert "(MM), (JB)" in panel and "Say what (JB) wears" in panel


def test_panel_fallback_passes_pick():
    seen = []
    mpn.make_panel_layout(_image(), _PanelAsk(panels='{"panels": []}'), "multi_panel",
                          log=lambda m: None, pick=lambda found: seen.append(found) or {})
    assert seen


def test_outfit_leaves_out_expression_and_held_things():
    from core.moss_cast import outfit_prompt
    assert "expression, pose, anything they hold" in outfit_prompt("(MR)")
