"""MOSS Layout draft core: canvas size, box conversion, reply parsing, draft checks."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from core import moss_layout as ml

# Where the MOSS Layout extension lives on this PC (its javascript/ folder is read);
# the compile.js cross-check is skipped when it isn't set.
EXT_JS = Path(os.environ.get("MOSS_LAYOUT_EXT", "")) / "javascript"


def _draft(**over):
    d = ml.build_draft(
        1024, 768,
        {"caption": "A watercolor park scene.", "meta": ["watercolor"], "canvas": "single"},
        [{"label": "character", "caption": "A girl in a red coat.", "bbox": [10, 20, 300, 400]},
         {"label": "text", "caption": "A sign reading OPEN.", "text": "OPEN",
          "bbox": [500, 100, 700, 200]}])
    d.update(over)
    return d


def test_canvas_size_square():
    assert ml.canvas_size(2000, 2000) == (1280, 1280)
    assert ml.canvas_size(512, 512) == (1280, 1280)


def test_canvas_size_short_side_is_1280():
    assert ml.canvas_size(1536, 1024) == (1920, 1280)
    assert ml.canvas_size(768, 1344) == (1280, 2240)


def test_canvas_size_keeps_aspect():
    w, h = ml.canvas_size(1536, 1024)
    assert w % 16 == 0 and h % 16 == 0
    assert abs(w / h - 1.5) / 1.5 < 0.02


def test_canvas_size_tiny_and_wide():
    for size in ((40, 40), (4000, 100)):
        w, h = ml.canvas_size(*size)
        assert w >= 16 and h >= 16 and w % 16 == 0 and h % 16 == 0


def test_to_canvas_box_scales_and_clamps():
    assert ml.to_canvas_box([0, 0, 500, 1000], 1024, 768) == [0, 0, 512, 768]
    assert ml.to_canvas_box([900, 900, 1000, 1000], 1024, 1024) == [922, 922, 1024, 1024]


def test_to_canvas_box_drops_tiny_and_reversed():
    assert ml.to_canvas_box([10, 10, 15, 900], 1024, 1024) is None
    assert ml.to_canvas_box([500, 500, 400, 600], 1024, 1024) is None


def test_parse_find_reply_fenced_and_chatty():
    reply = ('<think>x</think>Sure!\n```json\n'
             '[{"label":"character","name":"girl","bbox_2d":[1,2,300,400]}]\n```')
    items = ml.parse_find_reply(reply)
    assert len(items) == 1 and items[0]["label"] == "character"


def test_parse_find_reply_with_the_text_check_first():
    reply = ('```json\n{"visible_text": ["OPEN"], "items": ['
             '{"label":"text","name":"sign","bbox_2d":[1,2,300,400],"text":"OPEN"}]}\n```')
    assert [i["text"] for i in ml.parse_find_reply(reply)] == ["OPEN"]
    assert ml.parse_find_reply('{"visible_text": [], "items": []}') == []


def test_parse_find_reply_rejects_pixel_coords():
    reply = '[{"label":"object","name":"car","bbox_2d":[10,10,1500,900]}]'
    with pytest.raises(ml.LayoutError) as e:
        ml.parse_find_reply(reply)
    assert "0–1000" in str(e.value)


def test_parse_find_reply_drops_unknown_labels():
    reply = ('[{"label":"sky","name":"sky","bbox_2d":[0,0,1000,300]},'
             '{"label":"object","name":"cup","bbox_2d":[100,100,300,300]}]')
    assert [i["label"] for i in ml.parse_find_reply(reply)] == ["object"]


def test_parse_summary_reply_defaults_bad_canvas():
    s = ml.parse_summary_reply('{"caption":"A poster.","meta":["poster"],"canvas":"poster"}')
    assert s == {"caption": "A poster.", "meta": ["poster"], "canvas": "single"}


def test_validate_draft_ok_and_errors():
    assert ml.validate_draft(_draft()) == ""
    assert "multiple of 16" in ml.validate_draft(_draft(width=1000))
    bad_text = _draft()
    del bad_text["items"][1]["text"]
    assert "text items require" in ml.validate_draft(bad_text)
    outside = _draft()
    outside["items"][0]["bbox"] = [10, 20, 1100, 400]
    assert "inside the canvas" in ml.validate_draft(outside)


@pytest.mark.skipif(not (shutil.which("node") and os.environ.get("MOSS_LAYOUT_EXT")
                         and EXT_JS.is_dir()),
                    reason="needs node and MOSS_LAYOUT_EXT (the extension folder)")
def test_draft_compiles_in_extension_js(tmp_path):
    draft_file = tmp_path / "draft.json"
    draft_file.write_text(json.dumps(_draft()), encoding="utf-8")
    script = (
        "const fs=require('fs'),vm=require('vm'),path=require('path');"
        "const ctx=vm.createContext({});"
        "for (const f of ['fields.js','compile.js'])"
        " vm.runInContext(fs.readFileSync(path.join(process.argv[1],f),'utf8'),ctx);"
        "process.stdout.write(ctx.mlCompilePrompt(fs.readFileSync(process.argv[2],'utf8')));")
    out = subprocess.run(["node", "-e", script, str(EXT_JS), str(draft_file)],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    assert "abs_centralized" in out.stdout


# ---- two-pass make_layout ---------------------------------------------------

def _image(w=800, h=600):
    from PIL import Image
    return Image.new("RGB", (w, h), (120, 90, 60))


class _FakeAsk:
    """Replies by prompt kind; records every prompt it was asked."""

    def __init__(self, find_reply):
        self.find_reply = find_reply
        self.prompts = []

    def __call__(self, image, prompt, max_tokens):
        self.prompts.append(prompt)
        self.sizes = getattr(self, "sizes", []) + [image.size]
        if prompt.startswith("Find every"):
            return self.find_reply
        if prompt.startswith("Describe this whole picture"):
            return '{"caption": "A cosy watercolor kitchen.", "meta": ["watercolor"], "canvas": "single"}'
        if prompt.startswith("Here is "):
            return "Tall, in a green apron."
        if prompt.startswith("Look only at the face"):
            return '{"seen": "front", "brows": "Raised", "mouth": "wide grin", "feeling": ""}'
        if prompt.startswith("Work out where"):
            return ('{"gaze": [{"name": "left", "looking_at": "right"}, '
                    '{"name": "right", "looking_at": "the viewer"}]}')
        return "A close look at this part of the picture."


def test_make_layout_with_fake_ask():
    ask = _FakeAsk('[{"label":"character","name":"cook","bbox_2d":[100,100,500,900]},'
                   '{"label":"text","name":"sign","bbox_2d":[600,50,900,200],"text":"OPEN"}]')
    img = _image()
    d = ml.make_layout(img, ask)
    assert ml.validate_draft(d) == ""
    assert len(d["items"]) == 2
    assert next(i for i in d["items"] if i["label"] == "text")["text"] == '"OPEN"'
    assert (d["width"], d["height"]) == ml.canvas_size(*img.size)


def _box_prompts(ask):
    return [p for p in ask.prompts
            if not p.startswith(("Find every", "Describe this whole picture"))]


def _looks_prompts(ask):
    return [p for p in ask.prompts if p.startswith("Here is ")]


def _summary_prompt(ask):
    return next(p for p in ask.prompts if p.startswith("Describe this whole picture"))


_TWO_CHARS_AND_TEXT = ('[{"label":"character","name":"right","bbox_2d":[600,0,1000,1000]},'
                       '{"label":"character","name":"left","bbox_2d":[0,0,400,1000]},'
                       '{"label":"text","name":"sign","bbox_2d":[420,0,580,200],"text":"OPEN"}]')


def test_omit_characters_keeps_clothing_drops_physical_features():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask, omit={"characters"})
    chars = [i for i in d["items"] if i["label"] == "character"]
    assert [i["caption"].split(":")[0] for i in chars] == ["Character 1", "Character 2"]
    assert chars[0]["bbox"][0] < chars[1]["bbox"][0]
    assert all("A close look at this part of the picture. " in i["caption"] for i in chars)
    char_prompts = [p for p in _box_prompts(ask) if p.startswith("This is a close crop of one character")]
    assert len(char_prompts) == 2
    assert '"Character 1"' in char_prompts[0] and '"Character 2"' in char_prompts[1]
    summary = _summary_prompt(ask)
    assert "Character 1, Character 2" in summary
    looks = _looks_prompts(ask)
    assert len(looks) == 2 and all("only what they wear" in p for p in looks)
    assert all("hair" not in p.split("do not describe their physical", 1)[0] for p in looks)
    assert d["summary"]["caption"].splitlines()[1:] == [
        "Character 1: Tall, in a green apron.", "Character 2: Tall, in a green apron."]


def test_looks_in_main_caption_actions_in_boxes():
    """Appearance goes in the main caption only, actions in the box only, so the
    generator isn't told the same character twice."""
    ask = _FakeAsk('[{"label":"character","name":"Marge Simpson","bbox_2d":[100,0,500,1000]}]')
    d = ml.make_layout(_image(), ask)
    box = next(p for p in _box_prompts(ask) if "one character" in p)
    assert '"Marge Simpson"' in box and "only what they are doing" in box
    assert "clothing" in box.split("Do not", 1)[1] and "setting" in box.split("Do not", 1)[1]
    summary = _summary_prompt(ask)
    assert "Marge Simpson" in summary and "described separately" in summary
    assert "how any character looks" in summary and "what they are" in summary
    looks = _looks_prompts(ask)
    assert len(looks) == 1 and '"Marge Simpson"' in looks[0]
    assert "hair" in looks[0] and "clothing" in looks[0]
    assert "Do not say what they are doing" in looks[0]
    assert ml.ONLY_LASTING in looks[0] and "never mention a smile" in looks[0]
    assert d["items"][0]["caption"].startswith("Marge Simpson: ")
    assert d["summary"]["caption"] == ("A cosy watercolor kitchen.\n"
                                       "Marge Simpson: Tall, in a green apron.")


@pytest.mark.parametrize("said, kept", [
    ("Man3 has brown hair. He is in a grey suit with a white shirt, and he holds a closed "
     "black umbrella in his right hand.",
     "Man3 has brown hair. He is in a grey suit with a white shirt."),
    ("Man3 has brown hair. He is holding a lantern.", "Man3 has brown hair."),
    ("Man3 is smiling. He wears a red coat while carrying a bag.", "He wears a red coat."),
    ("Man3 has a round face with a wide, toothy grin and large eyes.",
     "Man3 has a round face and large eyes."),
    ("Man3 has large eyes and a wide, toothy grin.", "Man3 has large eyes."),
    ("He wears a suit over a white shirt, with a black umbrella held in his right hand.",
     "He wears a suit over a white shirt."),
    ("He is in a grey suit, and his hands are empty at his sides.", "He is in a grey suit."),
    ("He has a scar and a gold ring, with dark trousers.", "He has a scar and a gold ring, with dark trousers."),
    ("They wear a blue coat, a scarf, and boots.", "They wear a blue coat, a scarf, and boots."),
    ("Man3 has a beard. He is tall. He is old. He is tall. He is old.",
     "Man3 has a beard. He is tall. He is old."),
])
def test_looks_keep_only_what_lasts(said, kept):
    assert ml.lasting_looks(said, "Man3") == kept


@pytest.mark.parametrize("said, kept", [
    ("The palette is earthy tones\u2014muted beiges, greys, and browns\u2014punctuated by the black "
     "of the character's hair and clothing, and a red pendant. It is sunny.",
     "The palette is earthy tones\u2014muted beiges, greys, and browns. It is sunny."),
    ("The theme is a noir mystery, conveyed through the character's actions.",
     "The theme is a noir mystery."),
    ("The steel is grey, contrasted by the deep, rich green of the apron and the curly hair.",
     "The steel is grey."),
    ("Woman1 explores an alley. The walls are brick.", "The walls are brick."),
    ("A crowd of people fills the square.", "A crowd of people fills the square."),
])
def test_scene_keeps_only_the_place(said, kept):
    assert ml.place_only(said, ["Woman1"]) == kept
    assert ml.place_only(said) == said      # nobody boxed: left as it is


@pytest.mark.parametrize("said, kept", [
    ("Jack stands to the right of Chrissy, who has a gray sweater and crossed legs.",
     "Jack stands to the right of Chrissy."),
    ("Jack rests a hand on Chrissy, who is wearing a hat, a scarf, and boots, while he leans on the chair.",
     "Jack rests a hand on Chrissy, while he leans on the chair."),
    ("Jack points at Chrissy in a gray sweater. Chrissy is sitting with her legs crossed. He leans in.",
     "Jack points at Chrissy. He leans in."),
    ("Jack reaches for Chrissy, whose sweater is gray.", "Jack reaches for Chrissy."),
    ("Jack looks at Chrissy with a hand on his hip.", "Jack looks at Chrissy with a hand on his hip."),
    ("Jack bends over Chrissy in a hurry.", "Jack bends over Chrissy in a hurry."),
    ("Jack, who is kneeling, holds a cup.", "Jack, who is kneeling, holds a cup."),
    ("Jack waves at (MM), who wears red.", "Jack waves at (MM)."),
])
def test_others_in_a_box_are_named_not_described(said, kept):
    assert ml.only_named(said, ["Chrissy", "(MM)"]) == kept


@pytest.mark.parametrize("reply, line", [
    ('{"seen": "front", "feeling": "Shock", "brows": "raised", "eyes": "Wide open.", "mouth": "lips parted"}',
     "Expression: shock, brows raised, eyes wide open, lips parted."),
    ('{"seen": "side", "feeling": "joyful or smug", "mouth": "open in a wide, toothy grin"}',
     "Expression: joyful, mouth open in a wide, toothy grin."),
    ('{"seen": "front", "feeling": "calm", "eyes": "not visible", "mouth": ""}', ""),  # nothing seen
    ('{"seen": "hidden", "feeling": "focused", "brows": "raised"}', ""),               # a turned back
    ("no idea", ""),
])
def test_face_line(reply, line):
    assert ml.face_line(reply) == line


@pytest.mark.parametrize("at, line", [
    ("Chrissy", "Looking at Chrissy."),
    ("Chrissy, who wears gray", "Looking at Chrissy."),
    ("looking down at the cup", "Looking down at the cup."),
    ("off to the left", "Looking off to the left."),
    ("another character", None), ("a direction", None), ("Jack", None), ("", None),
])
def test_gaze_lines(at, line):
    reply = json.dumps({"gaze": [{"name": "Jack", "looking_at": at}, {"name": "Nobody", "looking_at": "x"}]})
    assert ml.gaze_lines(reply, ["Jack", "Chrissy"]) == ({"Jack": line} if line else {})


def test_gaze_reply_unusable():
    assert ml.gaze_lines("no idea", ["Jack"]) == {}


def test_each_character_box_has_expression_and_gaze():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask)
    left, right = (i["caption"] for i in d["items"] if i["label"] == "character")
    assert "Expression: brows raised, wide grin. Looking at right. " in left
    assert "Expression: brows raised, wide grin. Looking at the viewer. " in right
    assert all("Expression" not in i["caption"] for i in d["items"] if i["label"] == "text")
    assert "Expression" not in d["summary"]["caption"]


def test_main_caption_is_the_place_without_its_characters():
    """The scene paragraph used to describe the people a third time (2026-12-28)."""
    with_cast = ml.summary_prompt(characters=["Woman1"])
    assert "stepped out of the picture" in with_cast
    assert "only the colours of the place itself" in with_cast
    assert "colours of the place" not in ml.summary_prompt({"color"}, characters=["Woman1"])
    assert "stepped out" not in ml.summary_prompt()     # nobody boxed: nothing to leave out


def test_every_character_described_in_main_caption_left_to_right():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask)
    lines = d["summary"]["caption"].splitlines()
    assert lines == ["A cosy watercolor kitchen.",
                     "left: Tall, in a green apron.", "right: Tall, in a green apron."]
    assert [p.split(",")[0] for p in _looks_prompts(ask)] == [
        "Here is left", "Here is right"]
    assert ml.validate_draft(d) == ""


def test_small_crops_enlarged_for_the_model():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    ml.make_layout(_image(), ask)
    crops = [sz for p, sz in zip(ask.prompts, ask.sizes)
             if not p.startswith(("Find every", "Describe this whole picture", "Work out where"))]
    assert crops and all(min(sz) >= ml.CROP_MIN_SIDE for sz in crops)
    from PIL import Image
    big = Image.new("RGB", (900, 1200))
    assert ml.readable(big) is big


def _noting(notes):
    calls = []

    class Noting(_FakeAsk):
        def __call__(self, image, prompt, max_tokens):
            calls.append((prompt, max_tokens))
            return notes if prompt == ml.NOTES_PROMPT else super().__call__(image, prompt, max_tokens)
    return Noting(_TWO_CHARS_AND_TEXT), calls


def test_think_find_takes_short_notes_then_places_boxes_from_them():
    """Open-ended thinking ran past its budget on busy pictures, arguing with the
    instructions; the notes are a fixed checklist with a small cap."""
    ask, calls = _noting("CHARACTER: Marge; left")
    d = ml.make_layout(_image(), ask, think_find=True)
    assert ml.validate_draft(d) == "" and len(d["items"]) == 3
    assert calls[0] == (ml.NOTES_PROMPT, ml.NOTES_TOKENS)
    find, tokens = calls[1]
    assert find.startswith(ml.FIND_PROMPT) and "CHARACTER: Marge; left" in find
    assert tokens == ml.FIND_TOKENS
    assert not any("CHARACTER: Marge" in p for p, _ in calls[2:])


def test_notes_leave_objects_and_coordinates_to_the_find_pass():
    assert "OBJECT" not in ml.NOTES_PROMPT and "No coordinates" in ml.NOTES_PROMPT


def test_empty_notes_are_logged_and_boxes_still_placed():
    lines = []
    ask, calls = _noting("  ")
    assert ml.make_layout(_image(), ask, log=lines.append, think_find=True) is not None
    assert calls[1][0] == ml.FIND_PROMPT
    assert any("no notes" in line for line in lines)


def test_with_name_keeps_a_caption_that_already_names():
    assert ml.with_name("Marge Simpson walks across the street.", "Marge Simpson") \
        == "Marge Simpson walks across the street."
    assert ml.with_name("Walks across the street.", "Marge") == "Marge: Walks across the street."


def test_shared_names_numbered_left_to_right():
    ask = _FakeAsk('[{"label":"character","name":"woman","bbox_2d":[600,0,1000,1000]},'
                   '{"label":"character","name":"woman","bbox_2d":[0,0,400,1000]},'
                   '{"label":"character","name":"dog","bbox_2d":[420,500,580,1000]}]')
    d = ml.make_layout(_image(), ask)
    caps = [i["caption"].split(":")[0] for i in d["items"]]
    assert caps == ["woman1", "dog", "woman2"]
    assert "woman1, dog, woman2" in _summary_prompt(ask)
    assert "Woman1, Woman2" in ask.prompts[0] and "never a description" in ask.prompts[0]


def test_plain_numbered_names_kept_or_renumbered():
    def names(*pairs):
        boxed = [({"label": "character", "name": n}, [x, 0, x + 10, 10]) for n, x in pairs]
        return list(ml.character_names(boxed).values())
    assert names(("Woman1", 0), ("Woman2", 50)) == ["Woman1", "Woman2"]
    assert names(("Woman2", 0), ("Woman1", 50)) == ["Woman2", "Woman1"]   # model's own, unique
    assert names(("Woman1", 0), ("Woman1", 50)) == ["Woman1", "Woman2"]
    assert names(("Marge Simpson", 0), ("Man1", 50)) == ["Marge Simpson", "Man1"]


def test_omit_text_drops_text_boxes():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask, omit={"text"})
    assert all(i["label"] != "text" for i in d["items"])
    assert "visible writing" in _summary_prompt(ask)


def test_omit_style_drops_meta():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask, omit={"style"})
    assert "meta" not in d["summary"]
    assert "art style" not in _summary_prompt(ask).split("Do not")[0]
    assert '"meta"' not in _summary_prompt(ask)


def test_omit_color_lighting_background_in_prompts():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    ml.make_layout(_image(), ask, omit={"color", "lighting", "background"})
    summary = _summary_prompt(ask)
    assert "colors" in summary.split("Do not", 1)[1] and "lighting" in summary.split("Do not", 1)[1]
    assert "setting or background" in summary
    for p in _box_prompts(ask):
        assert "Do not mention any colors" in p and "lighting" in p.split("Do not", 1)[1]


def test_no_omit_prompts_unchanged():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    ml.make_layout(_image(), ask)
    assert _summary_prompt(ask) == ml.summary_prompt({"text"}, characters=["left", "right"])
    assert all(rule not in p for p in _box_prompts(ask)
               for k, rule in ml._RULES.items() if k not in ("style", "text"))


def test_medium_goes_in_meta_not_captions():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask)
    summary = _summary_prompt(ask)
    assert "medium" not in summary.split('"meta"')[0]
    assert 'must not mention the medium or art style' in summary
    assert '"meta": a list of two to four words for the medium' in summary
    assert all(ml._RULES["style"] in p for p in _box_prompts(ask))
    assert d["summary"]["meta"] == ["watercolor"]


def test_small_held_and_extra_objects_fold_into_captions():
    ask = _FakeAsk(
        '[{"label":"character","name":"cook","bbox_2d":[0,0,500,1000]},'
        '{"label":"object","name":"spoon","bbox_2d":[100,400,300,700]},'      # in the cook's box
        '{"label":"object","name":"cup","bbox_2d":[900,900,950,950]},'        # too small
        '{"label":"object","name":"stove","bbox_2d":[550,0,1000,500]},'
        '{"label":"object","name":"table","bbox_2d":[550,500,1000,1000]},'
        '{"label":"object","name":"shelf","bbox_2d":[550,0,800,300]},'
        '{"label":"object","name":"rug","bbox_2d":[550,700,750,900]}]')
    lines = []
    d = ml.make_layout(_image(), ask, log=lines.append)
    objects = [i for i in d["items"] if i["label"] == "object"]
    assert len(objects) == ml.MAX_OBJECTS
    summary = _summary_prompt(ask)
    for name in ("spoon", "cup", "rug"):
        assert name in summary.split("Mention these in the caption too:", 1)[1]
    assert any("not boxed" in line for line in lines)
    assert "hold or carry" in next(p for p in _box_prompts(ask) if "one character" in p)


def test_nearby_text_merges_into_one_quoted_box():
    ask = _FakeAsk(
        '[{"label":"character","name":"cook","bbox_2d":[0,0,400,1000]},'
        '{"label":"text","name":"sign","bbox_2d":[500,100,900,160],"text":"HOT"},'
        '{"label":"text","name":"sign","bbox_2d":[500,180,900,240],"text":"\\"SOUP\\""},'
        '{"label":"text","name":"tag","bbox_2d":[500,800,700,860],"text":"Exit"}]')
    d = ml.make_layout(_image(), ask)
    texts = [i for i in d["items"] if i["label"] == "text"]
    assert sorted(i["text"] for i in texts) == ['"Exit"', '"HOT SOUP"']
    sign = next(i for i in texts if "HOT" in i["text"])
    assert sign["bbox"][1] < sign["bbox"][3] and sign["bbox"][3] >= ml.to_canvas_box(
        [500, 180, 900, 240], d["width"], d["height"])[3]
    for p in _box_prompts(ask):
        if p.startswith("This crop shows"):
            assert "Do not quote or repeat" in p


def test_separate_speech_bubbles_stay_separate():
    # the model's own boxes for two bubbles side by side (2026-12-18)
    ask = _FakeAsk(
        '[{"label":"character","name":"Man1","bbox_2d":[192,444,312,853]},'
        '{"label":"text","name":"a","bbox_2d":[60,85,448,359],"text":"WHERE DID YOU GO?"},'
        '{"label":"text","name":"b","bbox_2d":[554,105,942,379],"text":"Nowhere."}]')
    d = ml.make_layout(_image(1000, 800), ask)
    assert sorted(i["text"] for i in d["items"] if i["label"] == "text") \
        == ['"Nowhere."', '"WHERE DID YOU GO?"']


def test_boxed_words_stay_out_of_the_other_captions():
    rule = ml._RULES["text"]
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    ml.make_layout(_image(), ask)
    for p in ask.prompts:
        if not p.startswith(("Find every", "This crop shows")):
            assert rule in p
    ask = _FakeAsk('[{"label":"character","name":"cook","bbox_2d":[100,100,500,900]}]')
    ml.make_layout(_image(), ask)
    assert all(rule not in p for p in ask.prompts)   # nothing boxed: captions may say it


def test_sentences_quoting_boxed_words_are_dropped():
    cap = ("A navy poster. At the top, the words 'MIDNIGHT EXPRESS' are shown. A lone figure "
           "stands below. It reads 'Who? Me.' The mood is bleak, and it's late.")
    assert ml.drop_quoting(cap, ["MIDNIGHT\nEXPRESS", "Who? Me."]) \
        == "A navy poster. A lone figure stands below. The mood is bleak, and it's late."
    assert ml.drop_quoting("The shop is open.", ["OPEN"]) == "The shop is open."
    assert ml.drop_quoting("A shirt reading 'ROCK ON'.", ["ROCK ON"]) == "A shirt reading."


def test_text_caption_drops_the_words():
    assert ml.strip_words('Bold red letters reading "HOT SOUP" on a board.', "HOT SOUP") \
        == "Bold red letters reading on a board."
    assert ml.strip_words("An open-air chalkboard, the word OPEN in white.", "OPEN") \
        == "An open-air chalkboard, the word in white."


def test_unknown_omit_key_raises():
    with pytest.raises(ValueError):
        ml.make_layout(_image(), _FakeAsk("[]"), omit={"hats"})


def test_make_layout_none_when_no_boxes():
    lines = []
    assert ml.make_layout(_image(), _FakeAsk("[]"), log=lines.append) is None
    assert any("no usable boxes" in line for line in lines)


def test_reference_data_url_size(tmp_path):
    import base64
    import io
    from PIL import Image
    src = tmp_path / "r.png"
    _image(1500, 900).save(src)
    url = ml.reference_data_url(str(src), 1024, 624)
    assert url.startswith("data:image/jpeg;base64,")
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert img.size == (1024, 624)


# ---- replies the review found (2026-12-13) -------------------------------------

_BOX = '{"label":"character","name":"g","bbox_2d":[120,340,560,900]}'


def test_parse_find_reply_single_object():
    assert len(ml.parse_find_reply(_BOX)) == 1


def test_parse_find_reply_unclosed_think():
    # thinking cut off before </think>: its bracket fragments are not boxes
    with pytest.raises(ml.LayoutError):
        ml.parse_find_reply("<think>The girl is at [120, 340, 560, 900] and")


def test_parse_find_reply_closing_think_only():
    reply = "she is at [120,340,560,900].</think>```json\n[" + _BOX + "]\n```"
    assert len(ml.parse_find_reply(reply)) == 1


def test_parse_find_reply_bracket_in_preface():
    reply = "Coordinates on a [0, 1000] scale:\n```json\n[" + _BOX + "]\n```"
    assert len(ml.parse_find_reply(reply)) == 1


def test_parse_find_reply_json_lines():
    reply = _BOX + "\n" + _BOX.replace('"g"', '"h"')
    assert [i["name"] for i in ml.parse_find_reply(reply)] == ["g", "h"]


def test_meta_given_as_one_string_splits_into_words_not_letters():
    reply = '{"caption": "A street.", "meta": "bright comic, anime", "canvas": "single"}'
    assert ml.parse_summary_reply(reply)["meta"] == ["bright comic", "anime"]
    reply = '{"caption": "A street.", "meta": "watercolor", "canvas": "single"}'
    assert ml.parse_summary_reply(reply)["meta"] == ["watercolor"]


def test_adult_content_asked_for_plainly():
    ask = _FakeAsk('[{"label":"character","name":"Woman1","bbox_2d":[0,0,500,1000]},'
                   '{"label":"character","name":"Man1","bbox_2d":[500,0,1000,1000]},'
                   '{"label":"object","name":"bed","bbox_2d":[0,600,1000,1000]}]')
    ml.make_layout(_image(), ask)
    summary = _summary_prompt(ask)
    assert ml.FRANK in summary
    assert all("how undressed they are" in p and ml.FRANK in p for p in _looks_prompts(ask))
    boxes = [p for p in _box_prompts(ask) if not p.startswith(("Look only at the face", "Work out where"))]
    assert all(ml.FRANK in p for p in boxes)
    woman = next(p for p in boxes if '"Woman1"' in p)
    assert "The others in the picture are Man1" in woman
    assert "The others in the picture are" not in next(p for p in boxes if "one object" in p)


# ---- Recheck text -----------------------------------------------------------

import json as _json


class _TextAsk:
    """`views` are the find replies in order (full picture, then four tiles); `reads` maps
    an earlier reading to what the close look says."""

    def __init__(self, views, reads=None):
        self.views, self.reads, self.prompts = list(views), reads or {}, []

    def __call__(self, image, prompt, max_tokens):
        self.prompts.append(prompt)
        if prompt == ml.TEXT_FIND_PROMPT:
            return self.views.pop(0) if self.views else '{"items": []}'
        if prompt.startswith("Read the writing"):
            for was, now in self.reads.items():
                if _json.dumps(was) in prompt:
                    return _json.dumps({"text": now})
            return "no idea"
        return "Bold white letters on a board."


def _found(*items):
    return _json.dumps({"items": [{"label": "text", "name": "sign", "bbox_2d": b, "text": t}
                                  for b, t in items]})


def _rechecked(ask, *texts, caption="A shop."):
    items = [{"label": "character", "caption": "Woman1 waves.", "bbox": [0, 0, 400, 1280]}]
    items += [{"label": "text", "caption": "Mine.", "bbox": b, "text": t, "tags": ["neon"]}
              for b, t in texts]
    d = {"width": 1280, "height": 1280, "bbox_coord_space": "abs", "bbox_format": "xyxy",
         "summary": {"caption": caption}, "items": items}
    out = ml.recheck_text(_image(1000, 1000), d, ask, log=lambda m: None)
    return out, [i for i in out["items"] if i["label"] == "text"] if out else None


def test_recheck_adds_missed_text_and_corrects_the_reading():
    ask = _TextAsk([_found(([500, 100, 900, 200], "OPFN"))], {"OPFN": "OPEN"})
    out, texts = _rechecked(ask, caption="A shop. A sign reads 'OPEN' above.\nWoman1: Tall.")
    assert [t["text"] for t in texts] == ['"OPEN"'] and ml.validate_draft(out) == ""
    assert out["items"][0]["caption"] == "Woman1 waves."
    assert out["summary"]["caption"] == "A shop.\nWoman1: Tall."


def test_recheck_keeps_right_text_and_drops_boxes_with_no_writing():
    ask = _TextAsk([_found(([500, 100, 900, 200], "OPEN"))], {"OPEN": "OPEN", "GHOST": ""})
    _, texts = _rechecked(ask, ([640, 128, 1152, 256], '"OPEN"'), ([640, 900, 1000, 1000], '"GHOST"'))
    assert [(t["text"], t["caption"], t["tags"]) for t in texts] == [('"OPEN"', "Mine.", ["neon"])]


def test_recheck_finds_small_text_in_a_close_up_once():
    # bottom-right tile covers 0.4 to 1.0; its 500..700 is 700..820 of the picture
    tile = _found(([500, 500, 700, 600], "tiny"), ([0, 100, 200, 200], "cut off"))
    ask = _TextAsk([_found(), _found(), _found(), _found(), tile], {"tiny": "tiny"})
    _, texts = _rechecked(ask)
    assert [t["text"] for t in texts] == ['"tiny"']
    assert texts[0]["bbox"] == [896, 896, 1050, 973]
    again = _TextAsk([_found(([700, 700, 820, 760], "tiny")), _found(), _found(), _found(), tile])
    assert len(_rechecked(again)[1]) == 1


def test_recheck_fails_without_any_usable_answer():
    assert _rechecked(_TextAsk(["sorry"] * 5))[0] is None


# ---- text that is read must be boxed (maintainer rule 2026-12-20) -------------

class _ListingAsk(_FakeAsk):
    """Lists text it doesn't box, then answers the look for it with `located`, in order."""

    def __init__(self, find_reply, *located):
        super().__init__(find_reply)
        self.located = list(located)

    def __call__(self, image, prompt, max_tokens):
        if prompt.startswith("Find where this writing"):
            self.prompts.append(prompt)
            return self.located.pop(0) if self.located else '{"items": []}'
        return super().__call__(image, prompt, max_tokens)


_LISTED = ('{"visible_text": ["OPEN", "Exit only"], "items": ['
           '{"label":"text","name":"sign","bbox_2d":[100,100,400,200],"text":"Open"}]}')


def test_listed_text_without_a_box_is_found_and_boxed():
    ask = _ListingAsk(_LISTED, _found(([600, 800, 800, 850], "Exit only")))
    d = ml.make_layout(_image(), ask, log=lambda m: None)
    assert [i["text"] for i in d["items"]] == ['"Open"', '"Exit only"']
    locate = [p for p in ask.prompts if p.startswith("Find where")]
    assert len(locate) == 1 and '"Exit only"' in locate[0] and "OPEN" not in locate[0]


def test_text_that_cannot_be_placed_is_reported_not_made_up():
    lines = []
    ask = _ListingAsk(_LISTED)
    d = ml.make_layout(_image(), ask, log=lines.append)
    assert len(d["items"]) == 1
    assert len([p for p in ask.prompts if p.startswith("Find where")]) == 5   # close-ups too
    assert any(ml.UNPLACED in line and "Exit only" in line for line in lines)
    ask = _ListingAsk(_LISTED.replace("]}", ',{"label":"object","name":"car","bbox_2d":[0,300,900,900]}]}', 1))
    ml.make_layout(_image(), ask, omit={"text"}, log=lambda m: None)
    assert not any(p.startswith("Find where") for p in ask.prompts)


def test_unboxed_text_ignores_line_splits_but_counts_repeats():
    e = lambda t: {"label": "text", "text": t}
    assert ml.unboxed_text(["HOT", "SOUP!"], [e("Hot\nsoup")]) == []
    assert ml.unboxed_text(["HOT SOUP"], [e("HOT"), e("SOUP")]) == []
    assert ml.unboxed_text(["EXIT", "EXIT"], [e("EXIT")]) == ["EXIT"]


def test_text_is_never_dropped_for_size_or_count():
    assert ml.text_canvas_box([995, 500, 1000, 502], 1280, 1280) == [1256, 629, 1280, 653]
    many = [([x * 100, y * 200, x * 100 + 5, y * 200 + 5], f"w{x}{y}") for x in range(6) for y in range(5)]
    d = ml.make_layout(_image(), _FakeAsk(_found(*many)), log=lambda m: None)
    assert len(d["items"]) == 30 > ml.MAX_ITEMS


def test_text_keeps_its_box_without_a_description_and_asks_for_placement():
    class Silent(_FakeAsk):
        def __call__(self, image, prompt, max_tokens):
            said = super().__call__(image, prompt, max_tokens)
            return "" if prompt.startswith("This crop shows") else said
    ask = Silent(_found(([100, 100, 400, 200], "OPEN")))
    d = ml.make_layout(_image(), ask, log=lambda m: None)
    assert d["items"][0]["text"] == '"OPEN"' and d["items"][0]["caption"]
    assert "exactly where it is placed" in _box_prompts(ask)[0]


def test_recheck_keeps_panel_context():
    ask = _TextAsk([_found(([700, 100, 900, 200], "HI"))], {"HI": "HI"})
    items = [{"label": "object", "caption": "Panel 1, the left half of the page: Mandy waves.",
              "bbox": [0, 0, 640, 1280]},
             {"label": "object", "caption": "Panel 2, the right half of the page: Jack nods.",
              "bbox": [640, 0, 1280, 1280]}]
    d = {"width": 1280, "height": 1280, "bbox_coord_space": "abs", "bbox_format": "xyxy",
         "summary": {"caption": "A comic page.", "canvas": "multi_panel"}, "items": items}
    out = ml.recheck_text(_image(1000, 1000), d, ask, log=lambda m: None)
    crop = next(p for p in ask.prompts if p.startswith("This crop shows"))
    assert "It is in Panel 2 (the right half of the page)" in crop
    assert ml.validate_draft(out) == ""


# ---- canvas check -----------------------------------------------------------

def test_parse_canvas_reply_unknown_is_single():
    assert ml.parse_canvas_reply('{"canvas": "multi_panel"}') == "multi_panel"
    assert ml.parse_canvas_reply('{"canvas": "poster"}') == "single"
    assert ml.parse_canvas_reply("no idea") == "single"


class _CanvasAsk(_FakeAsk):
    def __init__(self, canvas):
        super().__init__('[{"label":"character","name":"cook","bbox_2d":[100,100,500,900]}]')
        self.canvas = canvas

    def __call__(self, image, prompt, max_tokens):
        if prompt.startswith("Is this picture"):
            self.prompts.append(prompt)
            return '{"canvas": "%s"}' % self.canvas
        if prompt.startswith("Box every"):
            self.prompts.append(prompt)
            return '{"panels": [{"bbox_2d": [0,0,500,1000]}, {"bbox_2d": [500,0,1000,1000]}]}'
        if prompt.startswith("List every character"):
            self.prompts.append(prompt)
            return '{"cast": []}'
        if prompt.startswith("Describe this whole comic"):
            self.prompts.append(prompt)
            return '{"frame": "Black borders.", "caption": "A quiet day."}'
        return super().__call__(image, prompt, max_tokens)


def test_layout_for_auto_routes_panels():
    d = ml.layout_for(_image(), _CanvasAsk("multi_panel"), log=lambda m: None)
    assert d["summary"]["canvas"] == "multi_panel"
    assert d["summary"]["caption"].startswith("A comic page with two panels.")


def test_layout_for_auto_single_keeps_checked_canvas():
    d = ml.layout_for(_image(), _CanvasAsk("single"), log=lambda m: None)
    assert d["summary"]["canvas"] == "single"
    assert any(i["label"] == "character" for i in d["items"])


def test_layout_for_override_skips_check():
    ask = _CanvasAsk("single")
    d = ml.layout_for(_image(), ask, canvas="multi_panel", log=lambda m: None)
    assert not any(p.startswith("Is this picture") for p in ask.prompts)
    assert d["summary"]["canvas"] == "multi_panel"


def test_recheck_panel_numbers_survive_an_uncaptioned_panel():
    ask = _TextAsk([_found(([800, 100, 950, 200], "HI"))], {"HI": "HI"})
    items = [{"label": "object", "caption": "Panel 1, the left third of the page: Mandy waves.",
              "bbox": [0, 0, 420, 1280]},
             {"label": "object", "caption": "Panel 2, the middle third of the page.",
              "bbox": [430, 0, 850, 1280]},
             {"label": "object", "caption": "Panel 3, the right third of the page: Jack: hi.",
              "bbox": [860, 0, 1280, 1280]}]
    d = {"width": 1280, "height": 1280, "bbox_coord_space": "abs", "bbox_format": "xyxy",
         "summary": {"caption": "A comic page.", "canvas": "multi_panel"}, "items": items}
    ml.recheck_text(_image(1000, 1000), d, ask, log=lambda m: None)
    crop = next(p for p in ask.prompts if p.startswith("This crop shows"))
    assert "It is in Panel 3 (the right third of the page)" in crop


def test_text_field_is_one_line():
    # MOSS wraps the words to fit the box; line breaks made it jam words together
    assert ml.quoted("HOT\nSOUP\n  TODAY") == '"HOT SOUP TODAY"'
    assert ml.quoted('"Well-\nknown  shop"') == '"Well-known shop"'
    assert ml.quoted("Wait -\nwhat?") == '"Wait - what?"'


# ---- placement words --------------------------------------------------------

def test_placement_words():
    where = lambda *box: ml.placement(box, 1000, 1000)
    assert where(0, 0, 1000, 1000) == "Fills the whole image."
    assert where(0, 0, 1000, 200) == "Across the top of the image, from left to right."
    assert where(0, 400, 1000, 600) == "Across the middle of the image, from left to right."
    assert where(600, 0, 1000, 1000) == "Right side of the image, from top to bottom."
    assert where(100, 100, 400, 300) == "Top left of the image."
    assert where(400, 800, 600, 1000) == "Bottom center of the image."
    assert where(400, 400, 600, 600) == "Center of the image."
    assert where(600, 400, 800, 600) == "Right side of the image."
    assert where(900, 400, 1000, 600) == "Far right side of the image."
    assert where(900, 900, 1000, 1000) == "Bottom right of the image, near the right edge."
    assert where(330, 300, 530, 700) == "Just left of center of the image."
    assert where(460, 0, 660, 200) == "Top of the image, just right of center."


def test_every_box_caption_ends_with_its_placement():
    ask = _FakeAsk(_TWO_CHARS_AND_TEXT)
    d = ml.make_layout(_image(), ask, log=lambda m: None)
    assert len(d["items"]) == 3
    for i in d["items"]:
        assert i["caption"].endswith(". " + ml.placement(i["bbox"], d["width"], d["height"]))
    assert "of the image" not in d["summary"]["caption"]


def test_with_placement_closes_an_unfinished_sentence():
    assert ml.with_placement("Bold letters", [0, 0, 100, 100], 1000, 1000).startswith("Bold letters. Top")


def test_recheck_places_new_text_and_updates_a_moved_box():
    ask = _TextAsk([_found(([500, 100, 900, 200], "OPEN"))], {"OPEN": "OPEN"})
    _, texts = _rechecked(ask)
    assert texts[0]["caption"] == "Bold white letters on a board. Top right of the image."
    old, new = [384, 128, 1152, 256], [640, 128, 1152, 256]
    assert ml.placement(old, 1280, 1280) != ml.placement(new, 1280, 1280)
    d = {"width": 1280, "height": 1280, "bbox_coord_space": "abs", "bbox_format": "xyxy",
         "summary": {"caption": "A shop."}, "items": [
             {"label": "text", "text": '"OPEN"', "bbox": old,
              "caption": ml.with_placement("Mine.", old, 1280, 1280)}]}
    out = ml.recheck_text(_image(1000, 1000), d, _TextAsk(
        [_found(([500, 100, 900, 200], "OPEN"))], {"OPEN": "OPEN"}), log=lambda m: None)
    item = out["items"][0]
    assert item["caption"] == "Mine. " + ml.placement(item["bbox"], 1280, 1280)


def test_numbered_find_labels_are_not_repeated_in_the_caption():
    small = [({"label": "object", "name": n}, [0, 0, 30, 30]) for n in ("Picture1", "Picture2")]
    kept, names = ml.thin_objects(small, 1280, 960)
    assert kept == [] and names == ["Picture"]


def test_a_photo_set_never_takes_the_models_guess_at_a_real_person():
    from core.moss_layout import plain_name
    assert [plain_name(n) for n in ("Woman1", "Man 2", "woman", "Susan Smith", "Susan")] == \
        ["Woman1", "Man 2", "woman", "Person", "Person"]
