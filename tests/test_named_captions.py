"""Descriptions that know who is where, and get redone when that changes."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import caption_policy as cp, characters, named_captions as nc, whos_who as ww
from core.caption_runner import CaptionJob, plan_stages
from core.dataset_manager import combine_all
from tests.test_whos_who import _Finder, _set


def _p(name="", label="", box=(0, 0, 500, 1000), where="Left side of the image.", looks=""):
    return {"name": name, "label": label, "face": True, "box": list(box), "where": where,
            "looks": looks}


WHO = [_p("Jack", looks="They wear a vest."),
       _p(label="Woman1", box=(500, 0, 1000, 1000), where="Right side of the image.",
          looks="Woman1 has dark hair.")]


def test_the_prompt_says_who_is_where():
    text = nc.prompt("Describe it.", WHO)
    assert "- Jack: Left side of the image [0, 0, 500, 1000]. They wear a vest." in text
    assert "- someone unnamed: Right side" in text and "this person has dark hair" in text
    assert "Woman1" not in text and "never give them a name" in text


def test_names_are_checked():
    ok = lambda s, who=WHO: nc.problems(s, who, ["Jack", "Janet"])
    assert ok("Jack talks to a woman.") == []
    assert ok("A man talks to Janet.") == ["it never names Jack", "it names Janet, who is not there"]
    assert ok("Jack talks to Woman1.") == ["it calls someone by a number"]
    assert ok("Jackson waves.")[0] == "it never names Jack"
    assert nc.problems("Jack Tripper.", [_p("Jack Tripper")], ["Jack", "Jack Tripper"]) == []


def test_wrong_names_get_one_more_try_and_the_better_reply_wins():
    def run(*replies):
        asked, left = [], list(replies)

        def ask(prompt):
            asked.append(prompt)
            return left.pop(0)
        return nc.describe(ask, "Go.", WHO, ["Jack", "Janet"]), asked
    (text, wrong), asked = run("Jack waves.")
    assert (text, wrong, len(asked)) == ("Jack waves.", [], 1)
    (text, wrong), asked = run("A man waves.", "Jack waves.")
    assert (text, wrong) == ("Jack waves.", []) and "it never names Jack" in asked[1]
    (text, wrong), _ = run("A man waves.", "Janet and a man wave.")
    assert text == "A man waves." and wrong == ["it never names Jack"]
    assert run("", "")[0][0] == ""


@pytest.fixture
def folder(tmp_path):
    f = _set(tmp_path, "Jack_001_Character.png", "Jack_002_Character.png")
    ww.scan(f, _Finder())
    for job in ww.layout_jobs(f):
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"people": job["mark"], "draft": {}, "who": WHO}))
    return f


def _script():
    spec = importlib.util.spec_from_file_location(
        "joycaption_names", Path(__file__).resolve().parents[1] / "scripts" / "joycaption_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _describe(folder, reply="Jack waves at a woman.", use_boxes=True):
    args = SimpleNamespace(use_boxes=use_boxes, subject="character", prompt="Go.", name="",
                           ext=".nl", max_new_tokens=256)
    script, asked = _script(), []
    for img in map(Path, ww.pictures(folder)):
        script.caption_image(img, args, characters.load(folder), characters,
                             lambda prompt, n: asked.append((prompt, n)) or reply,
                             script.everyone_in(args, folder))
    return asked


def _job(folder, policy=cp.KEEP):
    return CaptionJob(dataset_folder=folder, sdscripts_path="s", policy=policy,
                      chain=["layout", "tag", "describe", "combine"])


def _rename(folder):
    data = ww.load(folder)
    ww.rename_person(data, "Jack", "Jck")
    ww.save(folder, data)


def test_a_rename_redoes_the_boxes_and_description_but_not_a_hand_edit(folder):
    asked = _describe(folder)
    assert "Jack: Left side" in asked[0][0] and asked[0][1] == 512
    combine_all(folder)
    assert plan_stages(_job(folder), cp.scan(folder)) == [] and not nc.work_left(folder)
    _rename(folder)
    (Path(folder) / "Jack_002_Character.txt").write_text("mine", encoding="utf-8")
    plan = dict(plan_stages(_job(folder), cp.scan(folder)))
    assert list(plan) == ["layout", "describe", "combine"] and len(plan["layout"]) == 2
    assert [Path(i).name for i in plan["describe"]] == ["Jack_001_Character.png"]
    assert plan["combine"] == plan["describe"]


def test_people_the_file_name_misses_lead_the_caption(folder):
    who = [_p("Jack"), _p("Janet")]
    img = ww.pictures(folder)[0]
    Path(img).with_suffix(".nl").write_text("Jack and Janet talk.", encoding="utf-8")
    nc.record(img, who)
    combine_all(folder, only=[img])
    assert Path(img).with_suffix(".txt").read_text(encoding="utf-8").startswith("Jack, Janet, ")


def test_a_description_with_wrong_names_is_listed(folder):
    _describe(folder, "A man waves.")
    assert nc.to_check(folder)[0] == ("Jack_001_Character.png", "it never names Jack")
    _describe(folder)
    assert nc.to_check(folder) == []


def test_sets_without_box_captions_are_described_as_before(folder):
    asked = _describe(folder, use_boxes=False)
    assert "identified" not in asked[0][0] and asked[0][1] == 256
    assert not (Path(folder) / nc.FILE).exists()


def test_the_runner_tells_the_describe_step(monkeypatch, folder):
    from core.caption_runner import CaptionRunner
    _describe(folder)
    combine_all(folder)
    _rename(folder)
    r, sent = CaptionRunner(), []
    monkeypatch.setattr(r._boxes, "start_set", lambda *a: None)
    monkeypatch.setattr(r._joy, "start", lambda **kw: sent.append(
        (kw["use_boxes"], len(Path(kw["redo_file"]).read_text(encoding="utf-8").splitlines()))))
    monkeypatch.setattr(r, "_settle_boxes", lambda: True)
    assert r.start(_job(folder))
    r._boxes.finished.emit(True)
    assert sent == [(True, 2)]
    r.stop()


def test_names_inside_a_sentence_survive_combining():
    from core.dataset_manager import combine_caption
    go = lambda nl: combine_caption(nl, "", lead="Jack, Janet")
    said = "Three people, Jack, Bob, and Janet, talk. The man, Jack, is tall."
    assert go(said) == "Jack, Janet, " + said
    assert go("Jack, a tall man, waves.") == "Jack, Janet, a tall man, waves."
    assert go("Jack, Janet, and Bob wave.") == "Jack, Janet, Jack, Janet, and Bob wave."


def test_a_description_from_before_the_boxes_is_redone_with_the_names(folder):
    jack, mine = (Path(p) for p in ww.pictures(folder))
    for img in (jack, mine):
        img.with_suffix(".nl").write_text("A man waves at\na woman.", encoding="utf-8")
    combine_all(folder)
    mine.with_suffix(".txt").write_text("written by hand", encoding="utf-8")
    assert [Path(p).name for p in nc.outdated(folder)] == [jack.name]
    plan = dict(plan_stages(_job(folder), cp.scan(folder)))
    assert plan == {"describe": [str(jack)], "combine": [str(jack)]}
    _describe(folder)
    combine_all(folder)
    assert nc.outdated(folder) == []


def test_a_style_sets_descriptions_are_not_redone_for_names(tmp_path):
    f = _set(tmp_path, "shot one.png")
    img = Path(ww.pictures(f)[0])
    out = ww.layout_path(f, ww.picture_id(str(img)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"people": "x", "draft": {}, "who": WHO}))
    for ext in (".nl", ".txt"):
        img.with_suffix(ext).write_text("A man waves.", encoding="utf-8")
    assert nc.outdated(f, "style") == [] and len(nc.outdated(f, "character")) == 1


def test_people_boxed_in_this_run_have_their_old_description_redone(folder, monkeypatch):
    """The run is planned before its boxes exist, so it has to look again after them."""
    from PySide6.QtWidgets import QApplication
    from core.caption_runner import CaptionRunner
    _app = QApplication.instance() or QApplication([])
    jack = ww.pictures(folder)[0]
    made = {p: p.read_text() for p in (Path(folder) / ww.LAYOUTS).glob("*.json")}
    for img in map(Path, ww.pictures(folder)):
        img.with_suffix(".tags").write_text("1boy", encoding="utf-8")
        img.with_suffix(".nl").write_text("A man waves at a woman.", encoding="utf-8")
    combine_all(folder)
    for p in made:
        p.unlink()
    runner, told = CaptionRunner(), []
    monkeypatch.setattr("core.caption_runner.vram_warning", lambda: "")
    monkeypatch.setattr("core.caption_runner.layout_model_problem", lambda _m: "")
    monkeypatch.setattr(runner._boxes, "start_set", lambda *_a: None)
    monkeypatch.setattr(runner._joy, "start", lambda **kw: told.append(
        Path(kw["redo_file"]).read_text(encoding="utf-8").splitlines()))
    assert runner.start(_job(folder)) and [s for s, _ in runner._stages] == ["layout"]
    for p, text in made.items():
        p.write_text(text)
    runner._step_done("layout", True)
    assert [s for s, _ in runner._stages] == ["describe", "combine"]
    assert len(told[0]) == 2 and jack in told[0]
    runner.stop()
